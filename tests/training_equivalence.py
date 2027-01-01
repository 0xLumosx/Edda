"""CPU-only. Compare the deployed engine (first argument) with the candidate."""
import importlib.util
import os
import random
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.update(HF_HUB_OFFLINE="1", ACCELERATE_USE_CPU="true")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker"))
import torch
from torch import nn

import trainer_engine as new


def load_reference(path):
    spec = importlib.util.spec_from_file_location("baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_data(old):
    for paired in (False, True):
        rows = []
        store = new._TokenRows(paired)
        for i in range(37):
            ids = [151645, 65536, i] * (i + 1)
            rejected = ids + [i] if paired else None
            store.append(ids, i, rejected)
            r = {}
            for name, seq in ([("chosen_", ids), ("rejected_", rejected)] if paired else [("", ids)]):
                r[name + "input_ids"] = seq
                r[name + "attention_mask"] = [1] * len(seq)
                r[name + "labels"] = [-100] * i + seq[i:]
            rows.append(r)
        for ratio in (0, .2):
            before = old._split_train_val(rows, ratio, 42)
            after = new._split_train_val(store, ratio, 42)
            store.finalize()
            for a, b in zip(before, after):
                if a is None:
                    assert b is None
                    continue
                assert list(a) == list(b)
                assert b[-1] == a[-1]
        assert store.tokens.is_contiguous() and store.tokens.dtype == torch.int32
    print("PASS row order, tail validation, variable lengths, large IDs, DPO pairs")


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(47, 12)

    def forward(self, input_ids, attention_mask, use_cache):
        return (self.embedding(input_ids) * attention_mask.unsqueeze(-1),)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Body()
        self.lm_head = nn.Linear(12, 47)
        self.dropout = nn.Dropout(0.2)
        self.lm_head.register_forward_pre_hook(lambda _, args: (self.dropout(args[0]),))

    @property
    def device(self):
        return self.lm_head.weight.device

    def forward(self, input_ids, attention_mask, use_cache):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids, attention_mask, use_cache)[0]))


def example(n, prefix, shift=0):
    ids = [(i + shift) % 47 for i in range(n)]
    return dict(input_ids=ids, attention_mask=[1] * n, labels=[-100] * prefix + ids[prefix:])


def execute(engine, rows, *, accumulated=False, dpo=False, chunk=512):
    torch.manual_seed(83)
    model = Model()
    trainer = object.__new__(engine.DpoLoraTrainer if dpo else engine.ChunkedCausalLMTrainer)
    trainer.lm_chunk_size = chunk
    trainer.model_accepts_loss_kwargs = accumulated
    trainer.dpo_beta, trainer.rpo_alpha = 0.13, 0.02
    trainer.args = SimpleNamespace(prediction_loss_only=True)
    collate = (engine.DpoCollator if dpo else engine.CausalLMCollator)(0)
    batch = collate(rows)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    kwargs = {"num_items_in_batch": torch.tensor(923)} if accumulated else {}
    # A CUDA scalar read would block the training stream. Fail even on CPU.
    if engine is new:
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.Tensor, "item", side_effect=AssertionError("scalar sync")))
            if chunk == 512:
                stack.enter_context(patch.object(torch.Tensor, "cpu", side_effect=AssertionError("device read")))
            loss = trainer.compute_loss(model, batch, **kwargs)
    else:
        loss = trainer.compute_loss(model, batch, **kwargs)
    loss.backward()
    values = [loss.detach(), torch.random.get_rng_state()]
    values.extend(p.grad.clone() if p.grad is not None else None for p in model.parameters())
    optimizer.step()
    return values + list(model.parameters())


def compare(old, rows, **kwargs):
    a = execute(old, rows, **kwargs)
    b = execute(new, rows, **kwargs)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if x is None:
            assert y is None
        else:
            assert torch.isfinite(y).all() and torch.equal(x, y)


def check_math(old):
    cases = [
        [example(513, 0)],
        [example(1025, 513)],
        [example(1601, 1025), example(513, 512)],
        [example(1800, 1799), example(567, 201)],
        [example(1057, 1057)],
        [example(1911, 17)],
    ]
    cases[-1][0]["labels"][513:1025] = [-100] * 512
    for rows in cases:
        for accumulated in (False, True):
            compare(old, rows, accumulated=accumulated)
    compare(old, cases[2], chunk=256)
    print("PASS 13 exact loss, RNG, gradient and AdamW update comparisons")

    pairs = new._TokenRows(paired=True)
    for n in (27, 1025, 1507):
        pairs.append(example(n, 0)["input_ids"], n - 21, example(n + 7, 0, 2)["input_ids"])
    pairs.finalize()
    ref = old.TokenizedCausalDataset([pairs[i] for i in [2, 0, 1]])
    data = new.TokenizedCausalDataset(pairs, [2, 0, 1])
    model = Model()
    for engine, dataset in ((old, ref), (new, data)):
        assert engine._cache_reference_margins(model, [dataset], engine.DpoCollator(0),
                                                lambda: False, lambda _: None)
    assert list(ref) == list(data)
    compare(old, list(data), dpo=True)
    print("PASS frozen margins and exact DPO loss, RNG, gradients and update")


if __name__ == "__main__":
    torch.set_num_threads(1)
    random.seed(42)
    old = load_reference(sys.argv[1])
    check_data(old)
    check_math(old)
