"""Offline, read-only CSC inference. Return suggestions, never rewritten paragraphs."""
import json
import sys
from pathlib import Path

import torch
from transformers import BertForMaskedLM


def emit(**event):
    print(json.dumps(event, ensure_ascii=False), flush=True)


def windows(text, row, ids):
    # One prediction per original character, with 12 characters of flank context.
    units = [0]
    for char in text:
        units.append(units[-1] + (2 if ord(char) > 65535 else 1))
    for start in range(0, len(text), 102):
        left = max(0, start - 12)
        piece = text[left:start + 114]
        tokens = [ids["[CLS]"]] + [ids.get(c, ids["[UNK]"]) for c in piece] + [ids["[SEP]"]]
        yield row, units[start:start + 102], text[start:start + 102], start - left + 1, tokens


@torch.inference_mode()
def scan(root, source):
    vocab = (root / "vocab.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")
    ids = {c: i for i, c in enumerate(vocab)}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(2)
    model = BertForMaskedLM.from_pretrained(
        str(root), local_files_only=True, use_safetensors=True,
        dtype=torch.float16 if device == "mps" else torch.float32,
    ).to(device).eval()
    if len(vocab) != model.config.vocab_size:
        raise ValueError("MacBERT vocab mismatch")
    emit(device=device)

    def predict(batch):
        x = torch.tensor([w[-1] + [ids["[PAD]"]] * (128 - len(w[-1])) for w in batch], device=device)
        logits = model(input_ids=x, attention_mask=(x != ids["[PAD]"]).long()).logits
        best, top = logits.max(-1)
        gaps = (best - logits.gather(-1, x.unsqueeze(-1)).squeeze(-1)).float().tolist()
        candidates = []
        for (row, offsets, text, shift, tokens), alt, gap in zip(batch, top.tolist(), gaps):
            for k, c in enumerate(text):
                pos = k + shift
                replacement = vocab[alt[pos]]
                if (tokens[pos] != ids["[UNK]"] and c != replacement and len(replacement) == 1
                        and "一" <= c <= "鿿" and "一" <= replacement <= "鿿" and gap[pos] >= 3):
                    candidates.append([row, offsets[k], c, replacement, round(gap[pos], 2)])
        emit(through=batch[-1][0], candidates=candidates)

    batch = []
    with source.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            for entry in windows(json.loads(line)["text"], i, ids):
                batch.append(entry)
                if len(batch) == 12:
                    predict(batch)
                    batch.clear()
    if batch:
        predict(batch)
    emit(done=True)


if __name__ == "__main__":
    scan(Path(sys.argv[1]), Path(sys.argv[2]))
