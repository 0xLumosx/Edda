"""Offline chat length counter. Only local tokenizer assets are loaded, never model weights."""
import hashlib
import json
import sys
from pathlib import Path

import tokenizers
import transformers
from transformers import AutoTokenizer


def send(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def main():
    root = Path(sys.argv[1])
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)
    fingerprint = hashlib.sha256()
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json", "chat_template.jinja", "special_tokens_map.json"):
        if (root / name).is_file():
            fingerprint.update((root / name).read_bytes())
    fingerprint.update(f"{transformers.__version__}/{tokenizers.__version__}".encode())
    send({"fingerprint": fingerprint.hexdigest(), "version": transformers.__version__})

    def encode(messages, generation):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation,
                                             enable_thinking=False)
        return tokenizer.encode(text, truncation=False, add_special_tokens=False)

    for line in sys.stdin:
        try:
            messages = json.loads(line)
            if messages[-1]["role"] != "assistant" or any(
                any(x in m["content"] for x in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"))
                for m in messages
            ):
                raise ValueError("训练正文含保留标记或角色异常")
            full = encode(messages, False)
            prefix = encode(messages[:-1], True)
            if full[:len(prefix)] != prefix or tokenizer.eos_token_id not in full[-3:]:
                raise ValueError("模板的生成前缀或结束标记不一致")
            send({"tokens": len(full), "promptTokens": len(prefix),
                  "tokenHash": hashlib.sha256(",".join(map(str, full)).encode()).hexdigest()})
        except Exception as exc:
            send({"error": str(exc)[:250]})


if __name__ == "__main__":
    main()
