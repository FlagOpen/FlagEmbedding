"""Compare BGE alias tokenization without loading model weights (issue #1617).

Run with no arguments for the published tokenizer or pass a local snapshot.
Use the same normalization for documents and queries. Lowercasing can merge
case-sensitive identifiers, so check your own data before rebuilding an index.
"""

import sys

from transformers import AutoTokenizer


def check_aliases(model):
    aliases = ["Tmall", "GitHub", "Douyin", "Kuaishou"]
    default = AutoTokenizer.from_pretrained(model)
    lower = AutoTokenizer.from_pretrained(model, do_lower_case=True)
    for prefix in ("", "北京"):
        texts = [prefix + name for name in aliases]
        for label, tokenizer in [("default", default), ("lowercase", lower)]:
            rows = tokenizer(texts, add_special_tokens=False)["input_ids"]
            distinct = len(set(map(tuple, rows)))
            print(f"{prefix!r} {label}: {distinct}/{len(rows)} distinct sequences")
            for text, ids in zip(texts, rows):
                print(text, tokenizer.convert_ids_to_tokens(ids))
            if tokenizer is lower:
                assert distinct == len(rows), "Aliases still collide after lowercasing"
                assert all(tokenizer.unk_token_id not in ids for ids in rows)

    assert default.encode("北京") == lower.encode("北京")


if __name__ == "__main__":
    check_aliases(sys.argv[1] if len(sys.argv) > 1 else "BAAI/bge-small-zh-v1.5")
