#!/usr/bin/env python3
"""
Slice cleaned Lu Xun articles along natural paragraph boundaries into
training-friendly passages (target 320–900 Chinese characters) while keeping
short essays intact. Never mixes train and eval splits.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = PROJECT_ROOT / "data" / "cleaned"
OUT_DIR = PROJECT_ROOT / "data" / "chunks"

MIN_CHARS = 220
TARGET_CHARS = 650
MAX_CHARS = 950

CLIPPING_HINTS = ("内容是这样的", "原信如下", "录在下面", "抄录如下", "全文如下", "剪下的报章")


def is_heavy_third_party_quote(text: str, genre: str) -> bool:
    """Filter out essays that mostly paste someone else's newspaper clipping or letter."""
    if genre != "杂文":
        return False
    if any(h in text for h in CLIPPING_HINTS):
        return True
    # Calculate ratio of text inside paired quotes “...” or 「...」
    quoted_chars = sum(len(m.group(0)) for m in re.finditer(r"“[^”]{40,}”|「[^」]{40,}」", text))
    return (quoted_chars / max(len(text), 1)) > 0.45


def chunk_article(doc: dict) -> list[dict]:
    paras = [p.strip() for p in doc["text"].split("\n\n") if p.strip()]
    if not paras:
        return []

    # Keep short-to-medium complete essays whole!
    if doc["char_count"] <= MAX_CHARS:
        return [
            {
                "chunk_id": f"{doc['id']}_00",
                "doc_id": doc["id"],
                "book": doc["book"],
                "genre": doc["genre"],
                "title": doc["title"],
                "split": doc["split"],
                "is_full_article": True,
                "chunk_index": 0,
                "char_count": doc["char_count"],
                "text": doc["text"],
            }
        ]

    chunks: list[dict] = []
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        text = "\n\n".join(buf)
        if len(text) >= MIN_CHARS:
            chunks.append(
                {
                    "chunk_id": f"{doc['id']}_{len(chunks):02d}",
                    "doc_id": doc["id"],
                    "book": doc["book"],
                    "genre": doc["genre"],
                    "title": doc["title"],
                    "split": doc["split"],
                    "is_full_article": False,
                    "chunk_index": len(chunks),
                    "char_count": len(text),
                    "text": text,
                }
            )
        elif chunks:
            # Merge trailing short fragment into previous chunk if reasonable
            prev = chunks[-1]
            if prev["char_count"] + len(text) + 2 <= MAX_CHARS + 250:
                prev["text"] = prev["text"] + "\n\n" + text
                prev["char_count"] = len(prev["text"])
        buf = []
        buf_len = 0

    for p in paras:
        p_len = len(p)
        if buf and buf_len + p_len + 2 > MAX_CHARS:
            flush()
        buf.append(p)
        buf_len += p_len + 2
        if buf_len >= TARGET_CHARS:
            flush()

    flush()
    return chunks


def process_split(split_name: str) -> tuple[list[dict], int]:
    src = CLEAN_DIR / f"{split_name}_articles.jsonl"
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    all_chunks: list[dict] = []
    dropped_quotes = 0
    for doc in rows:
        for c in chunk_article(doc):
            if is_heavy_third_party_quote(c["text"], c["genre"]):
                dropped_quotes += 1
                continue
            all_chunks.append(c)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = OUT_DIR / f"{split_name}_chunks.jsonl"
    with dst.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return all_chunks, dropped_quotes


def main() -> None:
    train_chunks, drop_t = process_split("train")
    eval_chunks, drop_e = process_split("eval")

    train_full = sum(1 for c in train_chunks if c["is_full_article"])
    eval_full = sum(1 for c in eval_chunks if c["is_full_article"])

    print("切分完成！")
    print(f"  训练集片段: {len(train_chunks)} 条（完整短文 {train_full} 条，平均 {sum(c['char_count'] for c in train_chunks)//len(train_chunks)} 字，筛除大段他人引文 {drop_t} 条）")
    print(f"  期末考卷片段: {len(eval_chunks)} 条（完整短文 {eval_full} 条，平均 {sum(c['char_count'] for c in eval_chunks)//len(eval_chunks)} 字，筛除大段他人引文 {drop_e} 条）")


if __name__ == "__main__":
    main()
