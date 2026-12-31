#!/usr/bin/env python3
"""
Clean public-domain Lu Xun works into pure author prose (removing publisher
footnotes, footnote markers, hard line wraps, directories/introductions, and
separating publication dates into metadata), then split into stratified
train / held-out evaluation sets.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from author_config import PROJECT_ROOT, load_author

OUT_DIR = PROJECT_ROOT / "data" / "cleaned"

BOOK_GENRE = {
    "呐喊": "小说",
    "彷徨": "小说",
    "故事新编": "小说",
    "朝花夕拾": "散文",
    "野草": "散文诗",
    "坟": "杂文",
    "热风": "杂文",
    "华盖集": "杂文",
    "华盖集续编": "杂文",
    "华盖集续编的续编": "杂文",
    "而已集": "杂文",
    "三闲集": "杂文",
    "二心集": "杂文",
}

SKIP_FILENAME_KEYWORDS = ("目录", "简介", "总目", "说明", "README")

FULLWIDTH_ASCII_MAP = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
)

FOOTNOTE_START_RE = re.compile(
    r"^(?:□\s*注\s*释|【\s*注\s*释\s*】|注\s*释\s*$|〔\s*[0-9０-９]+\s*〕|［\s*[0-9０-９]+\s*］|\[[0-9]+\]|[⑴-⒇]|[①-⑳])"
)
# Numbered footnote marker inline: 〔1〕, 〔１２〕, ［１］, ⑴-⒇, ①-⑳
INLINE_FOOTNOTE_RE = re.compile(
    r"(?:〔\s*[0-9０-９]+\s*〕|［\s*[0-9０-９]+\s*］|[⑴-⒇]|[①-⑳])"
)
# Date signature line at end of article
DATE_LINE_RE = re.compile(
    r"^(?:(?:一九|一八|民国)[〇○零一二三四五六七八九十廿卅\d]{2,4}年|[一二三四五六七八九十\d]{1,2}月[一二三四五六七八九十\d]{1,3}日|鲁迅(?:记于|写于|作于)?).{0,28}[。\.）)]?$"
)
AUTHOR_BYLINE_RE = re.compile(r"^[·・•\-\s]*鲁\s*迅(?:《[^》]+》)?[·・•\-\s]*$")


def strip_code_fences(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[^\n]*\n?", "", text)
    if text.endswith("```"):
        text = re.sub(r"\n?```$", "", text)
    return text.strip("\n")


def strip_embedded_toc(lines: list[str]) -> list[str]:
    """Remove leading book TOC blocks such as '《野草》目录：'."""
    if not lines:
        return lines
    first_nonempty = next((i for i, l in enumerate(lines) if l.strip()), None)
    if first_nonempty is None:
        return lines
    if re.match(r"^《[^》]+》\s*目录[：:]?$", lines[first_nonempty].strip()):
        # Skip until double blank line or centered title after TOC
        i = first_nonempty + 1
        blank_run = 0
        while i < len(lines):
            if not lines[i].strip():
                blank_run += 1
                if blank_run >= 2:
                    return lines[i + 1 :]
            else:
                blank_run = 0
            i += 1
    return lines


def find_footnote_section_start(lines: list[str]) -> int | None:
    """Locate the start line index of the trailing publisher footnote section."""
    n = len(lines)
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if re.match(r"^(?:□\s*注\s*释|【\s*注\s*释\s*】|注\s*释\s*$)", s):
            return i
        # Leading numbered footnote marker: verify it starts a footnote block
        # (not an in-body numbered point) by checking typical editorial wording
        # or being in the back half with footnote #1.
        m = re.match(r"^(?:〔\s*([0-9０-９]+)\s*〕|［\s*([0-9０-９]+)\s*］|([⑴①]))", s)
        if m:
            num_str = (m.group(1) or m.group(2) or "1").translate(FULLWIDTH_ASCII_MAP)
            is_one = num_str == "1"
            editorial_hint = any(
                k in s
                for k in (
                    "本篇最初",
                    "本篇",
                    "最初发表",
                    "最初印入",
                    "最初收入",
                    "发表于",
                    "据报刊",
                    "语见",
                    "原题",
                    "一二八战争",
                    "记录稿",
                    "见《",
                    "作者",
                )
            )
            if is_one and (editorial_hint or i >= n * 0.35):
                return i
    return None


def merge_hard_wrapped_paragraphs(lines: list[str]) -> list[str]:
    """
    Convert raw OCR/e-book hard-wrapped lines into natural paragraphs.
    Handles two formats present in the raw corpus:
    1) Already one-paragraph-per-line with blank lines between paragraphs.
    2) Fixed-width (~38-42 fullwidth char) hard-wrapped lines where new
       paragraphs begin with 2+ spaces or fullwidth space (\u3000) or blank line.
    """
    # Detect whether this file uses hard-wrapping (many non-empty consecutive lines)
    consec = 0
    max_consec = 0
    for l in lines:
        if l.strip():
            consec += 1
            max_consec = max(max_consec, consec)
        else:
            consec = 0
    is_hard_wrapped = max_consec >= 3

    paragraphs: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        joined = "".join(buf)
        joined = re.sub(r"[ \t\u3000]+", " ", joined).strip()
        # Remove spaces between CJK characters caused by joining wrapped lines
        joined = re.sub(r"(?<=[\u4e00-\u9fff，。！？；：、）】》”’])\s+(?=[\u4e00-\u9fff（【《“‘])", "", joined)
        if joined:
            paragraphs.append(joined)
        buf.clear()

    for raw in lines:
        if not raw.strip():
            flush()
            continue
        has_indent = raw.startswith("\u3000") or raw.startswith("  ")
        stripped = raw.strip()
        if not is_hard_wrapped:
            flush()
            buf.append(stripped)
            flush()
        else:
            if has_indent and buf:
                flush()
            buf.append(stripped)
    flush()
    return paragraphs


def clean_article(raw_text: str, filename_title: str) -> tuple[str, str | None, dict]:
    text = strip_code_fences(raw_text)
    lines = text.splitlines()
    lines = strip_embedded_toc(lines)

    fn_idx = find_footnote_section_start(lines)
    removed_footnotes = fn_idx is not None
    if fn_idx is not None:
        lines = lines[:fn_idx]

    # Pre-clean lines: fix footnote markers split across a hard wrap like "〔２\n〕"
    pre_joined = "\n".join(lines)
    pre_joined = re.sub(r"([〔［])\s*([0-9０-９]+)\s*\n\s*([〕］])", r"\1\2\3", pre_joined)
    lines = pre_joined.splitlines()

    # Drop leading title / byline lines
    cleaned_lines: list[str] = []
    body_started = False
    norm_title = re.sub(r"[\s《》“”\"'·—\-_（）()0-9０-９]+", "", filename_title)

    for line in lines:
        s = line.strip()
        if not body_started:
            if not s:
                continue
            if AUTHOR_BYLINE_RE.match(s):
                continue
            s_no_fn = INLINE_FOOTNOTE_RE.sub("", s).strip()
            norm_s = re.sub(r"[\s《》“”\"'·—\-_（）()0-9０-９]+", "", s_no_fn)
            if norm_s and norm_title and (norm_s == norm_title or norm_title in norm_s and len(norm_s) <= len(norm_title) + 4):
                continue
            body_started = True
        cleaned_lines.append(line)

    paragraphs = merge_hard_wrapped_paragraphs(cleaned_lines)

    # Clean inline footnote markers and normalize fullwidth ASCII
    clean_paras: list[str] = []
    for p in paragraphs:
        p = INLINE_FOOTNOTE_RE.sub("", p)
        p = p.translate(FULLWIDTH_ASCII_MAP)
        # Clean stray footnote lines if any slipped through
        if re.match(r"^(?:□\s*注\s*释|注\s*释\s*$)", p):
            break
        p = re.sub(r"\s{2,}", " ", p).strip()
        if p:
            clean_paras.append(p)

    # Extract trailing date/place signature lines into metadata so fine-tuning
    # doesn't teach the model to append "一九二五年五月" to every reply.
    written_dates: list[str] = []
    while clean_paras and len(clean_paras[-1]) <= 36 and DATE_LINE_RE.match(clean_paras[-1]):
        written_dates.insert(0, clean_paras.pop())

    # Remove leading subtitle/dedication if pure byline slipped through
    while clean_paras and AUTHOR_BYLINE_RE.match(clean_paras[0]):
        clean_paras.pop(0)

    body = "\n\n".join(clean_paras).strip()
    written_date = " ".join(written_dates) if written_dates else None
    meta = {
        "removed_footnotes": removed_footnotes,
        "paragraph_count": len(clean_paras),
        "char_count": len(body),
    }
    return body, written_date, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean public-domain author corpus using authors/<id>/author.json.")
    parser.add_argument("--author", default="luxun", help="Author config ID under authors/<id>/author.json")
    parser.add_argument("--input", default=None, help="Override raw corpus root directory")
    args = parser.parse_args()

    cfg = load_author(args.author)
    raw_root = Path(args.input) if args.input else (PROJECT_ROOT / cfg["raw_dir"])
    book_whitelist: dict[str, str] = cfg.get("books") or BOOK_GENRE

    if not raw_root.exists():
        raise SystemExit(f"Raw corpus not found at {raw_root}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    articles: list[dict] = []
    skipped: list[str] = []
    seen_fingerprints: set[str] = set()

    for book_dir in sorted(raw_root.iterdir()):
        if not book_dir.is_dir():
            continue
        book = book_dir.name
        if book_whitelist and book not in book_whitelist:
            skipped.append(f"{book}/ (not in author.json books whitelist)")
            continue
        genre = book_whitelist.get(book, "其他")
        for fpath in sorted(book_dir.glob("*")):
            if not fpath.is_file():
                continue
            if any(k in fpath.name for k in SKIP_FILENAME_KEYWORDS):
                skipped.append(f"{book}/{fpath.name}")
                continue
            title = fpath.stem
            raw = fpath.read_text(encoding="utf-8", errors="ignore")
            body, written_date, meta = clean_article(raw, title)
            if meta["char_count"] < 120:
                skipped.append(f"{book}/{fpath.name} (too short: {meta['char_count']} chars)")
                continue

            fp = hashlib.md5(re.sub(r"\s+", "", body[:240]).encode("utf-8")).hexdigest()
            if fp in seen_fingerprints:
                skipped.append(f"{book}/{fpath.name} (duplicate text)")
                continue
            seen_fingerprints.add(fp)

            doc_id = hashlib.md5(f"{book}/{title}".encode("utf-8")).hexdigest()[:10]
            articles.append(
                {
                    "id": doc_id,
                    "book": book,
                    "genre": genre,
                    "title": title,
                    "written_date": written_date,
                    "char_count": meta["char_count"],
                    "paragraph_count": meta["paragraph_count"],
                    "removed_footnotes": meta["removed_footnotes"],
                    "text": body,
                }
            )

    # Deterministic stratified split: hold out ~15% per book (at least 1 per book)
    # for final blind testing and overfitting check.
    by_book: dict[str, list[dict]] = defaultdict(list)
    for a in articles:
        by_book[a["book"]].append(a)

    train_docs: list[dict] = []
    eval_docs: list[dict] = []

    for book, docs in sorted(by_book.items()):
        # Sort deterministically by hash of id so split is reproducible and unbiased
        docs_sorted = sorted(docs, key=lambda d: hashlib.sha256(d["id"].encode()).hexdigest())
        n_eval = max(1, round(len(docs_sorted) * 0.15))
        for idx, d in enumerate(docs_sorted):
            if idx < n_eval:
                d["split"] = "eval"
                eval_docs.append(d)
            else:
                d["split"] = "train"
                train_docs.append(d)

    all_docs = train_docs + eval_docs

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(OUT_DIR / "all_articles.jsonl", all_docs)
    write_jsonl(OUT_DIR / "train_articles.jsonl", train_docs)
    write_jsonl(OUT_DIR / "eval_articles.jsonl", eval_docs)

    # Audit for any residual footnote pollution
    residual_hits = []
    for d in all_docs:
        if re.search(r"□\s*注释|本篇最初发表于|〔\s*\d+\s*〕|［\s*\d+\s*］|[⑴-⒇①-⑳]", d["text"]):
            residual_hits.append(f"{d['book']}/{d['title']}")

    summary = {
        "total_articles": len(all_docs),
        "train_articles": len(train_docs),
        "eval_articles": len(eval_docs),
        "total_chars": sum(d["char_count"] for d in all_docs),
        "train_chars": sum(d["char_count"] for d in train_docs),
        "eval_chars": sum(d["char_count"] for d in eval_docs),
        "skipped": skipped,
        "residual_footnote_hits": residual_hits,
        "by_book": {
            b: {
                "genre": BOOK_GENRE.get(b, "其他"),
                "total": len(ds),
                "train": sum(1 for x in ds if x["split"] == "train"),
                "eval": sum(1 for x in ds if x["split"] == "eval"),
                "chars": sum(x["char_count"] for x in ds),
            }
            for b, ds in sorted(by_book.items())
        },
    }
    (OUT_DIR / "corpus_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"清洗完成！共保留 {len(all_docs)} 篇纯净正文（合计 {summary['total_chars']:,} 字）")
    print(f"  训练集: {len(train_docs)} 篇 ({summary['train_chars']:,} 字)")
    print(f"  期末盲测留出集: {len(eval_docs)} 篇 ({summary['eval_chars']:,} 字)")
    print(f"  跳过非正文/过短篇目: {len(skipped)} 篇")
    print(f"  注释残留审计命中: {len(residual_hits)} 篇")
    if residual_hits:
        print("  ⚠️ 残留篇目:", residual_hits[:10])


if __name__ == "__main__":
    main()
