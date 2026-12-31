#!/usr/bin/env python3
"""
Prompt-Inversion SFT Dataset Builder (倒推题目生成微调题库).

Takes each cleaned author passage and asks an OpenAI-compatible LLM
(local Ollama / vLLM strongly recommended) to synthesize a natural writing
prompt, producing standard ChatML JSONL:

  {"messages": [
      {"role": "system", "content": "..."},
      {"role": "user", "content": "<inverted prompt>"},
      {"role": "assistant", "content": "<authentic passage>"}
  ]}

Example (local Ollama):
  python3 scripts/build_sft_dataset.py --dry-run --limit 5
  python3 scripts/build_sft_dataset.py \
      --base-url http://127.0.0.1:11434/v1 \
      --model qwen2.5:14b \
      --limit 5
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from pathlib import Path

from author_config import PROJECT_ROOT, load_author

CHUNK_DIR = PROJECT_ROOT / "data" / "chunks"
SFT_DIR = PROJECT_ROOT / "data" / "sft"

INVERSION_INSTRUCTION = """你是一位精通文学的数据工程专家。下面给出一段{author_name}本人的原文片段（出处：《{book}》·《{title}》，体裁：{genre}）。

你的任务是为这段原文“倒推”一条自然、具体的中文写作请求（作为微调数据的 user prompt），使得这段原文恰好是该请求最贴切的回答。

请根据本条指定的任务类型生成：
{task_spec}

严格要求：
1. 不要在提问中提及“{author_name}”“模仿{author_name}”或原文篇名。
2. 不要照抄原文里的金句或特有比喻，只概括要写的主题、对象、情绪基调或大意。
3. 提问必须像真实人类会发出的写作指令，长度控制在 30–140 字之间。
4. 只输出最终给用户的那一段提问文本本身，不要加任何前后缀或引号。

【原文】
{passage}
"""

TASK_SPECS = {
    "essay_topic": (
        "类型：命题写作。\n"
        "请倒推出一个自然、凝练的写作命题或随笔请求（例如：“写一段五六百字的短评，谈谈……”或“写一幕场景，描写……”），"
        "尽量抽象为普遍可感的题材，避免罗列冷僻旧人名、旧报刊名或具体年月日。"
    ),
    "plain_rewrite": (
        "类型：大白话改写。\n"
        "先把这段原文的内容压缩改写成一段平淡、直白的现代大白话草稿（约 60–120 字，去掉文采和反讽），"
        "然后写成一句改写请求：“请帮我把下面这段干巴巴的草稿改写得更有锋芒和画面感：\\n\\n<你的平淡草稿>”"
    ),
    "commentary": (
        "类型：现象点评。\n"
        "假设有人向你描述了原文所针对的那种社会现象、世态人情或困境（用今天人能听懂的话转述，不提旧人名），"
        "然后问：“你怎么看这种现象？写一段短评。”"
    ),
}


def pick_task_type(chunk: dict, rng: random.Random) -> str:
    genre = chunk.get("genre", "杂文")
    if genre == "杂文":
        return rng.choices(["essay_topic", "commentary", "plain_rewrite"], weights=[0.45, 0.35, 0.20])[0]
    if genre == "小说":
        return rng.choices(["essay_topic", "plain_rewrite"], weights=[0.75, 0.25])[0]
    return rng.choices(["essay_topic", "plain_rewrite"], weights=[0.70, 0.30])[0]


def call_chat_api(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    timeout: int = 60,
    max_retries: int = 4,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.6,
        "max_tokens": 300,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_err = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choice = body["choices"][0]
                content = (choice["message"].get("content") or "").strip()
                if len(content) >= 2 and content[0] in '「“"' and content[-1] in '」”"':
                    content = content[1:-1].strip()
                if not content:
                    raise RuntimeError("empty content returned")
                return content
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, RuntimeError, TimeoutError) as e:
            last_err = e
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"API call failed after {max_retries} retries: {last_err}")


def interleave_by_book(chunks: list[dict]) -> list[dict]:
    groups: dict[str, deque[dict]] = defaultdict(deque)
    for c in chunks:
        groups[c["book"]].append(c)
    ordered: list[dict] = []
    keys = sorted(groups.keys())
    while True:
        added = False
        for k in keys:
            if groups[k]:
                ordered.append(groups[k].popleft())
                added = True
        if not added:
            break
    return ordered


def build_split(
    split: str,
    author_cfg: dict,
    base_url: str,
    api_key: str,
    model: str,
    limit: int | None,
    workers: int,
    dry_run: bool,
    stratified: bool = False,
) -> None:
    src = CHUNK_DIR / f"{split}_chunks.jsonl"
    if not src.exists():
        raise SystemExit(f"Missing {src}. Run scripts/chunk_corpus.py first.")

    chunks = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    if stratified:
        chunks = interleave_by_book(chunks)
    if limit is not None:
        chunks = chunks[:limit]

    SFT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SFT_DIR / f"{split}.jsonl"
    meta_path = SFT_DIR / f"{split}_with_meta.jsonl"

    done_ids: set[str] = set()
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["chunk_id"])

    todo = [c for c in chunks if c["chunk_id"] not in done_ids]
    print(f"[{split}] 总片段: {len(chunks)} | 已完成: {len(done_ids)} | 待处理: {len(todo)}")

    if dry_run:
        rng = random.Random(42)
        for c in todo[:3]:
            t = pick_task_type(c, rng)
            print(f"  [dry-run] {c['chunk_id']} ({c['book']}/{c['title']}, {c['char_count']}字) -> task={t}")
        return

    if not todo:
        print(f"[{split}] 全部已完成，无需重复生成。")
        return

    rng = random.Random(42)
    task_map = {c["chunk_id"]: pick_task_type(c, rng) for c in chunks}

    def process_one(c: dict) -> dict:
        task_type = task_map[c["chunk_id"]]
        prompt = INVERSION_INSTRUCTION.format(
            author_name=author_cfg["name"],
            book=c["book"],
            title=c["title"],
            genre=c["genre"],
            task_spec=TASK_SPECS[task_type],
            passage=c["text"],
        )
        user_prompt = call_chat_api(base_url, api_key, model, prompt)
        return {
            "chunk_id": c["chunk_id"],
            "book": c["book"],
            "title": c["title"],
            "genre": c["genre"],
            "task_type": task_type,
            "messages": [
                {"role": "system", "content": author_cfg["system_prompt"]},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": c["text"]},
            ],
        }

    completed = 0
    failed = 0
    with out_path.open("a", encoding="utf-8") as f_out, meta_path.open("a", encoding="utf-8") as f_meta:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(process_one, c): c for c in todo}
            for fut in concurrent.futures.as_completed(futs):
                c = futs[fut]
                try:
                    rec = fut.result()
                    f_out.write(json.dumps({"messages": rec["messages"]}, ensure_ascii=False) + "\n")
                    f_out.flush()
                    f_meta.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f_meta.flush()
                    completed += 1
                    if completed % 20 == 0 or completed == len(todo):
                        print(f"  [{split}] 进度: {completed}/{len(todo)} (失败: {failed})")
                except Exception as e:
                    failed += 1
                    print(f"  [error] 失败 {c['chunk_id']}: {e}", file=sys.stderr)

    print(f"[{split}] 本轮结束：成功 {completed}，失败 {failed}。输出文件：{out_path}")
    if failed > 0:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build prompt-inversion SFT JSONL via an explicit OpenAI-compatible endpoint (local Ollama/vLLM recommended)."
    )
    parser.add_argument("--author", default="luxun", help="Author config ID under authors/<id>/author.json")
    parser.add_argument("--split", choices=["train", "eval", "all"], default="train")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of chunks per split (recommend --limit 5 first)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent request workers")
    parser.add_argument("--model", default=os.environ.get("TEACHER_MODEL", ""), help="Model name (required unless --dry-run)")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""), help="OpenAI-compatible base URL (e.g. http://127.0.0.1:11434/v1)")
    parser.add_argument("--dry-run", action="store_true", help="Preview plan without calling any API")
    parser.add_argument("--stratified", action="store_true", help="Interleave chunks across all books before limiting")
    args = parser.parse_args()

    author_cfg = load_author(args.author)
    api_key = os.environ.get("OPENAI_API_KEY", "local")
    if not args.dry_run and (not args.base_url or not args.model):
        raise SystemExit(
            "请显式指定 --base-url 和 --model（推荐先用本机 Ollama / vLLM，或加 --dry-run 离线预览）：\n"
            f"  python3 scripts/build_sft_dataset.py --author {args.author} --dry-run --limit 5\n"
            f"  python3 scripts/build_sft_dataset.py --author {args.author} --base-url http://127.0.0.1:11434/v1 --model qwen2.5:14b --limit 5"
        )

    splits = ["train", "eval"] if args.split == "all" else [args.split]
    for s in splits:
        build_split(s, author_cfg, args.base_url, api_key, args.model, args.limit, args.workers, args.dry_run, args.stratified)


if __name__ == "__main__":
    main()
