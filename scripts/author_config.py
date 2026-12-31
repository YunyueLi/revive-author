#!/usr/bin/env python3
"""Shared loader for per-author JSON configs under authors/<author_id>/author.json."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUTHORS_DIR = PROJECT_ROOT / "authors"


def load_author(author_id: str = "luxun") -> dict:
    cfg_path = AUTHORS_DIR / author_id / "author.json"
    if not cfg_path.exists():
        available = sorted(
            p.name for p in AUTHORS_DIR.iterdir()
            if p.is_dir() and not p.name.startswith("_") and (p / "author.json").exists()
        ) if AUTHORS_DIR.exists() else []
        raise SystemExit(
            f"未找到作者配置：{cfg_path}\n"
            f"可用作者：{available or ['(无)']}\n"
            f"你可以复制 authors/_template/ 到 authors/{author_id}/ 并填写 author.json。"
        )
    return json.loads(cfg_path.read_text(encoding="utf-8"))
