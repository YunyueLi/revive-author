#!/usr/bin/env python3
"""
Audit evaluation JSON or web/data.js using the target author's config:
- Mid-sentence truncation
- Preset era-drift keyword hits
- Common AI cliché hits
- Broken ebook/HTML footnote artifacts
- Character count summary

Usage:
  python3 scripts/audit_eval.py web/data.js --author luxun
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from author_config import load_author

END_PUNCT = tuple("。！？…」』”）")
ARTIFACT_RE = re.compile(r"\[\[\d+\]\]\([^)]+\)|part\d+\.xhtml|mailto:")


def load_eval(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8").strip()
    if path.suffix == ".js":
        raw = re.sub(r"^window\.__LUXUN_EVAL_DATA__\s*=\s*", "", raw).rstrip(";")
    return json.loads(raw)


def audit_group(name: str, items: list[dict], field: str, drift_words: list[str], cliche_words: list[str]) -> dict:
    trunc, drift, cliche, artifact = 0, 0, 0, 0
    lengths = []
    for i, it in enumerate(items, 1):
        txt = (it.get(field) or "").strip()
        lengths.append(len(re.sub(r"\s+", "", txt)))
        if not txt.endswith(END_PUNCT):
            trunc += 1
            print(f"  [trunc] {name} #{i}: ...{txt[-20:]!r}")
        d_hits = [w for w in drift_words if w in txt]
        if d_hits:
            drift += 1
            print(f"  [drift] {name} #{i}: {d_hits}")
        c_hits = [w for w in cliche_words if w in txt]
        if c_hits:
            cliche += 1
            print(f"  [cliche] {name} #{i}: {c_hits}")
        a_hits = ARTIFACT_RE.findall(txt)
        if a_hits:
            artifact += 1
            print(f"  [artifact] {name} #{i}: {a_hits}")
    return {
        "count": len(items),
        "trunc": trunc,
        "drift": drift,
        "cliche": cliche,
        "artifact": artifact,
        "min_chars": min(lengths) if lengths else 0,
        "max_chars": max(lengths) if lengths else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit blind-test and modern evaluation outputs.")
    parser.add_argument("target", nargs="?", default="web/data.js", help="Path to eval JSON or web/data.js")
    parser.add_argument("--author", default="luxun", help="Author config ID under authors/<id>/author.json")
    args = parser.parse_args()

    cfg = load_author(args.author)
    drift_words = cfg.get("drift_words", [])
    cliche_words = cfg.get("cliche_words", [])
    target = Path(args.target)
    data = load_eval(target)

    print(f"Auditing: {target} (author={cfg['id']} / {cfg['name']})")
    b_res = audit_group("blind_ft", data.get("blind_heldout", []), "luxun_finetuned_output", drift_words, cliche_words)
    m_base = audit_group("modern_base", data.get("modern_2026", []), "baseline_output", drift_words, cliche_words)
    m_ft = audit_group("modern_ft", data.get("modern_2026", []), "luxun_finetuned_output", drift_words, cliche_words)
    print("\nSummary:")
    print("  blind_ft   :", json.dumps(b_res, ensure_ascii=False))
    print("  modern_base:", json.dumps(m_base, ensure_ascii=False))
    print("  modern_ft  :", json.dumps(m_ft, ensure_ascii=False))
    if b_res["trunc"] or m_ft["trunc"] or b_res["artifact"] or m_ft["artifact"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
