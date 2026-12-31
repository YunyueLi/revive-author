#!/usr/bin/env python3
"""
Audit evaluation JSON or web/data.js for:
- Mid-sentence truncation
- Preset era-drift keyword hits
- Common AI cliché hits
- Broken ebook/HTML footnote artifacts
- Character count summary

Usage:
  python3 scripts/audit_eval.py web/data.js
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

END_PUNCT = tuple("。！？…」』”）")
DRIFT_WORDS = [
    "申报", "时事新报", "艺术新闻", "国民新闻", "梁实秋", "国民党", "党军", "北洋",
    "租界", "一九二", "一九三", "北京记", "署名", "旅隼", "军阀", "大帅", "民国", "洋车",
]
CLICHE_WORDS = [
    "总而言之", "综上所述", "归根结底", "不可否认", "双刃剑", "值得注意的是",
    "在这个快速发展的时代", "深刻揭示了", "这不仅是", "让我们共同", "值得我们深思",
]
ARTIFACT_RE = re.compile(r"\[\[\d+\]\]\([^)]+\)|part\d+\.xhtml|mailto:")


def load_eval(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8").strip()
    if path.suffix == ".js":
        raw = re.sub(r"^window\.__LUXUN_EVAL_DATA__\s*=\s*", "", raw).rstrip(";")
    return json.loads(raw)


def audit_group(name: str, items: list[dict], field: str) -> dict:
    trunc, drift, cliche, artifact = 0, 0, 0, 0
    lengths = []
    for i, it in enumerate(items, 1):
        txt = (it.get(field) or "").strip()
        lengths.append(len(re.sub(r"\s+", "", txt)))
        if not txt.endswith(END_PUNCT):
            trunc += 1
            print(f"  [trunc] {name} #{i}: ...{txt[-20:]!r}")
        d_hits = [w for w in DRIFT_WORDS if w in txt]
        if d_hits:
            drift += 1
            print(f"  [drift] {name} #{i}: {d_hits}")
        c_hits = [w for w in CLICHE_WORDS if w in txt]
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
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("web/data.js")
    data = load_eval(target)
    print(f"Auditing: {target}")
    b_res = audit_group("blind_ft", data.get("blind_heldout", []), "luxun_finetuned_output")
    m_base = audit_group("modern_base", data.get("modern_2026", []), "baseline_output")
    m_ft = audit_group("modern_ft", data.get("modern_2026", []), "luxun_finetuned_output")
    print("\nSummary:")
    print("  blind_ft   :", json.dumps(b_res, ensure_ascii=False))
    print("  modern_base:", json.dumps(m_base, ensure_ascii=False))
    print("  modern_ft  :", json.dumps(m_ft, ensure_ascii=False))
    if b_res["trunc"] or m_ft["trunc"] or b_res["artifact"] or m_ft["artifact"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
