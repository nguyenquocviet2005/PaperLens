"""Tabulate results and compare every configuration with production (paired bootstrap).

    python -m evaluation.chunking_bench.report --split test [--filter dense] [--subset-of X]
"""

from __future__ import annotations

import argparse
import json

from .evaluate import paired_bootstrap
from .run import RESULTS

BASELINE = "prod_s2b__hybrid-bge-small"


def load(split: str) -> dict[str, dict]:
    out = {}
    for path in sorted((RESULTS / split).glob("*.json")):
        out[path.stem] = json.loads(path.read_text())
    return out


def table(split: str, key_budget: int = 1024, contains: str | None = None,
          baseline: str = BASELINE, n_boot: int = 2000) -> str:
    runs = load(split)
    if contains:
        runs = {k: v for k, v in runs.items() if contains in k or k == baseline}
    base = runs.get(baseline)
    rows = []
    for name, r in runs.items():
        s = r["summary"]
        row = {
            "config": name.replace("__", "  |  "),
            "n": r["n_questions"],
            "units": r["units_per_paper"],
            "tok": r["search_tokens_mean"],
            **{f"R@{b}": s[f"recall@{b}"] for b in (512, 1024, 2048, 4000)},
            f"Hit50@{key_budget}": s[f"hit50@{key_budget}"],
        }
        if base and name != baseline and base["n_questions"] == r["n_questions"]:
            d = paired_bootstrap(base["per_question"], r["per_question"], f"recall@{key_budget}", n_boot)
            row["delta"] = f"{d['delta']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
        else:
            row["delta"] = "baseline" if name == baseline else ""
        rows.append(row)
    rows.sort(key=lambda r: -r[f"R@{key_budget}"])
    cols = ["config", "units", "tok", "R@512", "R@1024", "R@2048", "R@4000",
            f"Hit50@{key_budget}", "delta"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(f"{v:.3f}" if isinstance(v, float) and c.startswith(("R@", "Hit")) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--budget", type=int, default=1024)
    ap.add_argument("--filter", default=None)
    ap.add_argument("--baseline", default=BASELINE)
    a = ap.parse_args()
    print(table(a.split, a.budget, a.filter, a.baseline))
