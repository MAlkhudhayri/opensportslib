"""Build the B0-B4 ladder table from the run outputs.

Reads the rule scores (outputs/b0_*/map_results.json), the re-ranking
experiment (outputs/rerank), and every headers/runs/*/summary.json, then writes
notes/ladder.md and notes/ladder.csv.

    python collect_results.py
"""

import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

HOME = Path("/home/alkhudmk/ai4sports_semester2")
RUNS = HOME / "headers/runs"
OUT = HOME / "notes"
DELTAS = [1, 2, 3, 4, 5]

MODEL_NAMES = {
    "b1": "B1 MLP (per-frame, flattened)",
    "b2": "B2 1D temporal conv (flattened)",
    "b3": "B3 per-frame GNN + GRU",
    "b4": "B4 spatiotemporal GNN",
}


def tight(d):
    return st.mean(d[f"{k}s"] for k in DELTAS) * 100


def rule_rows(path, tag):
    rows = []
    for variant, r in json.loads(Path(path).read_text()).items():
        rows.append(dict(method=f"B0 {variant}", family="B0 rules", protocol=tag, seeds=1,
                         tight=tight(r["mAP_per_delta"]), tight_sd=0.0,
                         map1=r["mAP_per_delta"]["1s"] * 100,
                         recall=r["recall_at_1s"] * 100, precision=r["precision_at_1s"] * 100,
                         npred=r["num_predictions"], params=0, minutes=0.0, val=float("nan")))
    return rows


def run_rows():
    groups = defaultdict(list)
    for f in sorted(RUNS.glob("*/summary.json")):
        s = json.loads(f.read_text())
        name = f.parent.name
        key = name[:-3] if name[-3:-1] == "_s" else name          # strip _s<seed>
        groups[key].append(s)

    rows = []
    for key, runs in sorted(groups.items()):
        first = runs[0]
        model, protocol = first["model"], first["protocol"]
        label = MODEL_NAMES[model]
        family = "ablation" if key.startswith("abl_") else f"{model.upper()} main"
        if key.startswith("abl_"):
            what = key.replace(f"abl_{model}_", "").replace("edge_", "edges=").replace("conv_", "conv=")
            label = f"{label.split(' ')[0]} {what}"
        scored = []
        for s in runs:
            k = next(x for x in s["test"] if not x.endswith("@thr"))
            scored.append((s["test"][k], s["test"][k + "@thr"], s))
        mean = lambda fn: st.mean(fn(a, b, c) for a, b, c in scored)
        rows.append(dict(
            method=label, family=family, protocol=protocol, seeds=len(runs),
            tight=mean(lambda r, q, s: tight(r["mAP_per_delta"])),
            tight_sd=(st.stdev(tight(r["mAP_per_delta"]) for r, _, _ in scored) if len(runs) > 1 else 0.0),
            map1=mean(lambda r, q, s: r["mAP_per_delta"]["1s"] * 100),
            recall=mean(lambda r, q, s: q["recall_at_1s"] * 100),
            precision=mean(lambda r, q, s: q["precision_at_1s"] * 100),
            npred=mean(lambda r, q, s: q["num_predictions"]),
            params=first["params"], minutes=mean(lambda r, q, s: s["train_time_s"] / 60),
            val=mean(lambda r, q, s: s["best_val_ap1s_pseudo"])))
    return rows


def table(rows, title):
    lines = [f"### {title}", "",
             "| Method | Seeds | Tight avg mAP | mAP@1s | Recall@1s | Prec@1s | #pred | Params | Train (min) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["tight"]):
        sd = f" ± {r['tight_sd']:.1f}" if r["seeds"] > 1 else ""
        params = f"{r['params']/1000:.0f}k" if r["params"] else "—"
        mins = f"{r['minutes']:.0f}" if r["minutes"] else "—"
        lines.append(f"| {r['method']} | {r['seeds']} | **{r['tight']:.1f}**{sd} | {r['map1']:.1f} | "
                     f"{r['recall']:.1f} | {r['precision']:.1f} | {r['npred']:.0f} | {params} | {mins} |")
    return lines + [""]


def main():
    rows = (rule_rows(HOME / "outputs/b0_final/map_results.json", "pseudo")
            + rule_rows(HOME / "outputs/b0_period2/map_results.json", "human")
            + rule_rows(HOME / "outputs/rerank/map_results.json", "pseudo")
            + run_rows())

    main_rows = [r for r in rows if r["protocol"] == "pseudo" and r["family"] != "ablation"]
    abl_rows = [r for r in rows if r["family"] == "ablation"]
    human_rows = [r for r in rows if r["protocol"] == "human"]

    md = ["# Header spotting: B0-B4 ladder", "",
          "Test game 128083 (2022 final), 105 in-play human-labelled headers. Scored with",
          "`GroundTruth` + `evaluate` from opensportslib's `scripts/run_h5_header_rule_inference.py`.",
          "Recall and precision are at the run's own confidence threshold.", ""]
    md += table(main_rows, "Main protocol: train 56 games (skeleton_recall pseudo-labels), test the final (human labels)")
    md += table(abl_rows, "Graph ablation (seed 0, main protocol)")
    md += table(human_rows, "Human-only protocol: train final period 1 (48 headers), test period 2 (57 headers)")
    (OUT / "ladder.md").write_text("\n".join(md))

    with open(OUT / "ladder.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT/'ladder.md'} and {OUT/'ladder.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
