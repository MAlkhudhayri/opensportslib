"""Score video spotting predictions with the per-game evaluator used for tracking.

opensportslib's E2E runner writes predictions as an OSL v2 JSON: one entry per
video with events {label, position_ms, confidence} on the video clock. This
converts them to UTC with each game's video UTC_time_start, writes one
per-game prediction file per class in the layout pff_eval.score_games reads,
and scores every class against the GAR10 annotation directories, so the video
rows land in the same table as the tracking rows (mean over test games of the
tight-average mAP, plus the pooled figure).

    python score_video_preds.py <pred.json> <out_dir> [--source gar10]
"""

import argparse
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(n):
    s = importlib.util.spec_from_file_location(n, HERE / f"{n}.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def utc_ms(s):
    return int(round(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000))


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S.%f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred"); ap.add_argument("out")
    ap.add_argument("--source", default="gar10", choices=["gar10", "fdp", "pff"])
    ap.add_argument("--classes", default=None, help="comma-separated subset")
    a = ap.parse_args()
    lab = load({"gar10": "gar10_labels", "fdp": "fdp_labels", "pff": "pff_labels"}[a.source])
    pe = load("pff_eval")
    games = load("gar10_labels").games()                    # video UTC start per game id
    pred = json.load(open(a.pred))
    by_game = {}
    for item in pred["data"]:
        gid = Path(item["inputs"][0]["path"]).stem
        by_game[gid] = item["events"]
    classes = a.classes.split(",") if a.classes else sorted({e["label"] for ev in by_game.values() for e in ev})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    table = {}
    for c in classes:
        tag = c.lower().replace(" ", "_")
        paths = {}
        for gid, ev in by_game.items():
            v0 = utc_ms(games[gid]["video_utc_start"])
            events = [{"head": "Actions", "label": "Header", "confidence_score": float(e["confidence"]),
                       "timestamp_utc": iso(v0 + int(e["position_ms"]))} for e in ev if e["label"] == c]
            p = out / "preds" / tag / f"{gid}.json"; p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"version": "2.0", "task": "action_spotting", "dataset_name": "video",
                                     "data": [{"id": gid, "events": events}]}))
            paths[gid] = p
        try:
            r = pe.score_games(paths, out / "work" / tag, name="video", label=c, annot_dir=lab.annot_dir(c))
            table[c] = {"mean_tight_avg_mAP": r["mean_tight_avg_mAP"], "sd": r["sd_tight_avg_mAP"], "pooled": r["pooled"], "n_games": r["n_games"]}
        except Exception as e:
            table[c] = {"error": repr(e)[:200]}
    (out / "scores.json").write_text(json.dumps(table, indent=1))
    print(f"{'class':26s} {'tight':>6s} {'sd':>5s} {'pooledAP':>8s} {'R@1s':>5s} {'P@1s':>5s}")
    vals = []
    for c in classes:
        t = table[c]
        if "error" in t:
            print(f"{c:26s} error: {t['error']}"); continue
        p = t["pooled"]; vals.append(100 * t["mean_tight_avg_mAP"])
        print(f"{c:26s} {100*t['mean_tight_avg_mAP']:6.1f} {100*t['sd']:5.1f} {100*p['AP']:8.1f} {100*p['recall']:5.1f} {100*p['precision']:5.1f}")
    if vals:
        print(f"{'mean over classes':26s} {sum(vals)/len(vals):6.1f}")


if __name__ == "__main__":
    main()
