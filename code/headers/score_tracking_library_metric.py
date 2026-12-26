"""Score tracking predictions with the library's E2E table metric (compute_average_precision
at tolerances 0..4 s on a 25/12 fps frame axis), so tracking and video rows share one metric.

    python score_tracking_library_metric.py <run_dir> <annotations_test.json> [--mode all|thr]
"""
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/alkhudmk/ai4sports_semester2/opensportslib")
from opensportslib.metrics.localization_metric import compute_average_precision
HERE = Path(__file__).resolve().parent
FPS = 25 / 12          # the OpenCV loader's effective rate at extract_fps 2 on 25 fps video
TOL_S = [0, 1, 2, 3, 4]

def utc_ms(s): return int(round(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("annot"); ap.add_argument("--mode", default="all")
    a = ap.parse_args()
    run = Path(a.run); summ = json.load(open(run / "summary.json")); classes = summ["classes"]
    ann = json.load(open(a.annot)); games = {d["id"]: d for d in ann["data"]}
    v0 = {g: utc_ms(d["inputs"][0]["UTC_time_start"]) for g, d in games.items()}
    truth = {c: {g: [int(round(e["position_ms"] / 1000 * FPS)) for e in d["events"] if e["label"] == c] for g, d in games.items()} for c in classes}
    preds = {}
    for c in classes:
        tag = c.lower().replace(" ", "_"); flat = []
        for g in games:
            p = run / "preds" / f"{g}_{tag}_{a.mode}.json"
            if not p.exists(): continue
            for e in json.load(open(p))["data"][0]["events"]:
                flat.append((g, int(round((utc_ms(e["timestamp_utc"]) - v0[g]) / 1000 * FPS)), float(e["confidence_score"])))
        flat.sort(key=lambda x: -x[2]); preds[c] = flat
    tols = [int(round(s * FPS)) for s in TOL_S]
    rows = []; per_tol = []
    for t in tols:
        aps = {c: compute_average_precision(preds[c], truth[c], tolerance=t) for c in classes}
        per_tol.append(aps)
    print(f"{run.name} mode={a.mode} games={len(games)} tolerances(frames)={tols}")
    print(f"{'Class':26s}" + "".join(f"{'AP@%ds' % s:>8s}" for s in TOL_S) + f"{'avg0-4':>8s}")
    for c in sorted(classes):
        v = [100 * per_tol[i][c] for i in range(len(tols))]
        print(f"{c:26s}" + "".join(f"{x:8.2f}" for x in v) + f"{np.mean(v):8.2f}")
    m = [100 * np.mean(list(per_tol[i].values())) for i in range(len(tols))]
    print(f"{'mAP':26s}" + "".join(f"{x:8.2f}" for x in m) + f"{np.mean(m):8.2f}")
    print(f"Avg mAP (across tolerances 0-4 s): {np.mean(m):.2f} | over 1-4 s: {np.mean(m[1:]):.2f}")

if __name__ == "__main__":
    main()
