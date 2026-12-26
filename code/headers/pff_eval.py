"""Score predictions against PFF labels over a multi-game split.

The baseline evaluator in run_h5_header_rule_inference.py scores one game, so a
10-game test split needs aggregation on top of it. We call it per game and
report both the mean of the per-game tight-average mAPs and a pooled figure
computed from every game's detections at once, because the two answer different
questions: the mean weights games equally, the pooled weights headers equally.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path("/ibex/user/alkhudmk/fwc2022")
ANNOT_DIR = ROOT / "pff_annotations"
OSL_SCRIPT = Path("/home/alkhudmk/ai4sports_semester2/opensportslib/scripts/run_h5_header_rule_inference.py")
TOL_FPS = 25


def _osl():
    spec = importlib.util.spec_from_file_location("osl_rule", OSL_SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def score_games(pred_paths, work_dir, name="pred", label="HEADER", annot_dir=None):
    """pred_paths: {game_id: Path to an OSL v2 prediction file for that game}.

    annot_dir: directory of per-game annotation files; default the PFF one for `label`.
    """
    osl = _osl()
    work_dir = Path(work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    per_game, pooled = {}, []
    for gid, path in sorted(pred_paths.items()):
        adir = Path(annot_dir) if annot_dir else (ANNOT_DIR if label == "HEADER" else ROOT / f"pff_annotations_{label.lower().replace(' ', '_')}")
        gt = osl.GroundTruth(str(adir / f"{gid}.json"), ROOT, [ROOT / gid])
        (work_dir / gid).mkdir(parents=True, exist_ok=True)
        r = osl.evaluate(gt, [name], work_dir / gid,
                         predictions_paths={name: Path(path)}, game_ids=[gid])
        if name not in r:
            continue
        per_game[gid] = r[name]
        # pooled: collect (confidence, matched) using the same 1 s tolerance
        gt_ms = np.array([ms for ms in gt.header_ms if gt.in_play_ms(ms)], float)
        ev = json.loads(Path(path).read_text())["data"][0]["events"]
        pos, conf = [], []
        for e in ev:
            p = gt.to_position_ms(osl.parse_utc_string(e["timestamp_utc"]))
            if p is not None and gt.in_play_ms(p):
                pos.append(p); conf.append(e["confidence_score"])
        pooled.append((np.array(pos, float), np.array(conf, float), gt_ms))
    tight = [v["tight_avg_mAP"] for v in per_game.values()]
    out = {"per_game": per_game,
           "n_games": len(per_game),
           "mean_tight_avg_mAP": float(np.mean(tight)) if tight else float("nan"),
           "sd_tight_avg_mAP": float(np.std(tight)) if tight else float("nan"),
           "pooled": pooled_ap(pooled)}
    return out


def pooled_ap(pooled, tol_ms=1000):
    """One PR curve over every game's detections, headers weighted equally."""
    rows, n_gt = [], 0
    for pos, conf, gt_ms in pooled:
        n_gt += len(gt_ms)
        used = np.zeros(len(gt_ms), bool)
        for i in np.argsort(-conf):
            d = np.abs(gt_ms - pos[i]) if len(gt_ms) else np.array([])
            if len(d):
                d = d.copy(); d[used] = np.inf
                j = int(np.argmin(d))
                if d[j] <= tol_ms:
                    used[j] = True
                    rows.append((conf[i], 1)); continue
            rows.append((conf[i], 0))
    if not rows or n_gt == 0:
        return {"AP": float("nan"), "recall": float("nan"), "precision": float("nan"), "n_gt": n_gt}
    rows.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in rows])
    prec = tp / np.arange(1, len(tp) + 1)
    rec = tp / n_gt
    ap, prev = 0.0, 0.0
    for k in range(len(tp)):
        if rows[k][1]:
            ap += prec[k:].max() * (rec[k] - prev); prev = rec[k]
    return {"AP": float(ap), "recall": float(rec[-1]), "precision": float(prec[-1]),
            "n_gt": int(n_gt), "n_pred": len(rows)}


# ----------------------------------------------------------------- B0 on PFF
def rule_predictions(out_dir, games):
    """Write the shipped skeleton_recall detections as per-game prediction files.

    Only skeleton_recall is available for all 64 games: it is what
    headers_annotations.json holds. The other six variants would need
    live_joints.h5, which the extraction job deletes.
    """
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    src = json.loads((ROOT / "headers_annotations.json").read_text())
    by_game = {g["id"]: g["events"] for g in src["data"]}
    paths = {}
    for gid in games:
        ev = [{"head": "Actions", "label": "Header",
               "confidence_score": float(e.get("confidence_score", 0.5)),
               "timestamp_utc": e["timestamp_utc"]}
              for e in by_game[gid] if e["label"] == "header"]
        p = out_dir / f"{gid}.json"
        p.write_text(json.dumps({"version": "2.0", "task": "action_spotting",
                                 "dataset_name": "B0_skeleton_recall",
                                 "data": [{"id": gid, "events": ev}]}))
        paths[gid] = p
    return paths


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("pl", Path(__file__).parent / "pff_labels.py")
    pl = importlib.util.module_from_spec(spec); spec.loader.exec_module(pl)
    _, splits = pl.labels()
    test = sorted(g for g, s in splits.items() if s == "test")
    print(f"test games: {len(test)} -> {test}")
    paths = rule_predictions(ROOT / "pff_b0" / "preds", test)
    res = score_games(paths, ROOT / "pff_b0" / "work", name="pred")
    print()
    print(f"{'game':>8} {'nPred':>6} {'tight':>7} {'R@1s':>7} {'P@1s':>7}")
    for g, v in sorted(res["per_game"].items()):
        print(f"{g:>8} {v['num_predictions']:>6} {100*v['tight_avg_mAP']:7.1f} "
              f"{100*v['recall_at_1s']:7.1f} {100*v['precision_at_1s']:7.1f}")
    print()
    print(f"mean tight-avg mAP over {res['n_games']} games: "
          f"{100*res['mean_tight_avg_mAP']:.1f} +- {100*res['sd_tight_avg_mAP']:.1f}")
    p = res["pooled"]
    print(f"pooled: AP {100*p['AP']:.1f}  recall {100*p['recall']:.1f}  "
          f"precision {100*p['precision']:.1f}  ({p['n_gt']} headers, {p['n_pred']} detections)")
    (ROOT / "pff_b0" / "results.json").write_text(json.dumps(
        {k: v for k, v in res.items() if k != "pooled"} | {"pooled": p}, indent=1))
