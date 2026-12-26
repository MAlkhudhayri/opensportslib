"""Two-stage header spotting: a high-recall proposer, then a candidate classifier.

Stage 1 proposes candidate moments (a trained model's probability peaks, or a
rule's detections). Stage 2 scores each candidate with a gradient-boosted
classifier over features describing that moment, and that score replaces the
candidate's confidence.

    python stage2.py probs    --ckpt runs/b4_pseudo_s0/best.pt   # 1. cache stage-1 probabilities
    python stage2.py features                                    # 2. candidates + features
    python stage2.py train                                       # 3. classifier, scored on the final

Stage-2 labels come from whatever labels the split has: the rule's pseudo-labels
on the 56 training games, the human labels on the test game. `train --protocol
human` instead trains on the final's period 1 and tests on period 2, so no
rule-derived label is involved anywhere.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import train as T

PROB_DIR = T.ROOT / "probs_stage1"
CAND_DIR = T.ROOT / "candidates"
OUT = Path("/home/alkhudmk/ai4sports_semester2/outputs/stage2")
PEAK_THRESH = 0.02          # stage-1 recall ceiling; low on purpose
FEATURES = [
    "prob", "prob_max_200ms", "prob_mean_200ms", "prob_mean_500ms", "prob_mean_1s", "peak_width",
    "dist_head_ball", "dist_wrist_ball", "second_dist", "n_within_2m",
    "ball_z", "ball_z_min_400ms", "rel_z", "head_z", "head_z_rel", "ankle_z_min",
    "ball_speed_pre", "ball_speed_post", "speed_ratio", "angle_change_deg", "accel_z",
    "dwell_frames", "head_speed", "is_home",
]


# --------------------------------------------------------------------------- stage 1
class SavedNorm:
    """Normalizer restored from a checkpoint."""

    def __init__(self, state, features):
        self.mean = np.array(state["mean"], np.float32)
        self.std = np.array(state["std"], np.float32)
        self.valid_i = features.index("valid")

    def __call__(self, x):
        import torch
        valid = x[..., self.valid_i] > 0
        mean = torch.as_tensor(self.mean, device=x.device)
        std = torch.as_tensor(self.std, device=x.device)
        return ((x - mean) / std) * valid[..., None], valid


def cache_probs(ckpt_path):
    """Run a trained model over every game and save its per-frame probabilities."""
    import torch
    from models import MODELS
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    PROB_DIR.mkdir(parents=True, exist_ok=True)

    games = sorted(p.stem for p in T.FEAT_DIR.glob("*.npz"))
    first = np.load(T.FEAT_DIR / f"{games[0]}.npz")
    feats = list(first["features"])
    kw = {}
    if args["model"] in ("b3", "b4"):
        kw = dict(edge_type=args.get("edge_type", "full"), k=args.get("k", 8), radius=args.get("radius"))
    if args["model"] == "b3":
        kw["conv"] = args.get("conv", "graphconv")
    model = MODELS[args["model"]](first["X"].shape[1], len(feats), **kw).to(device)
    model.load_state_dict(ckpt["model"])
    norm = SavedNorm(ckpt["norm"], feats)

    for gid in games:
        out = PROB_DIR / f"{gid}.npy"
        if out.exists():
            continue
        g = T.Game(gid, np.array([], dtype=np.int64))
        np.save(out, T.predict_game(model, norm, g, device).astype(np.float16))
        print(f"{gid} done", flush=True)


# --------------------------------------------------------------------------- stage 2 features
def candidate_features(gid):
    """Candidates from the cached probabilities, with one feature row each."""
    d = np.load(T.FEAT_DIR / f"{gid}.npz")
    X = d["X"].astype(np.float32)
    f = list(d["features"])
    prob = np.load(PROB_DIR / f"{gid}.npy").astype(np.float32)
    half = d["half"]
    inplay = half > 0
    pk = T.peaks(prob, inplay, thresh=PEAK_THRESH)
    if not len(pk):
        return None

    i = lambda name: f.index(name)
    T_ = len(prob)
    clip = lambda a: np.clip(a, 0, T_ - 1)

    def win(arr, lo, hi, fn):
        """fn over arr[p+lo : p+hi] for every candidate p."""
        idx = clip(pk[:, None] + np.arange(lo, hi + 1)[None, :])
        return fn(arr[idx], axis=1)

    ball = X[:, 0, :]
    near = X[:, 1, :]           # player whose head is closest to the ball
    second = X[:, 2, i("dist_head_ball")]
    ball_v = X[:, 0, 3:6]
    pre = clip(pk - 5)
    post = clip(pk + 5)
    v_pre, v_post = ball_v[pre], ball_v[post]
    n_pre = np.linalg.norm(v_pre, axis=1) + 1e-6
    n_post = np.linalg.norm(v_post, axis=1) + 1e-6
    cos = np.clip((v_pre * v_post).sum(1) / (n_pre * n_post), -1, 1)
    dists = X[:, 1:, i("dist_head_ball")]
    head_z_all = X[:, 1:, 2]
    median_head_z = np.median(head_z_all[head_z_all > 0.5]) if (head_z_all > 0.5).any() else 1.7

    rows = {
        "prob": prob[pk],
        "prob_max_200ms": win(prob, -5, 5, np.max),
        "prob_mean_200ms": win(prob, -5, 5, np.mean),
        "prob_mean_500ms": win(prob, -12, 12, np.mean),
        "prob_mean_1s": win(prob, -25, 25, np.mean),
        "peak_width": (win(prob, -12, 12, lambda a, axis: (a > 0.5 * prob[pk][:, None]).sum(axis))),
        "dist_head_ball": near[pk, i("dist_head_ball")],
        "dist_wrist_ball": near[pk, i("dist_wrist_ball")],
        "second_dist": second[pk],
        "n_within_2m": (dists[pk] < 2.0).sum(1),
        "ball_z": ball[pk, 2],
        "ball_z_min_400ms": win(ball[:, 2], -10, 10, np.min),
        "rel_z": near[pk, i("rel_z")],
        "head_z": near[pk, 2],
        "head_z_rel": near[pk, 2] - median_head_z,
        "ankle_z_min": np.minimum(near[pk, i("l_ankle_z")], near[pk, i("r_ankle_z")]),
        "ball_speed_pre": n_pre,
        "ball_speed_post": n_post,
        "speed_ratio": n_post / n_pre,
        "angle_change_deg": np.degrees(np.arccos(cos)),
        "accel_z": ball_v[post, 2] - ball_v[pre, 2],
        "dwell_frames": win(dists.min(1), -6, 6, lambda a, axis: (a < 0.5).sum(axis)),
        "head_speed": np.linalg.norm(near[pk, 3:6], axis=1),
        "is_home": near[pk, i("is_home")],
    }
    return dict(game=gid, frame=pk, t_ms=d["t_ms"][pk], half=half[pk],
                X=np.stack([np.nan_to_num(rows[k].astype(np.float32)) for k in FEATURES], 1))


def build_features():
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    for p in sorted(PROB_DIR.glob("*.npy")):
        gid = p.stem
        out = CAND_DIR / f"{gid}.npz"
        if out.exists():
            continue
        c = candidate_features(gid)
        if c is None:
            continue
        np.savez(out, **{k: v for k, v in c.items() if k != "game"}, features=np.array(FEATURES))
        print(f"{gid}: {len(c['frame'])} candidates", flush=True)


# --------------------------------------------------------------------------- stage 2 model
def label_candidates(t_ms, events_ms, tol_ms=1000):
    """1 when a candidate is within tol of an annotated header."""
    if not len(events_ms):
        return np.zeros(len(t_ms), np.int8)
    idx = np.clip(np.searchsorted(events_ms, t_ms), 1, len(events_ms) - 1)
    best = np.minimum(np.abs(events_ms[idx] - t_ms), np.abs(events_ms[idx - 1] - t_ms))
    return (best <= tol_ms).astype(np.int8)


def load_split(gids, labels_by_game, frame_range=None):
    Xs, ys, meta = [], [], []
    for gid in gids:
        d = np.load(CAND_DIR / f"{gid}.npz")
        keep = d["half"] > 0
        if frame_range is not None:
            keep &= (d["frame"] >= frame_range[0]) & (d["frame"] < frame_range[1])
        Xs.append(d["X"][keep])
        ys.append(label_candidates(d["t_ms"][keep], labels_by_game[gid]))
        meta.append((gid, d["frame"][keep], d["t_ms"][keep]))
    return np.concatenate(Xs), np.concatenate(ys), meta


def write_events(path, t_ms, scores, name):
    from datetime import datetime, timezone
    events = [{"head": "Actions", "label": "Header", "confidence_score": float(s),
               "timestamp_utc": datetime.fromtimestamp(t / 1000, tz=timezone.utc)
               .replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S.%f")}
              for t, s in zip(t_ms, scores)]
    Path(path).write_text(json.dumps({"version": "2.0", "task": "action_spotting",
                                      "dataset_name": name, "data": [{"id": T.TEST_GAME, "events": events}]}))


def rule_candidate_features(variant):
    """Features for a rule's detections on the test game, from the same cache."""
    c = candidate_features(T.TEST_GAME)
    ev = json.loads(Path(f"/home/alkhudmk/ai4sports_semester2/outputs/b0_final/raw/{variant}/{T.TEST_GAME}.json").read_text())["events"]
    rule_ms = np.array(sorted(T.utc_ms(e["timestamp_utc"]) for e in ev))
    # nearest cached candidate row for each rule detection (candidates are dense at low threshold)
    idx = np.clip(np.searchsorted(c["t_ms"], rule_ms), 1, len(c["t_ms"]) - 1)
    left = np.abs(c["t_ms"][idx - 1] - rule_ms) < np.abs(c["t_ms"][idx] - rule_ms)
    idx = np.where(left, idx - 1, idx)
    ok = np.abs(c["t_ms"][idx] - rule_ms) <= 500
    return c["X"][idx[ok]], rule_ms[ok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["probs", "features", "train"])
    ap.add_argument("--ckpt", default="runs/b4_pseudo_s0/best.pt")
    ap.add_argument("--protocol", default="pseudo", choices=["pseudo", "human"])
    ap.add_argument("--rule-candidates", default="skeleton_max_recall")
    a = ap.parse_args()

    if a.step == "probs":
        return cache_probs(a.ckpt)
    if a.step == "features":
        return build_features()

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    OUT.mkdir(parents=True, exist_ok=True)
    human = T.human_labels()

    if a.protocol == "pseudo":
        plab = T.pseudo_labels()
        ids = sorted(p.stem for p in CAND_DIR.glob("*.npz") if p.stem != T.TEST_GAME)
        val_ids, train_ids = ids[::10], [i for i in ids if i not in ids[::10]]
        Xtr, ytr, _ = load_split(train_ids, plab)
        Xva, yva, _ = load_split(val_ids, plab)
        Xte, yte, meta = load_split([T.TEST_GAME], {T.TEST_GAME: human})
        periods = None
    else:
        d = np.load(T.FEAT_DIR / f"{T.TEST_GAME}.npz")
        p1 = np.nonzero(d["half"] == 1)[0]
        p2 = np.nonzero(d["half"] == 2)[0]
        Xtr, ytr, _ = load_split([T.TEST_GAME], {T.TEST_GAME: human}, (p1.min(), p1.max() + 1))
        Xva, yva = Xtr, ytr
        Xte, yte, meta = load_split([T.TEST_GAME], {T.TEST_GAME: human}, (p2.min(), p2.max() + 1))
        periods = [2]

    print(f"[stage2] train {Xtr.shape} pos {ytr.sum()} | val {Xva.shape} pos {yva.sum()} | "
          f"test {Xte.shape} pos {yte.sum()}", flush=True)

    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                         l2_regularization=1.0, early_stopping=True,
                                         validation_fraction=0.15, random_state=0)
    clf.fit(Xtr, ytr)
    for name, (X, y) in [("train", (Xtr, ytr)), ("val", (Xva, yva)), ("test", (Xte, yte))]:
        print(f"[stage2] {name} candidate AP {average_precision_score(y, clf.predict_proba(X)[:, 1]):.3f}", flush=True)

    gid, frames, t_ms = meta[0]
    score = clf.predict_proba(Xte)[:, 1]
    paths = {}
    tag = f"stage2_{a.protocol}"
    paths[f"{tag}_modelcand"] = OUT / f"{tag}_modelcand.json"
    write_events(paths[f"{tag}_modelcand"], t_ms, score, tag)
    # stage-1 score alone, over the same candidates, for a like-for-like comparison
    paths[f"stage1_only_{a.protocol}"] = OUT / f"stage1_only_{a.protocol}.json"
    write_events(paths[f"stage1_only_{a.protocol}"], t_ms, Xte[:, FEATURES.index("prob")], "stage1")
    if a.protocol == "pseudo":
        Xr, rule_ms = rule_candidate_features(a.rule_candidates)
        paths[f"stage2_on_{a.rule_candidates}"] = OUT / f"stage2_on_{a.rule_candidates}.json"
        write_events(paths[f"stage2_on_{a.rule_candidates}"], rule_ms, clf.predict_proba(Xr)[:, 1], "stage2_rule")

    scores = T.official_eval(paths, OUT / f"eval_{a.protocol}", periods)
    imp = sorted(zip(FEATURES, clf.feature_importances_ if hasattr(clf, "feature_importances_") else [0] * len(FEATURES)),
                 key=lambda kv: -kv[1])[:8] if hasattr(clf, "feature_importances_") else []
    (OUT / f"summary_{a.protocol}.json").write_text(json.dumps(
        {"protocol": a.protocol, "n_train": int(len(ytr)), "n_train_pos": int(ytr.sum()),
         "n_test": int(len(yte)), "test": scores, "top_features": imp}, indent=2))


if __name__ == "__main__":
    main()
