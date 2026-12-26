"""Skeletal graphs of the K players nearest the ball, for attention-based selection.

extract_skeleton.py hard-selects the nearest player. This keeps the K nearest,
each as its own 30-node block (ball duplicated per block so the per-block
skeleton adjacency applies unchanged), ordered by proximity, so a model can
learn which candidate to attend to rather than always taking the first.

Writes <out>/<game>.npz with X float16 [T, K*30, 13]; the 13th feature is the
candidate's team (is_home), which the selector needs and the joints do not.
Block 0 equals extract_skeleton.py's output plus that column.
"""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features import HEAD_JOINTS, STRIDE, INVALID, to_ms, velocity          # noqa: E402
from extract_skeleton import JOINTS, J, FEATURES as F12, NUM_NODES                 # noqa: E402

FEATURES = F12 + ["is_home"]
F = len(FEATURES)


def extract(game_dir, out_dir, K=4):
    game_dir, out_dir = Path(game_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{game_dir.name}.npz"

    with h5py.File(game_dir / "live_ball.h5", "r") as b:
        bf = b["frame"][:]
        order = np.argsort(bf, kind="stable"); bf = bf[order]
        keep = (bf % STRIDE) == 0; order, bf = order[keep], bf[keep]
        bxyz = np.stack([b[c][:][order] for c in "xyz"], 1).astype(np.float32)
        half = b["half"][:][order].astype(np.int8)
        t_ms = to_ms(b["timestamp_utc"][:][order])
    bf, uniq = np.unique(bf, return_index=True)
    bxyz, half, t_ms = bxyz[uniq], half[uniq], t_ms[uniq]
    ball_valid = (bxyz != INVALID).all(1); bxyz[~ball_valid] = np.nan
    T = len(bf)
    bfill = bxyz.copy(); last = None
    for t in range(T):
        if ball_valid[t]: last = bfill[t]
        elif last is not None: bfill[t] = last

    with h5py.File(game_dir / "live_joints.h5", "r") as j:
        jf = j["frame"][:]; home = j["is_home"][:]
        rows = np.nonzero(((jf % STRIDE) == 0) & (home >= 0))[0]
        jf, home = jf[rows], home[rows]
        def col(name):
            a = j[name][:][rows].astype(np.float32); a[a == INVALID] = np.nan; return a
        joints = np.stack([np.stack([col(f"{n}_{c}") for c in "xyz"], 1) for n in JOINTS], 1)
        pid_raw = j["player_id"][:][rows]
    pid_raw = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in pid_raw])
    player_ids, pid = np.unique(pid_raw, return_inverse=True)

    fi = np.searchsorted(bf, jf)
    on_grid = (fi < T) & (bf[np.minimum(fi, T - 1)] == jf)
    sel = np.nonzero(on_grid)[0]
    fi, joints, pid, jf, home = fi[sel], joints[sel], pid[sel], jf[sel], home[sel]

    head = np.nanmean(joints[:, [J[n] - 1 for n in HEAD_JOINTS]], 1)
    dist = np.linalg.norm(head - bfill[fi], axis=1)
    dist = np.where(np.isfinite(dist), dist, 1e6)
    order = np.lexsort((dist, fi))
    fi_o = fi[order]
    starts = np.r_[0, np.nonzero(np.diff(fi_o))[0] + 1]
    rank = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    keep = rank < K
    rows_k, cand = order[keep], rank[keep]                 # row index, candidate slot 0..K-1
    vel = np.stack([velocity(pid, jf, joints[:, k]) for k in range(len(JOINTS))], 1)

    X = np.zeros((T, K * NUM_NODES, F), np.float32)
    PID = np.full((T, K), -1, np.int32)
    ball_block = np.zeros((T, F), np.float32)
    ball_block[:, 0:3] = np.nan_to_num(bxyz)
    ball_block[:, 3:6] = velocity(np.zeros(T, np.int64), bf, bxyz)
    ball_block[:, FEATURES.index("is_ball")] = 1
    ball_block[:, FEATURES.index("valid")] = ball_valid
    for k in range(K):
        X[:, k * NUM_NODES] = ball_block
    f_, k_ = fi[rows_k], cand
    jt = joints[rows_k]; rel = jt - bxyz[f_][:, None, :]; d = np.linalg.norm(rel, axis=2)
    base = k_ * NUM_NODES + 1                               # first joint node of each candidate block
    for jn in range(len(JOINTS)):
        n = base + jn
        X[f_, n, 0:3] = np.nan_to_num(jt[:, jn])
        X[f_, n, 3:6] = vel[rows_k, jn]
        X[f_, n, 6:9] = np.nan_to_num(rel[:, jn])
        X[f_, n, FEATURES.index("dist_ball")] = np.nan_to_num(d[:, jn], nan=50.0)
        X[f_, n, FEATURES.index("valid")] = np.isfinite(jt[:, jn]).all(1)
        X[f_, n, FEATURES.index("is_home")] = home[rows_k] == 1
    PID[f_, k_] = pid[rows_k]

    np.savez(out_path, X=X.astype(np.float16), pid=PID, frame=bf, t_ms=t_ms, half=half,
             features=np.array(FEATURES), player_ids=player_ids, joints=np.array(JOINTS), K=K)
    print(f"{game_dir.name}: {T} frames, K={K}, candidates/frame {(PID >= 0).sum(1).mean():.2f} "
          f"-> {out_path} ({out_path.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("game_dir"); p.add_argument("out_dir"); p.add_argument("--k", type=int, default=4)
    a = p.parse_args(); extract(a.game_dir, a.out_dir, a.k); sys.exit(0)
