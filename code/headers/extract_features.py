"""Reduce one game's skeletal tracking to a compact per-frame node tensor.

Reads live_ball.h5 and live_joints.h5 and writes <out>/<game>.npz holding

    X      float16 [T, 23, F]   node 0 is the ball, nodes 1-22 the players,
                                sorted by head-to-ball distance each frame
    frame  int64   [T]          tracking frame number (50 Hz clock)
    t_ms   int64   [T]          UTC time, ms since epoch
    half   int8    [T]          period tag from the ball track (0 = out of play)
    pid    int32   [T, 23]      index into player_ids of the player in each slot,
                                -1 if empty; lets a clip hold a player in one slot
    player_ids, jersey          per-player lookup tables

sampled at 25 fps (every other 50 Hz frame). Node features are listed in
FEATURES; coordinates are metres, velocities metres per second.

    python extract_features.py /path/to/game_dir /path/to/features
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

HEAD_JOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear"]
NUM_PLAYERS = 22
STRIDE = 2              # 50 Hz -> 25 fps
FPS = 25.0
INVALID = -1.0

FEATURES = [
    "x", "y", "z",                  # head centre for players, ball position for ball
    "vx", "vy", "vz",               # velocity of the same point
    "hip_x", "hip_y",               # players only
    "l_wrist_z", "r_wrist_z", "l_ankle_z", "r_ankle_z",
    "rel_x", "rel_y", "rel_z",      # head minus ball
    "dist_head_ball", "dist_wrist_ball",
    "is_ball", "is_home", "is_away", "valid",
]
F = len(FEATURES)
IDX = {name: i for i, name in enumerate(FEATURES)}


def to_ms(values):
    """Convert UTC strings to integer ms since epoch."""
    out = np.empty(len(values), dtype=np.int64)
    for i, v in enumerate(values):
        s = v.decode() if isinstance(v, bytes) else str(v)
        dt = datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
        out[i] = int(round(dt.timestamp() * 1000))
    return out


def velocity(keys, frames, pos):
    """Finite-difference velocity along each key's track, 0 where not contiguous."""
    order = np.lexsort((frames, keys))
    k, f, p = keys[order], frames[order], pos[order]
    v = np.zeros_like(p)
    same = (k[1:] == k[:-1]) & (f[1:] - f[:-1] == STRIDE)
    ok = same & np.isfinite(p[1:]).all(1) & np.isfinite(p[:-1]).all(1)
    v[1:][ok] = (p[1:][ok] - p[:-1][ok]) * FPS
    out = np.zeros_like(v)
    out[order] = v
    return out


def extract(game_dir, out_dir):
    game_dir, out_dir = Path(game_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{game_dir.name}.npz"

    # ---- ball: defines the frame grid ------------------------------------
    with h5py.File(game_dir / "live_ball.h5", "r") as b:
        bf = b["frame"][:]
        order = np.argsort(bf, kind="stable")
        bf = bf[order]
        keep = (bf % STRIDE) == 0
        order, bf = order[keep], bf[keep]
        bxyz = np.stack([b[c][:][order] for c in "xyz"], 1).astype(np.float32)
        half = b["half"][:][order].astype(np.int8)
        t_ms = to_ms(b["timestamp_utc"][:][order])
    bf, uniq = np.unique(bf, return_index=True)
    bxyz, half, t_ms = bxyz[uniq], half[uniq], t_ms[uniq]
    ball_valid = (bxyz != INVALID).all(1)
    bxyz[~ball_valid] = np.nan
    T = len(bf)

    # ---- joints ----------------------------------------------------------
    with h5py.File(game_dir / "live_joints.h5", "r") as j:
        jf = j["frame"][:]
        home = j["is_home"][:]
        rows = np.nonzero(((jf % STRIDE) == 0) & (home >= 0))[0]
        jf, home = jf[rows], home[rows]

        def col(name):
            a = j[name][:][rows].astype(np.float32)
            a[a == INVALID] = np.nan
            return a

        head = np.stack([np.nanmean(np.stack([col(f"{jn}_{c}") for jn in HEAD_JOINTS], 1), 1)
                         for c in "xyz"], 1)
        hip = np.stack([col("mid_hip_x"), col("mid_hip_y")], 1)
        lw = np.stack([col(f"l_wrist_{c}") for c in "xyz"], 1)
        rw = np.stack([col(f"r_wrist_{c}") for c in "xyz"], 1)
        la, ra = col("l_ankle_z"), col("r_ankle_z")
        pid_raw = j["player_id"][:][rows]
        jersey_raw = j["jersey_number"][:][rows]
    # ids arrive as bytes; store as fixed-width unicode so np.load needs no pickle
    pid_raw = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in pid_raw])
    player_ids, pid = np.unique(pid_raw, return_inverse=True)
    # jersey per player (first occurrence); -1 where unknown
    jersey_of = np.full(len(player_ids), -1, np.int32)
    first = np.unique(pid, return_index=True)[1]
    jersey_of[pid[first]] = jersey_raw[first]

    fi = np.searchsorted(bf, jf)
    on_grid = (fi < T) & (bf[np.minimum(fi, T - 1)] == jf)
    sel = np.nonzero(on_grid)[0]
    fi = fi[sel]
    head, hip, lw, rw, la, ra, home, pid, jf = (a[sel] for a in (head, hip, lw, rw, la, ra, home, pid, jf))

    hv = velocity(pid, jf, head)
    bv = velocity(np.zeros(T, dtype=np.int64), bf, bxyz)

    ball_at = bxyz[fi]
    rel = head - ball_at
    dist = np.linalg.norm(rel, axis=1)
    dwrist = np.fmin(np.linalg.norm(lw - ball_at, axis=1), np.linalg.norm(rw - ball_at, axis=1))

    # ---- slot players by head-to-ball distance -----------------------------
    sort_key = np.where(np.isfinite(dist), dist, 1e6)
    order = np.lexsort((sort_key, fi))
    fi_o = fi[order]
    starts = np.r_[0, np.nonzero(np.diff(fi_o))[0] + 1]
    rank = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    keep = rank < NUM_PLAYERS
    order, slot = order[keep], rank[keep] + 1

    X = np.zeros((T, 1 + NUM_PLAYERS, F), dtype=np.float32)
    # ball node
    X[:, 0, 0:3] = np.nan_to_num(bxyz)
    X[:, 0, 3:6] = bv
    X[:, 0, IDX["is_ball"]] = 1
    X[:, 0, IDX["valid"]] = ball_valid
    # player nodes
    f_, s_ = fi[order], slot
    X[f_, s_, 0:3] = np.nan_to_num(head[order])
    X[f_, s_, 3:6] = hv[order]
    X[f_, s_, 6:8] = np.nan_to_num(hip[order])
    X[f_, s_, IDX["l_wrist_z"]] = np.nan_to_num(lw[order, 2])
    X[f_, s_, IDX["r_wrist_z"]] = np.nan_to_num(rw[order, 2])
    X[f_, s_, IDX["l_ankle_z"]] = np.nan_to_num(la[order])
    X[f_, s_, IDX["r_ankle_z"]] = np.nan_to_num(ra[order])
    X[f_, s_, 12:15] = np.nan_to_num(rel[order])
    X[f_, s_, IDX["dist_head_ball"]] = np.nan_to_num(dist[order], nan=50.0)
    X[f_, s_, IDX["dist_wrist_ball"]] = np.nan_to_num(dwrist[order], nan=50.0)
    X[f_, s_, IDX["is_home"]] = home[order] == 1
    X[f_, s_, IDX["is_away"]] = home[order] == 0
    X[f_, s_, IDX["valid"]] = 1
    # which player sits in each slot at each frame; -1 for an empty slot.
    # Values index player_ids, so identity survives the per-frame re-sorting.
    PID = np.full((T, 1 + NUM_PLAYERS), -1, np.int32)
    PID[f_, s_] = pid[order]

    np.savez(out_path, X=X.astype(np.float16), frame=bf, t_ms=t_ms, half=half,
             features=np.array(FEATURES), pid=PID, player_ids=player_ids,
             jersey=jersey_of)
    print(f"{game_dir.name}: {T} frames, {len(order)} player rows -> {out_path} "
          f"({out_path.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("game_dir")
    p.add_argument("out_dir")
    a = p.parse_args()
    extract(a.game_dir, a.out_dir)
    sys.exit(0)
