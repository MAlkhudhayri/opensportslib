"""Reduce one game to the skeletal graph of the player nearest the ball.

Where extract_features.py keeps one node per player with the skeleton collapsed
to a few summary numbers, this keeps the full 29-joint skeleton of a single
player, the one nearest the ball, and discards everyone else. The nearest-player
ablation showed the other 21 players are noise for contact events, and the
skeleton is the one thing no model in the ladder has yet seen.

Writes <out>/<game>.npz with

    X      float16 [T, 30, F]   node 0 the ball, nodes 1-29 the joints in JOINTS order
    pid    int32   [T]          index into player_ids of the chosen player, -1 if none
    frame, t_ms, half, features, player_ids   as in extract_features.py

Nearest is by head-to-ball distance on the last valid ball position, so a player
stays selected through short ball dropouts. Velocities are differenced within
each player's own track before selection, as before.
"""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features import HEAD_JOINTS, STRIDE, INVALID, to_ms, velocity   # noqa: E402

JOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "neck",
          "l_shoulder", "l_elbow", "l_wrist", "l_thumb", "l_pinky",
          "r_shoulder", "r_elbow", "r_wrist", "r_thumb", "r_pinky",
          "mid_hip", "l_hip", "l_knee", "l_ankle", "l_heel", "l_big_toe", "l_small_toe",
          "r_hip", "r_knee", "r_ankle", "r_heel", "r_big_toe", "r_small_toe"]
assert len(JOINTS) == 29
J = {n: i + 1 for i, n in enumerate(JOINTS)}          # node index; 0 is the ball

# kinematic tree, 28 bones; plus the ball to the five contact candidates
BONES = [("nose", "l_eye"), ("nose", "r_eye"), ("l_eye", "l_ear"), ("r_eye", "r_ear"), ("nose", "neck"),
         ("neck", "l_shoulder"), ("neck", "r_shoulder"),
         ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("l_wrist", "l_thumb"), ("l_wrist", "l_pinky"),
         ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"), ("r_wrist", "r_thumb"), ("r_wrist", "r_pinky"),
         ("neck", "mid_hip"), ("mid_hip", "l_hip"), ("mid_hip", "r_hip"),
         ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("l_ankle", "l_heel"), ("l_ankle", "l_big_toe"), ("l_ankle", "l_small_toe"),
         ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("r_ankle", "r_heel"), ("r_ankle", "r_big_toe"), ("r_ankle", "r_small_toe")]
BALL_LINKS = ["nose", "l_wrist", "r_wrist", "l_ankle", "r_ankle"]
NUM_NODES = 1 + len(JOINTS)

FEATURES = ["x", "y", "z", "vx", "vy", "vz", "rel_x", "rel_y", "rel_z", "dist_ball", "is_ball", "valid"]
F = len(FEATURES)


def skeleton_adjacency():
    """Symmetric bool [30, 30], no self loops."""
    A = np.zeros((NUM_NODES, NUM_NODES), bool)
    for a, b in BONES:
        A[J[a], J[b]] = A[J[b], J[a]] = True
    for n in BALL_LINKS:
        A[0, J[n]] = A[J[n], 0] = True
    return A


def extract(game_dir, out_dir):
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
    ball_valid = (bxyz != INVALID).all(1)
    bxyz[~ball_valid] = np.nan
    T = len(bf)
    # last valid ball position, for choosing the player only
    bfill = bxyz.copy()
    last = None
    for t in range(T):
        if ball_valid[t]: last = bfill[t]
        elif last is not None: bfill[t] = last

    with h5py.File(game_dir / "live_joints.h5", "r") as j:
        jf = j["frame"][:]
        home = j["is_home"][:]
        rows = np.nonzero(((jf % STRIDE) == 0) & (home >= 0))[0]
        jf = jf[rows]
        def col(name):
            a = j[name][:][rows].astype(np.float32); a[a == INVALID] = np.nan; return a
        joints = np.stack([np.stack([col(f"{n}_{c}") for c in "xyz"], 1) for n in JOINTS], 1)  # [R, 29, 3]
        pid_raw = j["player_id"][:][rows]
    pid_raw = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in pid_raw])
    player_ids, pid = np.unique(pid_raw, return_inverse=True)

    fi = np.searchsorted(bf, jf)
    on_grid = (fi < T) & (bf[np.minimum(fi, T - 1)] == jf)
    sel = np.nonzero(on_grid)[0]
    fi, joints, pid, jf = fi[sel], joints[sel], pid[sel], jf[sel]

    head = np.nanmean(joints[:, [J[n] - 1 for n in HEAD_JOINTS]], 1)      # [R, 3]
    dist = np.linalg.norm(head - bfill[fi], axis=1)
    dist = np.where(np.isfinite(dist), dist, 1e6)
    # nearest player per frame
    order = np.lexsort((dist, fi))
    fi_o = order[np.r_[True, np.diff(fi[order]) > 0]]        # first (nearest) row per frame
    chosen = np.full(T, -1, np.int64); chosen[fi[fi_o]] = fi_o

    # velocities of every joint along each player's own track, then pick
    vel = np.stack([velocity(pid, jf, joints[:, k]) for k in range(len(JOINTS))], 1)   # [R, 29, 3]

    X = np.zeros((T, NUM_NODES, F), np.float32)
    X[:, 0, 0:3] = np.nan_to_num(bxyz)
    X[:, 0, 3:6] = velocity(np.zeros(T, np.int64), bf, bxyz)
    X[:, 0, FEATURES.index("is_ball")] = 1
    X[:, 0, FEATURES.index("valid")] = ball_valid
    PID = np.full(T, -1, np.int32)
    ok = chosen >= 0
    r = chosen[ok]
    jt = joints[r]                                            # [Tok, 29, 3]
    rel = jt - bxyz[ok][:, None, :]
    d = np.linalg.norm(rel, axis=2)
    X[ok, 1:, 0:3] = np.nan_to_num(jt)
    X[ok, 1:, 3:6] = vel[r]
    X[ok, 1:, 6:9] = np.nan_to_num(rel)
    X[ok, 1:, FEATURES.index("dist_ball")] = np.nan_to_num(d, nan=50.0)
    X[ok, 1:, FEATURES.index("valid")] = np.isfinite(jt).all(2)
    PID[ok] = pid[r]

    np.savez(out_path, X=X.astype(np.float16), pid=PID, frame=bf, t_ms=t_ms, half=half,
             features=np.array(FEATURES), player_ids=player_ids, joints=np.array(JOINTS))
    print(f"{game_dir.name}: {T} frames, player chosen on {ok.mean():.1%} -> {out_path} "
          f"({out_path.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("game_dir"); p.add_argument("out_dir")
    a = p.parse_args(); extract(a.game_dir, a.out_dir); sys.exit(0)
