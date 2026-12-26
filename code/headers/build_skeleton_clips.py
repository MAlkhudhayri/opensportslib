"""Materialise the labelled skeleton dataset: one skeleton clip per event.

For every row of FWC2022-skeleton-headers-x-FDP.h5 whose actor is tracked, cut
the actor's 29-joint skeleton and the ball over a window of +-HALF frames at
25 fps from skel_k4 (the four players nearest the ball per frame, with player
ids), following the actor by id frame to frame. Writes one HDF5 per game:

  xyz       [N, 2*HALF+1, 30, 3] float16   node 0 ball, 1..29 joints (extract_skeleton.JOINTS order), metres
  valid     [N, 2*HALF+1, 30]    bool      node present in that frame
  label, class, source, event, player_id, team, body_type, outcome   [N] str
  frame, position_ms, row                  [N] int64   row = index in the merged file's event list
  timestamp_utc                            [N] str
  attrs: fps, half_window, joints, split
"""

import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path("/ibex/user/alkhudmk/fwc2022")
MERGED = ROOT / "release" / "FWC2022-skeleton-headers-x-FDP.h5"
SKELK = ROOT / "skel_k4"
OUT = ROOT / "release" / "clips"
HALF = 50                     # +-2 s at 25 fps
NB = 30


def build(gid):
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(SKELK / f"{gid}.npz")
    X, pid, pids, bf, t_ms = d["X"], d["pid"], d["player_ids"], d["frame"], d["t_ms"]
    feats = list(d["features"]); joints = list(d["joints"])
    T, K = pid.shape
    xyz_all = X[:, :, 0:3]                                  # [T, K*30, 3] float16
    val_all = X[:, :, feats.index("valid")] > 0             # [T, K*30]
    with h5py.File(MERGED, "r") as h:
        g = h[gid]; split = g.attrs["split"]
        cols = {c: g[c][:] for c in ("source", "label", "class", "event", "player_id", "team", "body_type", "outcome", "timestamp_utc")}
        fr, pos = g["frame"][:], g["position_ms"][:]
    pl = cols["player_id"].astype(str)
    n = len(fr)
    t0 = np.clip(np.searchsorted(bf, fr), 0, T - 1)         # 25 fps sample of each event
    name_at = lambda t: np.where(pid[t] >= 0, pids[np.maximum(pid[t], 0)], "")   # [.., K]
    keep, xyz, valid = [], [], []
    W = 2 * HALF + 1
    for i in range(n):
        if pl[i] in ("", "0"):
            continue
        blk0 = np.nonzero(name_at(t0[i]) == pl[i])[0]
        if len(blk0) == 0:
            continue                                        # actor not among the tracked four at the event frame
        ts = np.arange(t0[i] - HALF, t0[i] + HALF + 1)
        inside = (ts >= 0) & (ts < T)
        clip = np.zeros((W, NB, 3), np.float16); vm = np.zeros((W, NB), bool)
        tt = ts[inside]
        names = name_at(tt)                                 # [w, K]
        hit = names == pl[i]
        blk = np.where(hit.any(1), hit.argmax(1), -1)       # block holding the actor in each frame
        ok = blk >= 0
        rows = np.nonzero(inside)[0][ok]
        base = blk[ok] * NB
        idx = base[:, None] + np.arange(NB)[None]           # [w_ok, 30]
        clip[rows] = xyz_all[tt[ok][:, None], idx]
        vm[rows] = val_all[tt[ok][:, None], idx]
        # the ball is identical in every block; keep it even where the actor is missing
        rows_b = np.nonzero(inside)[0]
        clip[rows_b, 0] = xyz_all[tt, 0]; vm[rows_b, 0] = val_all[tt, 0]
        keep.append(i); xyz.append(clip); valid.append(vm)
    keep = np.array(keep, np.int64)
    out = OUT / f"{gid}.h5"
    S = h5py.string_dtype()
    with h5py.File(out, "w") as o:
        o.attrs["game"] = gid; o.attrs["split"] = split; o.attrs["fps"] = 25; o.attrs["half_window"] = HALF
        o.attrs["joints"] = np.array(["ball"] + [str(j) for j in joints], dtype=h5py.string_dtype()); o.attrs["source_file"] = MERGED.name
        o.create_dataset("xyz", data=np.stack(xyz) if keep.size else np.zeros((0, W, NB, 3), np.float16), compression="gzip", compression_opts=4)
        o.create_dataset("valid", data=np.stack(valid) if keep.size else np.zeros((0, W, NB), bool), compression="gzip", compression_opts=4)
        for c, v in cols.items():
            o.create_dataset(c, data=np.array(v[keep].astype(str), dtype=object), dtype=S)
        o.create_dataset("frame", data=fr[keep]); o.create_dataset("position_ms", data=pos[keep]); o.create_dataset("row", data=keep)
    return gid, n, len(keep), out.stat().st_size / 1e6


if __name__ == "__main__":
    gids = sys.argv[1:] or sorted(p.stem for p in SKELK.glob("*.npz"))
    for gid in gids:
        g, n, k, mb = build(gid)
        print(f"{g}: {k}/{n} events with a tracked actor -> {mb:.0f} MB", flush=True)
