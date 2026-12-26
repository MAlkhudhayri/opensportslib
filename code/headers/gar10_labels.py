"""FDP-2022 GAR10 labels (KAUST-FRI/FDP-2022, revision events, gar10.json).

The GAR10 manifest maps the raw FIFA events onto the ten SN-GAR classes with
the SN-GAR priority rule (one label per 40 ms video frame), so a tracking model
trained on it is directly comparable with a video model trained on the same
file. Event UTC = stored timestamp_utc + the game's annotation_offset_ms, as
the dataset README prescribes. Same split and held-out final as pff_labels.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path("/ibex/user/alkhudmk/fwc2022")
GAR10 = Path("/ibex/user/alkhudmk/fdp2022/hf/gar10.json")
HERE = Path(__file__).resolve().parent
SHIFT_MS = 0
CLASSES = ["PASS", "HEADER", "HIGH PASS", "OUT", "CROSS", "THROW IN", "SHOT",
           "PLAYER SUCCESSFUL TACKLE", "FREE KICK", "GOAL"]


def annot_dir(label):
    return ROOT / f"gar10_annotations_{label.lower().replace(' ', '_')}"


def utc_ms(s):
    return int(round(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000))


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S.%f")


_G = None


def manifest():
    global _G
    if _G is None:
        _G = json.load(open(GAR10))
    return _G


def games():
    """{fwc_game_id: {"mid": "M01", "offset_ms": int, "video_utc_start": str, "sample": dict}}."""
    out = {}
    for s in manifest()["data"]:
        trk = next(i for i in s["inputs"] if i["type"] == "player_joints_h5")
        vid = next(i for i in s["inputs"] if i["type"] == "video" and i["path"].endswith("FeedProgram.mp4"))
        out[str(trk["metadata"]["source_game_id"])] = {"mid": s["id"], "offset_ms": int(s["metadata"].get("annotation_offset_ms") or 0),
                                                        "video_utc_start": vid["UTC_time_start"], "sample": s}
    return out


def labels(label="HEADER", shift_ms=None):
    """{fwc_game_id: sorted UTC ms}, and {fwc_game_id: split} (the SNGAR split, shared with PFF)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("pff_labels", HERE / "pff_labels.py")
    pl = importlib.util.module_from_spec(spec); spec.loader.exec_module(pl)
    _, split = pl.labels("HEADER")
    shift = SHIFT_MS if shift_ms is None else shift_ms
    out = {g: np.array([], np.int64) for g in split}
    for gid, info in games().items():
        ts = [utc_ms(e["timestamp_utc"]) + info["offset_ms"] + shift
              for e in info["sample"]["events"] if e["label"] == label]
        out[gid] = np.sort(np.array(ts, np.int64))
    return out, split


def write_annotations(label="HEADER"):
    import h5py
    lab, _ = labels(label)
    out_dir = annot_dir(label); out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for gid, ts in sorted(lab.items()):
        with h5py.File(ROOT / gid / "live_ball.h5", "r") as f:
            stamps, half = f["timestamp_utc"][:], f["half"][:]
        s = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in stamps])
        order = np.argsort(s, kind="stable"); s, half = s[order], half[order]
        kicks = [utc_ms(s[half == p][0]) for p in sorted(set(int(h) for h in np.unique(half) if int(h) > 0)) if (half == p).any()]
        if not kicks:
            continue
        v0 = kicks[0]
        ev = [{"label": "Header", "position_ms": int(t - v0), "timestamp_utc": iso(int(t)), "team": "", "visibility": "visible", "metadata": {"note": ""}} for t in ts]
        ev += [{"label": "Kickoff", "position_ms": int(k - v0), "timestamp_utc": iso(int(k)), "team": "", "visibility": "visible", "metadata": {"note": ""}} for k in kicks]
        ev.sort(key=lambda e: e["position_ms"])
        payload = {"version": "2.0", "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "task": "localization",
                   "dataset_name": f"FWC2022-GAR10-{label}",
                   "data": [{"id": gid, "inputs": [{"type": "video", "path": f"{gid}.mp4", "UTC_time_start": iso(v0)},
                                                   {"type": "player_joints_h5", "path": f"{gid}/live_joints.h5", "ball_path": f"{gid}/live_ball.h5"}],
                             "events": ev}]}
        (out_dir / f"{gid}.json").write_text(json.dumps(payload, indent=1))
        written.append((gid, len(ts), len(kicks)))
    return written


if __name__ == "__main__":
    import sys
    for label in (sys.argv[1:] or CLASSES):
        lab, sp = labels(label)
        n = {k: sum(len(lab[g]) for g in lab if sp[g] == k) for k in ("train", "valid", "test")}
        w = write_annotations(label)
        print(f"{label:26s} train {n['train']:6d} valid {n['valid']:5d} test {n['test']:5d} | wrote {len(w)} -> {annot_dir(label).name}", flush=True)
