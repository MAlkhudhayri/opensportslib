"""Video spotting annotations with the PFF (SoccerNet-GAR) labels on our clean 224p Program Feed.

Same layout and split as build_fdp_video.py (final 128083 held out of training), events from the
packaged release FWC2022-PFF-events.json (UTC timestamps; HEADER already shifted +167 ms), the ten
SN-GAR classes, positions = timestamp_utc - video UTC_time_start. Lets the identical recipe run on
the labels the group's earlier video numbers used, to separate pipeline from labels.
"""
import importlib.util, json
from datetime import datetime, timezone
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = Path("/ibex/scratch/alkhudmk/fdp_video")
PFF = Path("/ibex/user/alkhudmk/fwc2022/release/FWC2022-PFF-events.json")
TEST_GAME = "128083"
CLASSES = ["PASS", "HEADER", "HIGH PASS", "OUT", "CROSS", "THROW IN", "SHOT", "PLAYER SUCCESSFUL TACKLE", "FREE KICK", "GOAL"]

def load(n):
    s = importlib.util.spec_from_file_location(n, HERE / f"{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def main():
    gl = load("gar10_labels"); G = gl.games()
    pff = json.load(open(PFF))
    per_split = {"train": [], "valid": [], "test": []}; counts = {k: 0 for k in per_split}
    for g in sorted(pff["data"], key=lambda x: x["id"]):
        gid, sp = g["id"], g["split"]
        if gid == TEST_GAME or gid not in G:
            continue
        v0 = gl.utc_ms(G[gid]["video_utc_start"])
        events = []
        for e in g["events"]:
            if e["label"] not in CLASSES:
                continue
            pos = gl.utc_ms(e["timestamp_utc"]) - v0
            if pos < 0:
                continue
            events.append({"head": "action", "label": e["label"], "position_ms": int(pos), "timestamp_utc": e["timestamp_utc"]})
        events.sort(key=lambda e: e["position_ms"])
        per_split[sp].append({"id": gid, "metadata": {"split": sp, "label_source": "PFF / SoccerNet-GAR"},
                              "inputs": [{"type": "video", "path": f"224p/{gid}.mp4", "fps": 25.0, "UTC_time_start": G[gid]["video_utc_start"]}],
                              "events": events})
        counts[sp] += len(events)
    for sp, data in per_split.items():
        payload = {"version": "2.0", "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "task": "localization",
                   "dataset_name": f"FWC2022-PFF-video-{sp}", "description": "PFF (SoccerNet-GAR) events on the FWC2022 Program Feed at 224p, positions from UTC.",
                   "modalities": ["video"], "metadata": {"split": sp, "source": str(PFF)}, "labels": {"action": {"type": "single_label", "labels": CLASSES}}, "data": data}
        (OUT / f"annotations_pff_{sp}.json").write_text(json.dumps(payload))
        print(sp, len(data), "games", counts[sp], "events")

if __name__ == "__main__":
    main()
