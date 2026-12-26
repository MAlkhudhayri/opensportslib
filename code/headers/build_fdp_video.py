"""Build the video spotting annotation files for the FDP-2022 GAR10 labels.

Writes <out>/annotations_{train,valid,test}.json in the OSL v2 layout that
opensportslib's E2E localization loader reads: one sample per game, one video
input (the 224p transcode of the Program Feed, 25 fps) and events with
`label` and `position_ms` on the video clock. Positions are recomputed from
UTC as the dataset README prescribes:

    position_ms = (timestamp_utc + annotation_offset_ms) - video UTC_time_start

The split is the SN-GAR game split used for every tracking result in this
project, with the final (128083) held out of training.
"""

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("/ibex/scratch/alkhudmk/fdp_video")
TEST_GAME = "128083"


def load(n):
    s = importlib.util.spec_from_file_location(n, HERE / f"{n}.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def main(out=OUT, video_subdir="224p"):
    gl = load("gar10_labels")
    _, split = gl.labels("HEADER")
    G = gl.games()
    classes = gl.CLASSES
    per_split = {"train": [], "valid": [], "test": []}
    counts = {k: 0 for k in per_split}
    for gid, info in sorted(G.items()):
        sp = split[gid]
        if gid == TEST_GAME:
            continue                       # the final is held out of training, as for every tracking result
        s = info["sample"]
        v0 = gl.utc_ms(info["video_utc_start"])
        events = []
        for e in s["events"]:
            t = gl.utc_ms(e["timestamp_utc"]) + info["offset_ms"]
            pos = t - v0
            if pos < 0:
                continue
            events.append({"head": "action", "label": e["label"], "position_ms": int(pos),
                           "timestamp_utc": gl.iso(t), "source_event_id": e.get("source_event_id")})
        events.sort(key=lambda e: e["position_ms"])
        per_split[sp].append({"id": gid, "metadata": {"fdp_id": info["mid"], "split": sp, "annotation_offset_ms": info["offset_ms"]},
                              "inputs": [{"type": "video", "path": f"{video_subdir}/{gid}.mp4", "fps": 25.0,
                                          "UTC_time_start": info["video_utc_start"]}],
                              "events": events})
        counts[sp] += len(events)
    out.mkdir(parents=True, exist_ok=True)
    for sp, data in per_split.items():
        payload = {"version": "2.0", "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "task": "localization",
                   "dataset_name": f"FDP-2022-GAR10-video-{sp}",
                   "description": "FIFA FDP-2022 events mapped to the ten SN-GAR classes (gar10.json), Program Feed at 224p, positions from UTC plus the per-game annotation offset.",
                   "modalities": ["video"], "metadata": {"split": sp, "source": "KAUST-FRI/FDP-2022 revision events, gar10.json"},
                   "labels": {"action": {"type": "single_label", "labels": classes}}, "data": data}
        (out / f"annotations_{sp}.json").write_text(json.dumps(payload, indent=1))
        print(f"{sp}: {len(data)} games, {counts[sp]} events -> {out / f'annotations_{sp}.json'}")


if __name__ == "__main__":
    main()
