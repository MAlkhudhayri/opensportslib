"""Match PFF/SNGAR game ids to FWC2022-skeleton-headers game ids.

The two corpora describe overlapping matches under different id schemes
(SNGAR 3812-3859 plus 10502-10517; FWC2022 128068-128084 plus 132995-133041)
and different clocks (SNGAR position_ms is video-relative, FWC2022 t_ms is UTC).

A constant per-game offset maps one clock to the other, so the pairwise
differences between the two games' event times pile up at that offset when the
pair is correct and stay flat when it is not. We find the modal difference per
pair and score the pair by how many SNGAR events land near an FWC2022
detection at that offset.
"""

import json
import glob
from collections import Counter, defaultdict

import numpy as np

GAR = "/ibex/user/alkhudmk/sngar-frames"
FEAT = "/ibex/user/alkhudmk/fwc2022/features"
PSEUDO = "/ibex/user/alkhudmk/fwc2022/headers_annotations.json"
BIN_MS = 200            # offset histogram resolution
TOL_MS = 500            # an event counts as matched within this of a detection


def sngar_headers():
    """{game_id: sorted header times in ms, video clock}"""
    out = defaultdict(list)
    for sp in ("train", "valid", "test"):
        for e in json.load(open(f"{GAR}/annotations_{sp}.json"))["data"]:
            if e["labels"]["action"]["label"] == "HEADER":
                out[e["metadata"]["game_id"]].append(e["metadata"]["position_ms"])
    return {g: np.sort(np.array(v, dtype=np.int64)) for g, v in out.items()}


def fwc_headers():
    """{game_id: sorted rule detection times in ms, UTC} from the pseudo-labels."""
    from datetime import datetime, timezone
    out = {}
    for g in json.load(open(PSEUDO))["data"]:
        ts = [int(round(datetime.fromisoformat(e["timestamp_utc"])
                        .replace(tzinfo=timezone.utc).timestamp() * 1000))
              for e in g["events"] if e["label"] == "header"]
        if ts:
            out[g["id"]] = np.sort(np.array(ts, dtype=np.int64))
    return out


def score(s, f):
    """Best (matched_fraction, offset) for SNGAR times s against FWC times f."""
    d = (f[None, :] - s[:, None]).ravel() // BIN_MS
    if d.size == 0:
        return 0.0, 0
    off = Counter(d.tolist()).most_common(1)[0][0] * BIN_MS
    # refine: count s + off within TOL of any f
    k = np.searchsorted(f, s + off)
    k = np.clip(k, 1, len(f) - 1)
    near = np.minimum(np.abs(f[k] - (s + off)), np.abs(f[k - 1] - (s + off)))
    return float((near <= TOL_MS).mean()), int(off)


def main():
    S, F = sngar_headers(), fwc_headers()
    print(f"SNGAR games {len(S)}  FWC games {len(F)}")
    print(f"SNGAR headers {sum(len(v) for v in S.values())}  "
          f"FWC rule detections {sum(len(v) for v in F.values())}")
    rows = []
    for sg, s in S.items():
        best = sorted((score(s, f) + (fg,) for fg, f in F.items()), reverse=True)
        (frac, off, fg), (frac2, _, _) = best[0], best[1]
        rows.append((sg, fg, frac, frac2, off, len(s)))
    rows.sort(key=lambda r: -r[2])
    print(f"\n{'sngar':>6} {'fwc':>7} {'match':>6} {'2nd':>6} {'margin':>7} {'n':>4}")
    for sg, fg, frac, frac2, off, n in rows:
        print(f"{sg:>6} {fg:>7} {frac:6.2f} {frac2:6.2f} {frac - frac2:7.2f} {n:>4}")
    confident = [r for r in rows if r[2] > 0.5 and r[2] - r[3] > 0.3]
    print(f"\nconfident matches: {len(confident)} of {len(rows)}")
    used = Counter(r[1] for r in confident)
    print("fwc ids claimed more than once:", [g for g, c in used.items() if c > 1])
    json.dump({r[0]: {"fwc": r[1], "offset_ms": r[4], "match": r[2]} for r in confident},
              open("crosswalk.json", "w"), indent=1)
    print("wrote crosswalk.json")


if __name__ == "__main__":
    main()
