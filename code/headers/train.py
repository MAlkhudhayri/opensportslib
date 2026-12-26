"""Train and evaluate a header-spotting baseline on the cached node features.

Protocols (see DATA_NOTE):

  pseudo  train on 56 games / validate on 7 games with skeleton_recall
          pseudo-labels, test on the 2022 final against its human labels.
  human   final only: train on period 1 with human labels, test on period 2.

The test score comes from the same evaluator as B0
(scripts/run_h5_header_rule_inference.py: GroundTruth + evaluate).

    python train.py --model b2 --protocol pseudo --out runs/b2_pseudo
"""

import argparse
import importlib.util
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models import MODELS

ROOT = Path("/ibex/user/alkhudmk/fwc2022")
FEAT_DIR = ROOT / "features"
IDENTITY = False      # hold each player in one slot for the whole clip
SLOTS = 0             # keep only the ball and the first SLOTS-1 players (0 = all)
GRAPH = "field"       # "field": 23 player nodes; "skeleton": ball + 29 joints of the nearest player
PSEUDO = ROOT / "headers_annotations.json"
HUMAN = ROOT / "FWC2022-final-224p-Milli-OpenSportsLib.json"
TEST_GAME = "128083"
OSL_SCRIPT = Path("/home/alkhudmk/ai4sports_semester2/opensportslib/scripts/run_h5_header_rule_inference.py")

FPS = 25
DILATE = 2              # frames either side of a header counted positive (+-80 ms)
NMS_HALF = 12           # peak suppression, +-0.5 s
BINARY = ["is_ball", "is_home", "is_away", "valid"]
# Feature groups that can be zeroed out, to test what each contributes.
DROP_GROUPS = {
    "rel": ["rel_x", "rel_y", "rel_z", "dist_head_ball", "dist_wrist_ball"],
    "vel": ["vx", "vy", "vz"],
    "pose": ["l_wrist_z", "r_wrist_z", "l_ankle_z", "r_ankle_z", "hip_x", "hip_y"],
}
DROP = []


# ----------------------------------------------------------------------------- labels
def utc_ms(s):
    return int(round(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000))


LABEL = "HEADER"
# joint multi-class training: --label ALL trains one head per class below
ALL_CLASSES = ["HEADER", "SHOT", "PASS", "THROW IN", "CROSS", "OUT", "PLAYER SUCCESSFUL TACKLE", "FREE KICK"]
# the FIFA feed: the eight classes with a PFF counterpart first, then FDP-only ones
FDP_CLASSES = ["HEADER", "SHOT", "PASS", "THROW IN", "CROSS", "FREE KICK", "TACKLE", "CLEARANCE",
               "AERIAL DUEL", "BLOCK", "FOUL", "CORNER", "GOAL KICK", "INTERCEPTION"]
CLASSES = None        # list of classes when multi-class, else None
SOURCE = "pff"        # label source for --protocol pff: pff (PFF event feed) or fdp (FIFA FDP-2022 feed)


GAR10_CLASSES = ["PASS", "HEADER", "HIGH PASS", "OUT", "CROSS", "THROW IN", "SHOT",
                 "PLAYER SUCCESSFUL TACKLE", "FREE KICK"]       # GOAL dropped: a test game has none


def label_module():
    name = {"fdp": "fdp_labels", "gar10": "gar10_labels"}.get(SOURCE, "pff_labels")
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def is_multi():
    return CLASSES is not None


def pff_labels_split():
    """PFF event-feed labels and the SNGAR split, mapped onto our game ids.

    The final (128083) sits in SNGAR's train split, but it is the only game with
    human annotations and the test game of every earlier result, so we hold it
    out of training rather than spend it.
    """
    m = label_module()
    if is_multi():
        per = {c: m.labels(c)[0] for c in CLASSES}
        _, split = m.labels(CLASSES[0])
        lab = {g: {c: per[c][g] for c in CLASSES} for g in split}
    else:
        lab, split = m.labels(LABEL)
    train_ids = sorted(g for g, s in split.items() if s == "train" and g != TEST_GAME)
    val_ids = sorted(g for g, s in split.items() if s == "valid")
    test_ids = sorted(g for g, s in split.items() if s == "test")
    return lab, train_ids, val_ids, test_ids


def pseudo_labels():
    d = json.loads(PSEUDO.read_text())
    return {g["id"]: np.array(sorted(utc_ms(e["timestamp_utc"]) for e in g["events"] if e["label"] == "header"))
            for g in d["data"]}


def human_labels():
    g = json.loads(HUMAN.read_text())["data"][0]
    v0 = utc_ms(next(i for i in g["inputs"] if i["type"] == "video")["UTC_time_start"])
    return np.array(sorted(v0 + e["position_ms"] for e in g["events"] if e["label"] == "Header"))


def ms_to_frames(t_ms, events_ms, tol=60):
    idx = np.clip(np.searchsorted(t_ms, events_ms), 1, len(t_ms) - 1)
    idx = np.where(np.abs(t_ms[idx - 1] - events_ms) < np.abs(t_ms[idx] - events_ms), idx - 1, idx)
    return idx[np.abs(t_ms[idx] - events_ms) <= tol]


# ----------------------------------------------------------------------------- data
SKELK_DIR = ROOT / "skel_k4"
N_FIELD = 23


def hier_layout(Xf, feats, dk):
    """[T, 23 + K*30, F_field]: field nodes then the K candidate skeletons.

    Skeleton columns are written into the field column of the same meaning
    (x..vz, rel_*, dist_ball -> dist_head_ball, is_ball, is_home, valid) and
    is_away is set from is_home, so one normaliser serves both node kinds.
    """
    Xk, fk = dk["X"], list(dk["features"])
    T, NK, _ = Xk.shape
    out = np.zeros((T, N_FIELD + NK, len(feats)), np.float16)
    out[:, :N_FIELD] = Xf
    pairs = [(f, f) for f in ["x", "y", "z", "vx", "vy", "vz", "rel_x", "rel_y", "rel_z", "is_ball", "is_home", "valid"]]
    pairs.append(("dist_ball", "dist_head_ball"))
    for a, b in pairs:
        out[:, N_FIELD:, feats.index(b)] = Xk[:, :, fk.index(a)]
    joint = np.ones(NK, bool); joint[::30] = False          # node 0 of each block is the ball copy
    out[:, N_FIELD:, feats.index("is_away")] = np.where(joint[None], 1 - Xk[:, :, fk.index("is_home")], 0)
    return out


class Game:
    def __init__(self, gid, events_ms, frame_range=None):
        d = np.load(FEAT_DIR / f"{gid}.npz")
        self.id, self.X, self.t_ms, self.half = gid, d["X"], d["t_ms"], d["half"]
        self.features = list(d["features"])
        if GRAPH == "hier":
            # field graph followed by the K nearest players' skeletons, the
            # skeleton columns moved into the matching field columns
            self.X = hier_layout(self.X, self.features, np.load(SKELK_DIR / f"{gid}.npz"))
        if SLOTS:
            # nearest-player ablation: slot 0 is the ball, slot 1 the player
            # nearest it, so the first SLOTS columns are the SLOTS-1 nearest players
            self.X = np.ascontiguousarray(self.X[:, :SLOTS])
        if IDENTITY:
            # pid[t, k] is the player in slot k at frame t; inv[t, p] is the slot
            # holding player p at frame t (-1 if absent). inv is what lets a clip
            # follow one player through the per-frame re-sorting.
            self.pid = d["pid"]
            T_, N_ = self.pid.shape
            n_players = len(d["player_ids"])
            self.inv = np.full((T_, n_players), -1, np.int16)
            t_idx = np.repeat(np.arange(T_), N_ - 1)
            slots = np.tile(np.arange(1, N_), T_).astype(np.int16)
            pp = self.pid[:, 1:].ravel()
            ok = pp >= 0
            self.inv[t_idx[ok], pp[ok]] = slots[ok]
        if DROP:
            # zero the dropped columns; x, y, z stay so graph building still works
            self.X = self.X.copy()
            for name in DROP:
                self.X[:, :, self.features.index(name)] = 0
        T = len(self.t_ms)
        if is_multi():
            self.heads_c = {c: ms_to_frames(self.t_ms, events_ms[c]) for c in CLASSES}
            self.heads = np.unique(np.concatenate(list(self.heads_c.values())))   # any event, for sampling
            self.y = np.zeros((T, len(CLASSES)), np.float32)
            for ci, c in enumerate(CLASSES):
                for k in range(-DILATE, DILATE + 1):
                    self.y[np.clip(self.heads_c[c] + k, 0, T - 1), ci] = 1
        else:
            self.heads = ms_to_frames(self.t_ms, events_ms)
            self.y = np.zeros(T, np.float32)
            for k in range(-DILATE, DILATE + 1):
                self.y[np.clip(self.heads + k, 0, T - 1)] = 1
        self.use = self.half > 0                       # out-of-play frames ignored
        if frame_range is not None:
            r = np.zeros(T, bool)
            r[frame_range[0]:frame_range[1]] = True
            self.use &= r
            self.heads = self.heads[r[self.heads]]
            if is_multi():
                self.heads_c = {c: h[r[h]] for c, h in self.heads_c.items()}
        near = np.zeros(T, bool)
        for k in range(-FPS, FPS + 1):
            near[np.clip(self.heads + k, 0, T - 1)] = True
        dname = "dist_head_ball" if "dist_head_ball" in self.features else "dist_ball"   # skeleton graph: node 1 is the nose
        dist = self.X[:, 1, self.features.index(dname)].astype(np.float32)
        ball_ok = self.X[:, 0, self.features.index("valid")] > 0
        if LABEL == "HEADER" and not is_multi():
            self.hard = np.nonzero(self.use & ball_ok & (dist < 1.0) & ~near)[0]
        else:
            self.hard = np.nonzero(self.use & ball_ok & ~near)[0]
        self.rand = np.nonzero(self.use)[0]


class Normalizer:
    def __init__(self, games, features):
        self.bin = np.array([f in BINARY for f in features])
        self.valid_i = features.index("valid")
        xs = []
        for g in games:
            idx = np.random.default_rng(0).choice(g.rand, min(5000, len(g.rand)), replace=False)
            x = g.X[idx].astype(np.float32).reshape(-1, len(features))
            xs.append(x[x[:, self.valid_i] > 0])
        x = np.concatenate(xs)
        self.mean = np.where(self.bin, 0, x.mean(0)).astype(np.float32)
        self.std = np.where(self.bin, 1, x.std(0) + 1e-3).astype(np.float32)

    def __call__(self, x):  # torch [..., N, F]
        valid = x[..., self.valid_i] > 0
        mean = torch.as_tensor(self.mean, device=x.device)
        std = torch.as_tensor(self.std, device=x.device)
        return ((x - mean) / std) * valid[..., None], valid

    def state(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


def identity_clip(g, s, L):
    """Clip [L, N, F] with each slot holding one player for every frame.

    Players are assigned to slots by their proximity order at the clip's middle
    frame, so slot semantics ("slot 1 is nearest the ball") still hold at the
    moment that matters, and then held fixed. A player absent from a frame
    leaves a zero row (valid = 0); a player present but not at the anchor frame
    is dropped for that clip.
    """
    X = g.X[s:s + L]
    anchor = g.pid[s + L // 2, 1:]                         # [N-1] player idx or -1
    inv = g.inv[s:s + L]                                   # [L, n_players]
    out = np.zeros_like(X)
    out[:, 0] = X[:, 0]                                    # the ball keeps slot 0
    keep = anchor >= 0
    J = inv[:, anchor[keep]]                               # [L, n_keep] slot per frame
    ok = J >= 0
    t_idx = np.nonzero(ok)[0]
    k_idx = np.nonzero(keep)[0][np.nonzero(ok)[1]] + 1     # destination slots
    out[t_idx, k_idx] = X[t_idx, J[ok]]
    return out


def sample_batch(games, batch, L, rng):
    X, Y, M = [], [], []
    weights = np.array([len(g.rand) for g in games], float)
    weights /= weights.sum()
    for _ in range(batch):
        g = games[rng.choice(len(games), p=weights)]
        r = rng.random()
        if r < 0.4 and len(g.heads):
            c = rng.choice(g.heads) + rng.integers(-L // 2 + 4, L // 2 - 4)
        elif r < 0.7 and len(g.hard):
            c = rng.choice(g.hard) + rng.integers(-L // 2 + 4, L // 2 - 4)
        else:
            c = rng.choice(g.rand)
        s = int(np.clip(c - L // 2, 0, len(g.t_ms) - L))
        X.append(identity_clip(g, s, L) if IDENTITY else g.X[s:s + L])
        Y.append(g.y[s:s + L]); M.append(g.use[s:s + L])
    return (torch.from_numpy(np.stack(X).astype(np.float32)),
            torch.from_numpy(np.stack(Y)), torch.from_numpy(np.stack(M)))


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_game(model, norm, g, device, chunk=512, ctx=64, L=64, stride=32):
    model.eval()
    T = len(g.t_ms)
    if IDENTITY:
        # identity assignments are only valid near their anchor, so infer in
        # training-length windows, each anchored at its own middle, and average
        # the overlaps rather than running one long chunk
        acc, cnt = np.zeros(T, np.float32), np.zeros(T, np.float32)
        starts = list(range(0, max(T - L, 0) + 1, stride))
        if starts[-1] != T - L:
            starts.append(T - L)
        for i in range(0, len(starts), 64):
            ss = starts[i:i + 64]
            raw = torch.from_numpy(np.stack([identity_clip(g, s0, L) for s0 in ss])
                                   .astype(np.float32)).to(device)
            x, m = norm(raw)
            p = torch.sigmoid(model(x, m, raw=raw)).float().cpu().numpy()
            for k, s0 in enumerate(ss):
                acc[s0:s0 + L] += p[k]; cnt[s0:s0 + L] += 1
        return acc / np.maximum(cnt, 1)
    out = np.zeros((T, len(CLASSES)) if is_multi() else T, np.float32)
    starts = list(range(0, T, chunk))
    groups = getattr(model, "infer_groups", 8)
    for i in range(0, len(starts), groups):
        xs, spans = [], []
        for s in starts[i:i + groups]:
            a, b = max(0, s - ctx), min(T, s + chunk + ctx)
            xs.append((a, b, s, min(T, s + chunk)))
        Lmax = max(b - a for a, b, _, _ in xs)
        batch = np.zeros((len(xs), Lmax) + g.X.shape[1:], np.float32)
        for k, (a, b, _, _) in enumerate(xs):
            batch[k, :b - a] = g.X[a:b]
        raw = torch.from_numpy(batch).to(device)
        x, m = norm(raw)
        p = torch.sigmoid(model(x, m, raw=raw)).float().cpu().numpy()
        for k, (a, b, s, e) in enumerate(xs):
            out[s:e] = p[k, s - a:e - a]
    return out


def peaks(prob, use, thresh=0.01):
    p = np.where(use, prob, 0)
    order = np.argsort(-p)
    taken = np.zeros(len(p), bool)
    keep = []
    for i in order:
        if p[i] < thresh:
            break
        if taken[i]:
            continue
        keep.append(i)
        taken[max(0, i - NMS_HALF):i + NMS_HALF + 1] = True
    return np.array(sorted(keep), dtype=int)


def ap_at_1s(pk, conf, heads):
    """Average precision at 1 s tolerance, greedy matching by confidence."""
    if len(heads) == 0:
        return float("nan")
    order = np.argsort(-conf)
    used = np.zeros(len(heads), bool)
    tp = np.zeros(len(order))
    for r, i in enumerate(order):
        d = np.abs(heads - pk[i])
        d[used] = 10 ** 9
        j = int(np.argmin(d)) if len(d) else -1
        if j >= 0 and d[j] <= FPS:
            used[j] = True
            tp[r] = 1
    ctp = np.cumsum(tp)
    prec = ctp / np.arange(1, len(tp) + 1)
    rec = ctp / len(heads)
    ap, prev_r = 0.0, 0.0
    for k in range(len(tp)):
        if tp[k]:
            ap += prec[k:].max() * (rec[k] - prev_r)
            prev_r = rec[k]
    return ap


def best_f1_threshold(results):
    """Pick the confidence threshold maximising F1 at 1 s over validation games."""
    best = (0.0, 0.5)
    for th in np.linspace(0.05, 0.95, 19):
        tp = fp = fn = 0
        for pk, conf, heads in results:
            sel = pk[conf >= th]
            used = np.zeros(len(heads), bool)
            for p in sel:
                d = np.abs(heads - p)
                d[used] = 10 ** 9
                j = int(np.argmin(d)) if len(d) else -1
                if j >= 0 and d[j] <= FPS:
                    used[j] = True
                    tp += 1
                else:
                    fp += 1
            fn += (~used).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        best = max(best, (f1, float(th)))
    return best


def write_predictions(path, g, prob, pk, name):
    events = [{"head": "Actions", "label": "Header", "confidence_score": float(prob[i]),
               "timestamp_utc": datetime.fromtimestamp(g.t_ms[i] / 1000, tz=timezone.utc)
               .replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S.%f")} for i in pk]
    Path(path).write_text(json.dumps({"version": "2.0", "task": "action_spotting",
                                      "dataset_name": name, "data": [{"id": g.id, "events": events}]}))


def official_eval(pred_paths, work_dir, periods=None):
    """Score with the B0 evaluator; `periods` restricts the play windows (1-based)."""
    spec = importlib.util.spec_from_file_location("osl_rule", OSL_SCRIPT)
    osl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(osl)
    gt = osl.GroundTruth(str(HUMAN), ROOT, [ROOT / TEST_GAME])
    if periods is not None:
        gt.windows = [w for k, w in enumerate(gt.windows, 1) if k in periods]
    work_dir.mkdir(parents=True, exist_ok=True)
    return osl.evaluate(gt, list(pred_paths), work_dir, predictions_paths=pred_paths, game_ids=[TEST_GAME])


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--protocol", default="pseudo", choices=["pseudo", "human", "pff"])
    ap.add_argument("--label", default="HEADER", help="PFF action class for --protocol pff, or ALL for joint multi-class")
    ap.add_argument("--source", default="pff", choices=["pff", "fdp", "gar10"], help="label source for --protocol pff")
    ap.add_argument("--graph", default="field", choices=["field", "skeleton", "skelk", "hier"],
                    help="skeleton: the 30-node joint graph of the nearest player (reads skel/)")
    ap.add_argument("--slots", type=int, default=0,
                    help="keep only the ball plus the nearest SLOTS-1 players; 2 = ball and nearest player")
    ap.add_argument("--identity", action="store_true",
                    help="identity-consistent slots: assign players to slots at the clip middle and hold them (reads features_v2)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--clip", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--pos-weight", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="checkpoint to fine-tune from")
    ap.add_argument("--edge-type", default="full", help="graph edges for b3/b4 (see models.EDGE_TYPES)")
    ap.add_argument("--conv", default="graphconv", help="b3 conv: graphconv, gin, gat, sageconv, gen")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--radius", type=float, default=None)
    ap.add_argument("--drop", default="", help="comma-separated feature groups to zero: rel, vel, pose")
    ap.add_argument("--no-frame", action="store_true", help="b9 ablation: uniform candidate weights, no frame context")
    ap.add_argument("--eval-only", action="store_true", help="skip training: load <out>/best.pt (model + normalizer) and run val thresholds + test")
    a = ap.parse_args()
    global LABEL, IDENTITY, FEAT_DIR, SLOTS, GRAPH, CLASSES, SOURCE
    LABEL = a.label
    SOURCE = a.source
    if a.label == "ALL":
        CLASSES = list({"fdp": FDP_CLASSES, "gar10": GAR10_CLASSES}.get(SOURCE, ALL_CLASSES))
        if a.protocol != "pff":
            raise SystemExit("--label ALL needs --protocol pff")
    IDENTITY = a.identity
    SLOTS = a.slots
    GRAPH = a.graph
    if GRAPH == "skeleton":
        FEAT_DIR = ROOT / "skel"
    elif GRAPH == "skelk":
        FEAT_DIR = ROOT / "skel_k4"      # K nearest players, 30-node blocks
    if GRAPH == "hier":
        FEAT_DIR = ROOT / "features"     # plus skel_k4, joined in Game
    if GRAPH != "field" and (IDENTITY or SLOTS):
        raise SystemExit("--identity/--slots apply to the field graph only")
    if SLOTS and IDENTITY:
        raise SystemExit("--slots and --identity are not combinable: slot truncation assumes proximity order")
    if IDENTITY:
        FEAT_DIR = ROOT / "features_v2"

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.drop:
        global DROP
        DROP = [f for g in a.drop.split(",") for f in DROP_GROUPS[g.strip()]]
        print(f"[data] zeroing {len(DROP)} features: {DROP}", flush=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    human = human_labels()
    if a.protocol == "pseudo":
        plab = pseudo_labels()
        ids = sorted(p.stem for p in FEAT_DIR.glob("*.npz") if p.stem != TEST_GAME)
        val_ids = ids[::10]
        train_ids = [i for i in ids if i not in val_ids]
        train = [Game(i, plab[i]) for i in train_ids]
        val = [Game(i, plab[i]) for i in val_ids]
        test = Game(TEST_GAME, human)
        test_periods = None
    elif a.protocol == "pff":
        plab, train_ids, val_ids, test_ids = pff_labels_split()
        if a.eval_only:
            train_ids = train_ids[:1]        # one game for feature names/shapes; normalizer comes from best.pt
        train = [Game(i, plab[i]) for i in train_ids]
        val = [Game(i, plab[i]) for i in val_ids]
        test = [Game(i, plab[i]) for i in test_ids]
        test_periods = None
    else:
        full = Game(TEST_GAME, human)
        p1 = np.nonzero(full.half == 1)[0]
        p2 = np.nonzero(full.half == 2)[0]
        train = [Game(TEST_GAME, human, (p1.min(), p1.max() + 1))]
        val = []
        test = full
        test_periods = [2]
    print(f"[data] train {len(train)} games, {sum(len(g.heads) for g in train)} headers | "
          f"val {len(val)} games | load {time.time() - t0:.0f}s", flush=True)

    feats = train[0].features
    norm = Normalizer(train, feats)
    if a.eval_only:
        ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        norm.mean = np.asarray(ck["norm"]["mean"], np.float32); norm.std = np.asarray(ck["norm"]["std"], np.float32)
        a.iters = 0
        print("[eval-only] loaded normalizer and model from", out / "best.pt", flush=True)
    kw = {}
    if a.model in ("b3", "b4"):
        kw = dict(edge_type=a.edge_type, k=a.k, radius=a.radius)
    if a.model == "b3":
        kw["conv"] = a.conv
    if a.model == "b9":
        kw = dict(use_frame=not a.no_frame)
    if is_multi():
        kw["num_out"] = len(CLASSES)
    model = MODELS[a.model](train[0].X.shape[1], len(feats), **kw).to(device)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=device)["model"])
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.05) if a.iters > 0 else None
    pos_w = torch.tensor(a.pos_weight, device=device)

    best, history = (-1.0, None), []
    for it in range(1, a.iters + 1):
        model.train()
        x, y, m = sample_batch(train, a.batch, a.clip, rng)
        x, y, m = x.to(device), y.to(device), m.to(device)
        xn, valid = norm(x)
        logit = model(xn, valid, raw=x)
        mm = m[..., None] if is_multi() else m
        loss = (F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_w, reduction="none") * mm).sum() / mm.sum().clamp(min=1) / (len(CLASSES) if is_multi() else 1)
        if hasattr(model, "aux_loss"):
            loss = loss + model.aux_loss()        # e.g. B8's hyper-joint divergence term
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if it % 200 == 0:
            print(f"[train] it {it} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        if val and (it % a.val_every == 0 or it == a.iters):
            if is_multi():
                per_c = {c: [] for c in CLASSES}
                for g in val:
                    prob = predict_game(model, norm, g, device)
                    for ci, c in enumerate(CLASSES):
                        pk = peaks(prob[:, ci], g.use)
                        heads = g.heads_c[c][g.use[g.heads_c[c]]]
                        per_c[c].append(ap_at_1s(pk, prob[pk, ci], heads))
                cls_ap = {c: float(np.nanmean(v)) for c, v in per_c.items()}
                vap = float(np.nanmean(list(cls_ap.values())))
                history.append({"iter": it, "val_ap1s_mean": vap, "val_ap1s_per_class": cls_ap})
                print(f"[val] it {it} AP@1s mean over classes {vap:.4f} | " +
                      " ".join(f"{c.split()[0]}:{v:.3f}" for c, v in cls_ap.items()), flush=True)
            else:
                res, aps = [], []
                for g in val:
                    prob = predict_game(model, norm, g, device)
                    pk = peaks(prob, g.use)
                    heads = g.heads[g.use[g.heads]]
                    aps.append(ap_at_1s(pk, prob[pk], heads))
                    res.append((pk, prob[pk], heads))
                vap = float(np.nanmean(aps))
                history.append({"iter": it, "val_ap1s_pseudo": vap})
                print(f"[val] it {it} AP@1s vs pseudo-labels {vap:.4f}", flush=True)
            if vap > best[0]:
                best = (vap, it)
                torch.save({"model": model.state_dict(), "norm": norm.state(), "args": vars(a)}, out / "best.pt")
    if not val and not a.eval_only:
        torch.save({"model": model.state_dict(), "norm": norm.state(), "args": vars(a)}, out / "best.pt")
    train_time = time.time() - t0

    # ---- test: official evaluator on the final ----------------------------------
    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
    if val and is_multi():
        res = {c: [] for c in CLASSES}
        for g in val:
            prob = predict_game(model, norm, g, device)
            for ci, c in enumerate(CLASSES):
                pk = peaks(prob[:, ci], g.use)
                res[c].append((pk, prob[pk, ci], g.heads_c[c][g.use[g.heads_c[c]]]))
        ft = {c: best_f1_threshold(res[c]) for c in CLASSES}
        val_f1 = {c: v[0] for c, v in ft.items()}
        thresh = {c: v[1] for c, v in ft.items()}
    elif val:
        res = []
        for g in val:
            prob = predict_game(model, norm, g, device)
            pk = peaks(prob, g.use)
            res.append((pk, prob[pk], g.heads[g.use[g.heads]]))
        val_f1, thresh = best_f1_threshold(res)
    else:
        val_f1, thresh = float("nan"), 0.5
    if isinstance(test, list) and is_multi():
        # joint model: one prediction file per game and class, scored per class
        spec = importlib.util.spec_from_file_location("pff_eval", Path(__file__).resolve().parent / "pff_eval.py")
        pe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pe)
        pred_dir = out / "preds"; pred_dir.mkdir(parents=True, exist_ok=True)
        probs = {}
        for g in test:
            probs[g.id] = predict_game(model, norm, g, device)
            np.save(pred_dir / f"{g.id}_prob.npy", probs[g.id])
        scores = {}
        for ci, c in enumerate(CLASSES):
            tag = c.lower().replace(" ", "_")
            all_paths, thr_paths = {}, {}
            for g in test:
                prob = probs[g.id][:, ci]
                pk_all = peaks(prob, g.use)
                pk_thr = pk_all[prob[pk_all] >= thresh[c]]
                all_paths[g.id] = pred_dir / f"{g.id}_{tag}_all.json"
                thr_paths[g.id] = pred_dir / f"{g.id}_{tag}_thr.json"
                write_predictions(all_paths[g.id], g, prob, pk_all, out.name)
                write_predictions(thr_paths[g.id], g, prob, pk_thr, out.name)
            adir = label_module().annot_dir(c)
            scores[c] = {"all": pe.score_games(all_paths, out / "eval" / tag / "all", name=out.name, label=c, annot_dir=adir),
                         "thr": pe.score_games(thr_paths, out / "eval" / tag / "thr", name=out.name, label=c, annot_dir=adir)}
            s_ = scores[c]["all"]
            print(f"[test:{c}] mean tight {100*s_['mean_tight_avg_mAP']:.1f} "
                  f"+- {100*s_['sd_tight_avg_mAP']:.1f} | pooled AP {100*s_['pooled']['AP']:.1f} "
                  f"R {100*s_['pooled']['recall']:.1f} P {100*s_['pooled']['precision']:.1f}", flush=True)
    elif isinstance(test, list):
        # multi-game split: one prediction file per game, scored by pff_eval
        spec = importlib.util.spec_from_file_location("pff_eval", Path(__file__).resolve().parent / "pff_eval.py")
        pe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pe)
        pred_dir = out / "preds"; pred_dir.mkdir(parents=True, exist_ok=True)
        all_paths, thr_paths = {}, {}
        for g in test:
            prob = predict_game(model, norm, g, device)
            np.save(pred_dir / f"{g.id}_prob.npy", prob)
            pk_all = peaks(prob, g.use)
            pk_thr = pk_all[prob[pk_all] >= thresh]
            all_paths[g.id] = pred_dir / f"{g.id}_all.json"
            thr_paths[g.id] = pred_dir / f"{g.id}_thr.json"
            write_predictions(all_paths[g.id], g, prob, pk_all, out.name)
            write_predictions(thr_paths[g.id], g, prob, pk_thr, out.name)
            print(f"[test] {g.id}: {len(pk_all)} peaks, {len(pk_thr)} above {thresh:.2f}", flush=True)
        adir = label_module().annot_dir(LABEL)
        scores = {"all": pe.score_games(all_paths, out / "eval" / "all", name=out.name, label=LABEL, annot_dir=adir),
                  "thr": pe.score_games(thr_paths, out / "eval" / "thr", name=out.name, label=LABEL, annot_dir=adir)}
        for k in ("all", "thr"):
            s_ = scores[k]
            print(f"[test:{k}] mean tight {100*s_['mean_tight_avg_mAP']:.1f} "
                  f"+- {100*s_['sd_tight_avg_mAP']:.1f} | pooled AP {100*s_['pooled']['AP']:.1f} "
                  f"R {100*s_['pooled']['recall']:.1f} P {100*s_['pooled']['precision']:.1f}", flush=True)
    else:
        prob = predict_game(model, norm, test, device)
        np.save(out / "test_prob.npy", prob)
        pk_all = peaks(prob, np.ones(len(prob), bool))
        pk_thr = pk_all[prob[pk_all] >= thresh]
        name = out.name
        paths = {name: out / "pred_all.json", f"{name}@thr": out / "pred_thr.json"}
        write_predictions(paths[name], test, prob, pk_all, name)
        write_predictions(paths[f"{name}@thr"], test, prob, pk_thr, name)
        scores = official_eval(paths, out / "eval", test_periods)

    summary = {"model": a.model, "protocol": a.protocol, "label": LABEL, "classes": CLASSES, "source": SOURCE, "identity": IDENTITY, "slots": SLOTS, "graph": GRAPH, "params": n_params, "iters": a.iters,
               "best_val_iter": best[1], "best_val_ap1s_pseudo": best[0], "val_f1_pseudo": val_f1,
               "threshold": thresh, "train_time_s": train_time, "history": history, "test": scores}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
