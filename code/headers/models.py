"""Baselines B1-B9 for frame-level action spotting.

Every model maps a clip of node features x [B, L, N, F] (node 0 the ball,
1..N-1 players sorted by head-to-ball distance) and a node mask [B, L, N]
to per-frame logits [B, L] (num_out=1) or [B, L, C] (joint multi-class).
"""

import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F

from extract_features import IDX

EDGE_TYPES = ["full", "knn", "distance", "ball_knn", "ball_distance", "none", "skeleton"]
_SKEL_A = None


def skeleton_adjacency(device):
    """Bone tree plus ball-to-contact-candidate links for the 30-node skeleton graph."""
    global _SKEL_A
    if _SKEL_A is None:
        from extract_skeleton import skeleton_adjacency as _sa
        _SKEL_A = torch.from_numpy(_sa())
    return _SKEL_A.to(device)


def build_adjacency(raw, mask, edge_type="full", k=8, radius=None):
    """Per-frame adjacency [G, N, N] (bool, no self loops), batched on the GPU.

    Same definitions as opensportslib/datasets/utils/tracking.py
    build_edge_index, on 2-D pitch distance: full, knn (k nearest, made
    symmetric), distance (pairs within radius, default 15 m), ball_knn (ball to
    its k nearest players, plus same-team links among them), ball_distance
    (ball to players within radius, default 20 m, plus same-team links), none.

    Args:
        raw: un-normalised node features [G, N, F]; node 0 is the ball.
        mask: node present [G, N].
    """
    G, N, _ = raw.shape
    xy = raw[..., [IDX["x"], IDX["y"]]].float()
    eye = torch.eye(N, dtype=torch.bool, device=raw.device)[None]
    pair = mask[:, :, None] & mask[:, None, :] & ~eye
    if edge_type == "none":
        return torch.zeros_like(pair)
    if edge_type == "full":
        return pair
    if edge_type == "skeleton":
        return pair & skeleton_adjacency(raw.device)[None]
    D = torch.cdist(xy, xy).masked_fill(~pair, float("inf"))
    if edge_type == "distance":
        return pair & (D <= (radius or 15.0))
    if edge_type == "knn":
        kk = min(k, N - 1)
        idx = D.topk(kk, dim=-1, largest=False).indices
        A = torch.zeros_like(pair).scatter_(-1, idx, True) & pair
        return A | A.transpose(1, 2)
    if edge_type in ("ball_knn", "ball_distance"):
        d_ball = D[:, 0, 1:]                                      # [G, N-1]
        if edge_type == "ball_knn":
            kk = min(k, N - 1)
            near_idx = d_ball.topk(kk, dim=-1, largest=False).indices
            near = torch.zeros_like(d_ball, dtype=torch.bool).scatter_(-1, near_idx, True)
            near &= torch.isfinite(d_ball)
        else:
            near = d_ball <= (radius or 20.0)
        A = torch.zeros_like(pair)
        A[:, 0, 1:] = near
        A[:, 1:, 0] = near
        home = raw[:, 1:, IDX["is_home"]] > 0
        away = raw[:, 1:, IDX["is_away"]] > 0
        same = (home[:, :, None] & home[:, None, :]) | (away[:, :, None] & away[:, None, :])
        A[:, 1:, 1:] = near[:, :, None] & near[:, None, :] & same
        return A & pair
    raise ValueError(f"Unknown edge_type {edge_type}; expected one of {EDGE_TYPES}")


class B1_MLP(nn.Module):
    """Per-frame MLP on the flattened node features; no temporal context."""

    def __init__(self, num_nodes, num_feats, hidden=512, dropout=0.2, num_out=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_nodes * num_feats, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_out),
        )

    def forward(self, x, mask, raw=None):
        B, L = x.shape[:2]
        return self.net(x.reshape(B, L, -1)).squeeze(-1)


class _TemporalBlock(nn.Module):
    def __init__(self, ch, dilation, k=3, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, k, padding=dilation * (k // 2), dilation=dilation)
        self.norm = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(F.gelu(self.norm(self.conv(x))))


class B2_TCN(nn.Module):
    """1D temporal convolution over the flattened per-frame features.

    Dilations 1-2-4-8 with kernel 3 give a 31-frame (1.2 s) receptive field.
    """

    def __init__(self, num_nodes, num_feats, hidden=256, dilations=(1, 2, 4, 8), dropout=0.1, num_out=1):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(num_nodes * num_feats, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.blocks = nn.Sequential(*[_TemporalBlock(hidden, d, dropout=dropout) for d in dilations])
        self.out = nn.Conv1d(hidden, num_out, 1)

    def forward(self, x, mask, raw=None):
        B, L = x.shape[:2]
        h = self.embed(x.reshape(B, L, -1)).transpose(1, 2)
        return self.out(self.blocks(h)).transpose(1, 2).squeeze(-1)


class B3_GNN_GRU(nn.Module):
    """Per-frame GNN (opensportslib GraphEncoder) + bidirectional GRU head.

    Each frame is a fully connected graph over its present nodes; the library
    encoder mean-pools node embeddings to one vector per frame, and the GRU
    turns that sequence into per-frame logits, as in graph_conv_seq + gru.
    """

    def __init__(self, num_nodes, num_feats, hidden=64, layers=4, conv="graphconv", dropout=0.1,
                 edge_type="full", k=8, radius=None, num_out=1):
        super().__init__()
        from opensportslib.models.backbones.builder import GraphEncoder
        self.encoder = GraphEncoder(num_feats, hidden, layers, conv, dropout)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.out = nn.Linear(2 * hidden, num_out)
        self.edge_type, self.k, self.radius = edge_type, k, radius

    def forward(self, x, mask, raw=None):
        B, L, N, Fd = x.shape
        G = B * L
        A = build_adjacency(raw.reshape(G, N, -1), mask.reshape(G, N), self.edge_type, self.k, self.radius)
        present = mask.clone()
        present[..., 0] = True                    # keep the ball so no frame is empty
        v = present.reshape(-1)
        xf = x.reshape(G * N, Fd)[v]
        batch = torch.arange(G, device=x.device).repeat_interleave(N)[v]
        new_idx = torch.cumsum(v.long(), 0) - 1
        g, i, j = A.nonzero(as_tuple=True)
        edge_index = torch.stack([new_idx[g * N + i], new_idx[g * N + j]])
        emb = self.encoder(xf, edge_index, batch)  # [G, hidden]
        h, _ = self.gru(emb.view(B, L, -1))
        return self.out(h).squeeze(-1)


class _STBlock(nn.Module):
    """Graph attention across nodes within a frame, then temporal conv along each node."""

    def __init__(self, h, heads=4, k=5, dropout=0.1):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(h), nn.LayerNorm(h), nn.LayerNorm(h)
        self.attn = nn.MultiheadAttention(h, heads, dropout=dropout, batch_first=True)
        self.t1 = nn.Conv1d(h, h, k, padding=k // 2)
        self.t2 = nn.Conv1d(h, h, k, padding=k // 2)
        self.ff = nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Linear(2 * h, h))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, attn_block):
        B, L, N, h = x.shape
        y = self.n1(x).reshape(B * L, N, h)
        a, _ = self.attn(y, y, y, attn_mask=attn_block, need_weights=False)
        x = x + self.drop(a.reshape(B, L, N, h))
        y = self.n2(x).permute(0, 2, 3, 1).reshape(B * N, h, L)
        y = self.t2(F.gelu(self.t1(y)))
        x = x + self.drop(y.reshape(B, N, h, L).permute(0, 3, 1, 2))
        x = x + self.drop(self.ff(self.n3(x)))
        return x * mask[..., None]


class B4_STGNN(nn.Module):
    """Spatiotemporal GNN: interleaved graph attention (space) and node-wise temporal conv (time)."""

    def __init__(self, num_nodes, num_feats, hidden=64, blocks=3, dropout=0.1, heads=4,
                 edge_type="full", k=8, radius=None, num_out=1):
        super().__init__()
        self.embed = nn.Linear(num_feats, hidden)
        self.node_type = nn.Embedding(2, hidden)   # ball vs player
        self.blocks = nn.ModuleList([_STBlock(hidden, heads=heads, dropout=dropout) for _ in range(blocks)])
        self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, num_out))
        self.heads, self.edge_type, self.k, self.radius = heads, edge_type, k, radius

    def forward(self, x, mask, raw=None):
        B, L, N, _ = x.shape
        A = build_adjacency(raw.reshape(B * L, N, -1), mask.reshape(B * L, N), self.edge_type, self.k, self.radius)
        allowed = A | torch.eye(N, dtype=torch.bool, device=x.device)[None]
        attn_block = (~allowed).repeat_interleave(self.heads, dim=0)   # [B*L*heads, N, N]
        mask = mask.clone()
        mask[..., 0] = True
        types = torch.zeros(N, dtype=torch.long, device=x.device)
        types[1:] = 1
        h = (self.embed(x) + self.node_type(types)) * mask[..., None]
        for blk in self.blocks:
            h = blk(h, mask, attn_block)
        m = mask[..., None].float()
        mean = (h * m).sum(2) / m.sum(2).clamp(min=1)
        mx = h.masked_fill(~mask[..., None], -1e4).max(2).values
        return self.out(torch.cat([mean, mx], -1)).squeeze(-1)


MODELS = {"b1": B1_MLP, "b2": B2_TCN, "b3": B3_GNN_GRU, "b4": B4_STGNN}


# ----------------------------------------------------------------- B5: CTR-GCN
class _CTRGC(nn.Module):
    """Channel-wise topology refinement graph convolution (Chen et al., 2021).

    A plain graph conv shares one adjacency across every channel, so each channel
    aggregates over the same neighbourhood. CTR-GC learns a shared topology and
    then refines it per channel from the data: the pairwise difference of two
    reduced projections gives a per-channel, per-edge correction added to the
    shared matrix. For a single-entity event that is a more selective form of
    aggregation than GraphConv, which is why it is worth testing here.

    Nodes are ball plus 22 players in proximity-sorted slots, so a learnable
    static topology over slots is meaningful even though there is no skeleton.
    """

    def __init__(self, cin, cout, num_nodes, reduction=8):
        super().__init__()
        r = max(cin // reduction, 4)
        self.psi = nn.Linear(cin, r)
        self.phi = nn.Linear(cin, r)
        self.expand = nn.Linear(r, cout)
        self.transform = nn.Linear(cin, cout)
        self.A = nn.Parameter(torch.zeros(num_nodes, num_nodes))
        self.alpha = nn.Parameter(torch.tensor(0.0))
        nn.init.uniform_(self.A, -1e-3, 1e-3)
        if num_nodes == 30:
            # the skeleton graph: start from the bone tree, as CTR-GCN does on its
            # native data, rather than from nothing
            with torch.no_grad():
                self.A += skeleton_adjacency("cpu").float() / 4

    def forward(self, x, mask, A_data=None):
        """x [G, N, cin], mask [G, N] bool, A_data optional [G, N, N] bool."""
        G, N, _ = x.shape
        # channel-wise refinement from pairwise differences of reduced features
        d = self.psi(x).unsqueeze(2) - self.phi(x).unsqueeze(1)      # [G, N, N, r]
        M = self.expand(torch.tanh(d))                               # [G, N, N, cout]
        A = self.A.unsqueeze(0)
        if A_data is not None:
            A = A + A_data.float()
        Ac = A.unsqueeze(-1) + self.alpha * M                        # [G, N, N, cout]
        Ac = Ac * mask[:, None, :, None]                             # absent neighbours contribute nothing
        z = self.transform(x)                                        # [G, N, cout]
        out = torch.einsum("gijc,gjc->gic", Ac, z)
        return out * mask[..., None]


class _MSTCN(nn.Module):
    """Multi-scale temporal branch: two dilated convs, a max-pool path and a 1x1."""

    def __init__(self, c, dilations=(1, 2), k=5, dropout=0.1):
        super().__init__()
        b = max(c // 4, 8)
        self.branches = nn.ModuleList()
        for dl in dilations:
            self.branches.append(nn.Sequential(
                nn.Conv1d(c, b, 1), nn.BatchNorm1d(b), nn.GELU(),
                nn.Conv1d(b, b, k, padding=dl * (k // 2), dilation=dl), nn.BatchNorm1d(b)))
        self.branches.append(nn.Sequential(
            nn.Conv1d(c, b, 1), nn.BatchNorm1d(b), nn.GELU(),
            nn.MaxPool1d(3, stride=1, padding=1), nn.BatchNorm1d(b)))
        self.branches.append(nn.Sequential(nn.Conv1d(c, b, 1), nn.BatchNorm1d(b)))
        self.fuse = nn.Conv1d(b * len(self.branches), c, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        """x [B*N, c, L]."""
        y = torch.cat([br(x) for br in self.branches], 1)
        return self.drop(self.fuse(y))


class _CTRBlock(nn.Module):
    def __init__(self, c, num_nodes, dropout=0.1):
        super().__init__()
        self.gcn = _CTRGC(c, c, num_nodes)
        self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.tcn = _MSTCN(c, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, A_data):
        B, L, N, c = x.shape
        y = self.n1(x).reshape(B * L, N, c)
        g = self.gcn(y, mask.reshape(B * L, N),
                     None if A_data is None else A_data)
        x = x + self.drop(g.reshape(B, L, N, c))
        y = self.n2(x).permute(0, 2, 3, 1).reshape(B * N, c, L)
        x = x + self.tcn(y).reshape(B, N, c, L).permute(0, 3, 1, 2)
        return x * mask[..., None]


class B5_CTRGCN(nn.Module):
    """CTR-GCN adapted to player graphs: channel-wise topology plus multi-scale time."""

    def __init__(self, num_nodes, num_feats, hidden=64, blocks=3, dropout=0.1,
                 edge_type="none", k=8, radius=None, num_out=1):
        super().__init__()
        self.embed = nn.Linear(num_feats, hidden)
        self.node_type = nn.Embedding(2, hidden)
        self.blocks = nn.ModuleList([_CTRBlock(hidden, num_nodes, dropout) for _ in range(blocks)])
        self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, num_out))
        self.edge_type, self.k, self.radius = edge_type, k, radius

    def forward(self, x, mask, raw=None):
        B, L, N, _ = x.shape
        A_data = None
        if self.edge_type != "none":
            A_data = build_adjacency(raw.reshape(B * L, N, -1), mask.reshape(B * L, N),
                                     self.edge_type, self.k, self.radius)
        mask = mask.clone()
        mask[..., 0] = True
        types = torch.zeros(N, dtype=torch.long, device=x.device)
        types[1:] = 1
        h = (self.embed(x) + self.node_type(types)) * mask[..., None]
        for blk in self.blocks:
            h = blk(h, mask, A_data)
        m = mask[..., None].float()
        mean = (h * m).sum(2) / m.sum(2).clamp(min=1)
        mx = h.masked_fill(~mask[..., None], -1e4).max(2).values
        return self.out(torch.cat([mean, mx], -1)).squeeze(-1)


# --------------------------------------------------------------- B6: HyperGCN
class _HyperConv(nn.Module):
    """Hypergraph convolution with learned soft hyperedges (HGNN-style).

    Nodes are assigned softly to E hyperedges, features are pooled to the
    hyperedges and scattered back:
        X' = D_v^-1 H W D_e^-1 H^T X Theta
    All eight hyperedges are free: which groups exist is learned from the
    features, nothing is hand-specified. This is strictly more
    aggregation than a pairwise graph conv, so section 9's taxonomy claim
    predicts it should underperform here.
    """

    def __init__(self, cin, cout, num_nodes, num_edges=8):
        super().__init__()
        self.assign = nn.Linear(cin, num_edges)
        self.edge_w = nn.Parameter(torch.ones(num_edges))
        self.theta = nn.Linear(cin, cout)
        self.num_edges = num_edges

    def forward(self, x, mask):
        """x [G, N, cin], mask [G, N] bool."""
        H = torch.softmax(self.assign(x), -1) * mask[..., None]      # [G, N, E]
        z = self.theta(x) * mask[..., None]                          # [G, N, cout]
        de = H.sum(1).clamp(min=1e-4)                                # [G, E]
        e = torch.einsum("gne,gnc->gec", H, z) / de[..., None]       # hyperedge features
        e = e * self.edge_w[None, :, None]
        dv = H.sum(-1).clamp(min=1e-4)                               # [G, N]
        out = torch.einsum("gne,gec->gnc", H, e) / dv[..., None]
        return out * mask[..., None]


class _HyperBlock(nn.Module):
    def __init__(self, c, num_nodes, num_edges=8, dropout=0.1, k=5):
        super().__init__()
        self.conv = _HyperConv(c, c, num_nodes, num_edges)
        self.n1, self.n2, self.n3 = nn.LayerNorm(c), nn.LayerNorm(c), nn.LayerNorm(c)
        self.t1 = nn.Conv1d(c, c, k, padding=k // 2)
        self.t2 = nn.Conv1d(c, c, k, padding=k // 2)
        self.ff = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        B, L, N, c = x.shape
        y = self.n1(x).reshape(B * L, N, c)
        x = x + self.drop(self.conv(y, mask.reshape(B * L, N)).reshape(B, L, N, c))
        y = self.n2(x).permute(0, 2, 3, 1).reshape(B * N, c, L)
        x = x + self.drop(self.t2(F.gelu(self.t1(y))).reshape(B, N, c, L).permute(0, 3, 1, 2))
        x = x + self.drop(self.ff(self.n3(x)))
        return x * mask[..., None]


class B6_HyperGCN(nn.Module):
    """Hypergraph network over the player set, with node-wise temporal convolution."""

    def __init__(self, num_nodes, num_feats, hidden=64, blocks=3, num_edges=8, dropout=0.1,
                 edge_type="none", k=8, radius=None, num_out=1):
        super().__init__()
        self.embed = nn.Linear(num_feats, hidden)
        self.node_type = nn.Embedding(2, hidden)
        self.blocks = nn.ModuleList([_HyperBlock(hidden, num_nodes, num_edges, dropout)
                                     for _ in range(blocks)])
        self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, num_out))

    def forward(self, x, mask, raw=None):
        B, L, N, _ = x.shape
        mask = mask.clone()
        mask[..., 0] = True
        types = torch.zeros(N, dtype=torch.long, device=x.device)
        types[1:] = 1
        h = (self.embed(x) + self.node_type(types)) * mask[..., None]
        for blk in self.blocks:
            h = blk(h, mask)
        m = mask[..., None].float()
        mean = (h * m).sum(2) / m.sum(2).clamp(min=1)
        mx = h.masked_fill(~mask[..., None], -1e4).max(2).values
        return self.out(torch.cat([mean, mx], -1)).squeeze(-1)


MODELS["b5"] = B5_CTRGCN
MODELS["b6"] = B6_HyperGCN


# ----------------------------------------------- B7: attention-selected skeleton
class B7_SelectSkel(nn.Module):
    """Learn which player's skeleton to read, then read it with CTR-GC.

    The IIP-Transformer analogy: players are the coarse "parts", joints the fine
    intra-part structure. Input holds the K nearest players as K blocks of 30
    nodes. A per-frame self-attention over the K candidates' nose-node features
    (position, velocity, ball offset and distance, team) scores each candidate;
    scores are smoothed along time, and a straight-through Gumbel-softmax picks
    ONE skeleton per frame while letting gradient reach the selector. At eval the
    pick is the argmax. The chosen 30-node skeleton then goes through B5's body.

    The hard pick keeps the skeleton physically meaningful: a soft blend of two
    different people's joints is not a body.
    """

    def __init__(self, num_nodes, num_feats, hidden=64, blocks=3, dropout=0.1,
                 edge_type="skeleton", k=8, radius=None, tau=1.0, block_nodes=30, num_out=1):
        super().__init__()
        assert num_nodes % block_nodes == 0, "input must be K blocks of 30 skeleton nodes"
        self.K, self.NB = num_nodes // block_nodes, block_nodes
        self.tau = tau
        # selector over candidates
        self.sel_embed = nn.Linear(num_feats, hidden)
        self.sel_attn = nn.MultiheadAttention(hidden, 4, dropout=dropout, batch_first=True)
        self.sel_norm = nn.LayerNorm(hidden)
        self.sel_score = nn.Linear(hidden, 1)
        self.sel_smooth = nn.Conv1d(1, 1, 5, padding=2)
        # skeleton body, as in B5
        self.embed = nn.Linear(num_feats, hidden)
        self.node_type = nn.Embedding(2, hidden)
        self.blocks = nn.ModuleList([_CTRBlock(hidden, block_nodes, dropout) for _ in range(blocks)])
        self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, num_out))
        self.edge_type, self.k, self.radius = edge_type, k, radius
        self.last_sel = None

    def select(self, x, mask):
        """x [B, L, K, NB, F] -> one-hot weights [B, L, K]."""
        B, L, K, NB, Fd = x.shape
        nose = x[:, :, :, 1, :]                                 # [B, L, K, F]
        present = mask[:, :, :, 1]                              # [B, L, K]
        h = self.sel_embed(nose).reshape(B * L, K, -1)
        pad = ~present.reshape(B * L, K)
        pad = pad & ~pad.all(1, keepdim=True)                   # never mask every key
        a, _ = self.sel_attn(h, h, h, key_padding_mask=pad, need_weights=False)
        s = self.sel_score(self.sel_norm(h + a)).reshape(B, L, K)
        s = s.permute(0, 2, 1).reshape(B * K, 1, L)
        s = self.sel_smooth(s).reshape(B, K, L).permute(0, 2, 1)   # temporal smoothing
        s = s.masked_fill(~present, -1e4)
        if self.training:
            w = F.gumbel_softmax(s, tau=self.tau, hard=True, dim=-1)
        else:
            w = F.one_hot(s.argmax(-1), K).float()
        return w

    def forward(self, x, mask, raw=None):
        B, L, N, Fd = x.shape
        K, NB = self.K, self.NB
        xk = x.reshape(B, L, K, NB, Fd)
        mk = mask.reshape(B, L, K, NB)
        rk = raw.reshape(B, L, K, NB, -1)
        w = self.select(xk, mk)                                 # [B, L, K], one-hot
        self.last_sel = w.detach()
        xs = torch.einsum("blk,blknf->blnf", w, xk)             # chosen skeleton [B, L, NB, F]
        rs = torch.einsum("blk,blknf->blnf", w, rk)
        ms = torch.einsum("blk,blkn->bln", w, mk.float()) > 0.5
        ms[..., 0] = True
        A_data = build_adjacency(rs.reshape(B * L, NB, -1), ms.reshape(B * L, NB),
                                 self.edge_type, self.k, self.radius) if self.edge_type != "none" else None
        types = torch.zeros(NB, dtype=torch.long, device=x.device); types[1:] = 1
        h = (self.embed(xs) + self.node_type(types)) * ms[..., None]
        for blk in self.blocks:
            h = blk(h, ms, A_data)
        m = ms[..., None].float()
        mean = (h * m).sum(2) / m.sum(2).clamp(min=1)
        mx = h.masked_fill(~ms[..., None], -1e4).max(2).values
        return self.out(torch.cat([mean, mx], -1)).squeeze(-1)


MODELS["b7"] = B7_SelectSkel


# --------------------------------------------- B8: Adaptive Hyper-GCN (ICCV 2025)
class _AdaptiveHyperConv(nn.Module):
    """Adaptive non-uniform hypergraph convolution with virtual hyper-joints.

    After arXiv 2411.14796. Per frame: embed joints with Phi, take pairwise
    distances in that space, keep each joint's k nearest, and turn them into a
    soft incidence matrix with a softmax restricted to that set, so every joint
    defines one hyperedge of variable membership (non-uniform). Hyperedge weights
    W come from a small MLP on hyperedge features. Propagation is
        H_hat = D_v^-1 H W D_e^-1 H^T
    fused per head with the physical topology A_hat as (A_hat + alpha * H_hat),
    alpha learned. V_h learnable virtual hyper-joints are appended to the real
    joints and connected to all of them; a divergence loss on their cosine
    similarity keeps them distinct.
    """

    def __init__(self, c, num_real, A_phys, heads=4, k_nn=8, v_h=3, c_h=16):
        super().__init__()
        self.c, self.heads, self.k_nn, self.v_h = c, heads, k_nn, v_h
        self.num_real = num_real
        N = num_real + v_h
        self.phi = nn.Linear(c, c_h)
        self.edge_w = nn.Sequential(nn.Linear(c, c // 4), nn.GELU(), nn.Linear(c // 4, 1))
        self.P = nn.Linear(c, c)                                   # per-head P_k, applied jointly
        self.alpha = nn.Parameter(torch.zeros(heads))
        A = torch.zeros(N, N)
        A[:num_real, :num_real] = A_phys.float()
        A[num_real:, :num_real] = 1.0; A[:num_real, num_real:] = 1.0   # virtual joints to every real joint
        A = A + torch.eye(N)
        A = A / A.sum(1, keepdim=True)
        self.A_phys = nn.Parameter(A.unsqueeze(0).repeat(heads, 1, 1))   # learnable per head, bone-initialised
        self.virtual = nn.Parameter(torch.randn(v_h, c) * 0.1)

    def divergence_loss(self):
        v = F.normalize(self.virtual, dim=-1)
        C = v @ v.t()
        return (F.relu(C).sum() - self.v_h) / (self.v_h * (self.v_h - 1))

    def forward(self, x, mask):
        """x [G, N_real, c], mask [G, N_real] -> [G, N_real, c]."""
        G, Nr, c = x.shape
        V = self.virtual.unsqueeze(0).expand(G, -1, -1)
        xv = torch.cat([x, V], 1)                                  # [G, N, c]
        mv = torch.cat([mask, torch.ones(G, self.v_h, dtype=torch.bool, device=x.device)], 1)
        N = Nr + self.v_h
        # adaptive non-uniform hypergraph
        e = self.phi(xv)
        m = torch.cdist(e, e)                                      # [G, N, N]
        m = m.masked_fill(~mv[:, None, :], float("inf"))
        k = min(self.k_nn, N)
        idx = m.topk(k, dim=-1, largest=False).indices
        keep = torch.zeros_like(m, dtype=torch.bool).scatter_(-1, idx, True) & mv[:, None, :]
        logits = (-m).masked_fill(~keep, -1e4)
        Hm = torch.softmax(logits, -1) * keep                      # [G, N(i: hyperedge), N(j: member)]
        Hm = Hm * mv[:, :, None]                                   # absent joints define no hyperedge
        Hi = Hm.transpose(1, 2)                                    # incidence [G, N(joint), E=N]
        ef = torch.einsum("gje,gjc->gec", Hi, xv) / Hi.sum(1).clamp(min=1e-4)[..., None]
        W = F.softplus(self.edge_w(ef)).squeeze(-1)                # [G, E]
        Dv = (Hi * W[:, None, :]).sum(-1).clamp(min=1e-4)          # [G, N]
        De = Hi.sum(1).clamp(min=1e-4)                             # [G, E]
        Hhat = (Hi * W[:, None, :] / De[:, None, :]) @ Hi.transpose(1, 2) / Dv[..., None]   # [G, N, N]
        # multi-head fusion with the physical topology
        z = self.P(xv).reshape(G, N, self.heads, c // self.heads)
        out = []
        for h in range(self.heads):
            Ah = self.A_phys[h].unsqueeze(0) + self.alpha[h] * Hhat
            out.append(torch.einsum("gij,gjc->gic", Ah, z[:, :, h]))
        out = torch.cat(out, -1)[:, :Nr]                           # drop virtual joints
        return out * mask[..., None]


class _AdaptiveHyperBlock(nn.Module):
    def __init__(self, c, num_real, A_phys, dropout=0.1):
        super().__init__()
        self.conv = _AdaptiveHyperConv(c, num_real, A_phys)
        self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.tcn = _MSTCN(c, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        B, L, N, c = x.shape
        y = self.n1(x).reshape(B * L, N, c)
        x = x + self.drop(self.conv(y, mask.reshape(B * L, N)).reshape(B, L, N, c))
        y = self.n2(x).permute(0, 2, 3, 1).reshape(B * N, c, L)
        x = x + self.tcn(y).reshape(B, N, c, L).permute(0, 3, 1, 2)
        return x * mask[..., None]


class B8_AdaptiveHyperGCN(nn.Module):
    """Adaptive Hyper-GCN with virtual connections over the nearest player's skeleton."""

    def __init__(self, num_nodes, num_feats, hidden=64, blocks=3, dropout=0.1,
                 edge_type="skeleton", k=8, radius=None, num_out=1):
        super().__init__()
        A_phys = skeleton_adjacency("cpu") if num_nodes == 30 else torch.ones(num_nodes, num_nodes, dtype=torch.bool)
        self.embed = nn.Linear(num_feats, hidden)
        self.node_type = nn.Embedding(2, hidden)
        self.blocks = nn.ModuleList([_AdaptiveHyperBlock(hidden, num_nodes, A_phys, dropout) for _ in range(blocks)])
        self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, num_out))

    def aux_loss(self):
        return sum(b.conv.divergence_loss() for b in self.blocks) / len(self.blocks)

    def forward(self, x, mask, raw=None):
        B, L, N, _ = x.shape
        mask = mask.clone(); mask[..., 0] = True
        types = torch.zeros(N, dtype=torch.long, device=x.device); types[1:] = 1
        h = (self.embed(x) + self.node_type(types)) * mask[..., None]
        for blk in self.blocks:
            h = blk(h, mask)
        m = mask[..., None].float()
        mean = (h * m).sum(2) / m.sum(2).clamp(min=1)
        mx = h.masked_fill(~mask[..., None], -1e4).max(2).values
        return self.out(torch.cat([mean, mx], -1)).squeeze(-1)


MODELS["b8"] = B8_AdaptiveHyperGCN


# ------------------------------------- B9: two-level hierarchical Hyper-GCN + CTR-GCN
class B9_HierHyper(nn.Module):
    """Frame layer picks the relevant players, skeleton layer reads their bodies.

    Input is the "hier" layout: the 23-node field graph (ball + 22 players in
    proximity order) followed by K blocks of 30 skeleton nodes (ball + 29
    joints) for the K players nearest the ball, all in the field feature
    columns (extra columns zero for joints).

    Frame layer. An Adaptive Hyper-GCN (arXiv 2411.14796, same module as B8)
    runs over the 23 field nodes per frame with a multi-scale temporal branch,
    so every player node ends with an embedding that knows the whole frame and
    its recent past. In that embedding space the player nearest the ball
    defines one non-uniform hyperedge: a softmax over its k_rel nearest players
    (itself included, so it always has the largest weight). Restricted to the K
    players that have skeletons, that hyperedge gives the relevance weight of
    each candidate at frame t. The nearest player's node embedding is kept as
    frame context.

    Skeleton layer. One CTR-GCN (B5's body, bone-initialised topology) is shared
    across the K candidate skeletons, giving each candidate a per-frame body
    embedding. The candidates then exchange information over the frame-layer
    hypergraph restricted to them (hypergraph propagation among the K bodies),
    so the bodies the frame layer groups together learn together.

    Readout per frame: relevance-weighted sum of the candidate body embeddings,
    concatenated with the frame context, through an MLP to C class logits.
    Candidates are matched to field slots by position at runtime, so the two
    files need not agree on tie order.
    """

    def __init__(self, num_nodes, num_feats, hidden=64, blocks=3, frame_blocks=2, dropout=0.1,
                 edge_type="skeleton", k=8, radius=None, num_out=1, n_field=23, block_nodes=30,
                 k_rel=6, tau=1.0, use_frame=True, checkpoint=True):
        super().__init__()
        assert (num_nodes - n_field) % block_nodes == 0
        self.NF, self.NB = n_field, block_nodes
        self.K = (num_nodes - n_field) // block_nodes
        self.k_rel, self.tau, self.use_frame, self.ckpt = k_rel, tau, use_frame, checkpoint
        self.infer_groups = 2                       # smaller inference batches: K skeletons per frame
        # frame layer
        A_field = torch.ones(n_field, n_field, dtype=torch.bool)
        self.f_embed = nn.Linear(num_feats, hidden)
        self.f_type = nn.Embedding(2, hidden)
        self.f_blocks = nn.ModuleList([_AdaptiveHyperBlock(hidden, n_field, A_field, dropout)
                                       for _ in range(frame_blocks)])
        self.rel_phi = nn.Linear(hidden, 16)
        # skeleton layer
        self.s_embed = nn.Linear(num_feats, hidden)
        self.s_type = nn.Embedding(2, hidden)
        self.s_blocks = nn.ModuleList([_CTRBlock(hidden, block_nodes, dropout) for _ in range(blocks)])
        # cross-skeleton propagation over the candidates' hypergraph
        self.x_proj = nn.Linear(hidden, hidden)
        self.x_norm = nn.LayerNorm(hidden)
        self.out = nn.Sequential(nn.Linear((3 if use_frame else 2) * hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, num_out))
        self.edge_type, self.k, self.radius = edge_type, k, radius
        self.last_rel = None

    def aux_loss(self):
        return sum(b.conv.divergence_loss() for b in self.f_blocks) / len(self.f_blocks)

    def _match(self, raw_f, raw_s, mask_f, mask_s):
        """Field slot of each candidate block by nearest (x, y): [B, L, K] long."""
        xy_f = raw_f[..., 1:, :2].float()                            # [B, L, 22, 2] players
        xy_s = raw_s[:, :, :, 1, :2].float()                         # [B, L, K, 2] candidate noses
        D = torch.cdist(xy_s, xy_f)                                  # [B, L, K, 22]
        D = D.masked_fill(~mask_f[..., None, 1:], float("inf"))
        return D.argmin(-1) + 1                                      # slot index in 0..22

    def forward(self, x, mask, raw=None):
        B, L, N, Fd = x.shape
        NF, NB, K = self.NF, self.NB, self.K
        xf, mf, rf = x[:, :, :NF], mask[:, :, :NF].clone(), raw[:, :, :NF]
        xs = x[:, :, NF:].reshape(B, L, K, NB, Fd)
        ms = mask[:, :, NF:].reshape(B, L, K, NB).clone()
        rs = raw[:, :, NF:].reshape(B, L, K, NB, -1)
        mf[..., 0] = True
        ms[..., 0] = True
        cand_ok = ms[:, :, :, 1]                                     # candidate present [B, L, K]

        # ---- frame layer: Adaptive Hyper-GCN over the 23 field nodes
        types_f = torch.zeros(NF, dtype=torch.long, device=x.device); types_f[1:] = 1
        hf = (self.f_embed(xf) + self.f_type(types_f)) * mf[..., None]
        for blk in self.f_blocks:
            hf = blk(hf, mf)                                         # [B, L, NF, h]
        # the nearest player's hyperedge over players, in frame-layer embedding space
        e = self.rel_phi(hf[:, :, 1:])                               # [B, L, 22, 16]
        slot = self._match(rf, rs, mf, ms)                           # [B, L, K]
        e_c = torch.gather(e, 2, (slot - 1)[..., None].expand(-1, -1, -1, e.shape[-1]))   # [B, L, K, 16]
        e_near = e_c[:, :, :1]                                       # block 0 = nearest player
        d = _safe_dist(e_near, e)                                    # [B, L, 1, 22]
        d = d.masked_fill(~mf[:, :, None, 1:], 1e4)                  # finite: an empty frame must not give NaN
        kk = min(self.k_rel, NF - 1)
        keep = torch.zeros_like(d, dtype=torch.bool).scatter_(-1, d.topk(kk, -1, largest=False).indices, True)
        H_near = torch.softmax((-d / self.tau).masked_fill(~keep, -1e4), -1) * keep   # [B, L, 1, 22]
        w = torch.gather(H_near[:, :, 0], 2, slot - 1) * cand_ok     # [B, L, K] relevance of candidates
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-6)
        self.last_rel = w.detach()
        ctx = torch.gather(hf, 2, slot[:, :, :1, None].expand(-1, -1, -1, hf.shape[-1]))[:, :, 0]   # [B, L, h]

        # ---- skeleton layer: shared CTR-GCN over each candidate's 30-node body
        xs_ = xs.permute(0, 2, 1, 3, 4).reshape(B * K, L, NB, Fd)
        ms_ = ms.permute(0, 2, 1, 3).reshape(B * K, L, NB)
        rs_ = rs.permute(0, 2, 1, 3, 4).reshape(B * K, L, NB, -1)
        A_data = None
        if self.edge_type != "none":
            A_data = build_adjacency(rs_.reshape(B * K * L, NB, -1), ms_.reshape(B * K * L, NB),
                                     self.edge_type, self.k, self.radius)
        types_s = torch.zeros(NB, dtype=torch.long, device=x.device); types_s[1:] = 1
        hs = (self.s_embed(xs_) + self.s_type(types_s)) * ms_[..., None]
        for blk in self.s_blocks:
            if self.ckpt and self.training:
                hs = torch.utils.checkpoint.checkpoint(blk, hs, ms_, A_data, use_reentrant=False)
            else:
                hs = blk(hs, ms_, A_data)
        m_ = ms_[..., None].float()
        mean = (hs * m_).sum(2) / m_.sum(2).clamp(min=1)
        mx = hs.masked_fill(~ms_[..., None], -1e4).max(2).values
        z = torch.cat([mean, mx], -1).reshape(B, K, L, -1).permute(0, 2, 1, 3)   # [B, L, K, 2h]
        z = z * cand_ok[..., None]

        # ---- the candidates learn together: propagate over their own hypergraph
        d_c = _safe_dist(e_c, e_c).masked_fill(~cand_ok[:, :, None, :], 1e4)   # [B, L, K, K]
        H_c = torch.softmax(-d_c / self.tau, -1) * cand_ok[:, :, None, :]
        H_c = H_c * cand_ok[..., None]
        zc = z.reshape(B, L, K, 2, -1)
        agg = torch.einsum("blij,bljtc->blitc", H_c, zc)
        z = z + F.gelu(self.x_proj(self.x_norm(agg))).reshape(B, L, K, -1) * cand_ok[..., None]

        body = torch.einsum("blk,blkc->blc", w, z)                   # relevance-weighted bodies [B, L, 2h]
        feats = torch.cat([body, ctx], -1) if self.use_frame else body
        return self.out(feats).squeeze(-1)


MODELS["b9"] = B9_HierHyper


def _safe_dist(a, b):
    """Pairwise euclidean distance with a finite gradient at zero distance.

    torch.cdist's backward divides by the distance, which is NaN for identical
    points; the nearest player is compared with itself here, so that matters.
    """
    return (a.unsqueeze(-2) - b.unsqueeze(-3)).pow(2).sum(-1).add(1e-6).sqrt()
