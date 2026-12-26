
## Two extra experiments requested (2026-10-27), lower priority than the 40 baselines

**B7, attention-selected skeleton (IIP-Transformer analogy, arXiv 2110.13385).**
Players are the "parts", joints are intra-part. Data: `extract_skeleton_k.py` ->
`/ibex/user/alkhudmk/fwc2022/skel_k4/`, X[T, 4*30, 13], the 4 nearest players'
skeletons as 30-node blocks (ball duplicated per block), ordered by proximity,
plus is_home as a 13th feature. Block 0 == skel/ X plus the team column
(verified). Model: inter-player self-attention over the 4 candidates' nose-node
features -> scores -> temporal smoothing -> straight-through Gumbel-softmax
(hard pick, gradient to the selector) -> the chosen 30-node skeleton -> B5's
CTR-GC body. Argmax at eval. So the selector LEARNS which player's skeleton to
read instead of always taking the nearest.

**B8, Adaptive Hyper-GCN (ICCV 2025, arXiv 2411.14796, "virtual connections").**
Adaptive non-uniform hypergraph over the 30 joints with learnable virtual
hyper-joints connected to every real joint. Design after reading the method.
Runs on skel/ (single nearest player), same data as the baselines.

**Scheduling**: both submitted with `--nice` so the 40 baselines keep priority.
B7 needs its own download pass (~40 GB at K=4), chained `afterany` the current
skel array. Both run on the 8 readable classes (>= 700 train events); GOAL and
HIGH PASS skipped as unreadable.

**B7 implemented** (`B7_SelectSkel`, 81k params): verified the selector receives
gradient through the straight-through Gumbel pick and never selects an absent
candidate at eval. `train.py --graph skelk` reads `skel_k4/`. K=4 download:
array 54650183, niced, chained afterany the baseline skel array.

**B8 design, from the paper's method section** (arXiv 2411.14796 html): no body-part
prior. Joints embedded by Phi, pairwise Euclidean distances, k nearest per joint,
incidence via softmax restricted to that set (non-uniform hyperedges, one per
joint). W from an MLP on hyperedge features. H_hat = D_v^-1 H W D_e^-1 H^T.
Multi-head fusion (A_phys_k + alpha_k * H_hat_k) F P_k, A_phys bone-initialised
and learnable. V_h = 3 virtual hyper-joints (learned embeddings per layer)
connected to all real joints; divergence loss on their cosine similarity added
to the training loss (train.py `aux_loss` hook). MS-TC temporal from CTR-GCN.
`B8_AdaptiveHyperGCN`, runs on `skel/`.
