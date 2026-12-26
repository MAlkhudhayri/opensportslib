# Selection, not Aggregation: A Mechanism Study of Header Spotting from Skeletal Tracking

**Draft, 18 October 2026.** Mohammed Alkhudhayri, with Drishya Karki and Silvio Giancola (OpenSportsLab / KAUST).

---

## Abstract

Heading the ball is a contact event that leaves a precise signature in player tracking data, and a hand-written rule-based spotter already detects it well (69.2 tight-average mAP, 86.5% precision on a held-out match). We ask what a learned model adds, and more importantly *why*. Using 64 matches of 3-D skeletal tracking from the 2022 FIFA World Cup, we build a ladder of four models of increasing structure (a per-frame MLP, a temporal convolution, a per-frame graph network with a recurrent head, and a spatiotemporal graph network) under a single frozen evaluation protocol shared with the rule-based baseline. All four beat all seven rule variants on mAP (76.6 to 82.1 against 69.2), but we show that the improvement is **entirely attributable to ranking, not detection**: re-scoring the rule's own unchanged detections with a learned confidence raises its mAP from 69.2 to 81.1, because the rule's confidence is contact distance, which is statistically identical for true and false detections (0.19 m vs 0.20 m).

We then report two mechanisms, each measured rather than inferred. First, **message passing is counterproductive for this event class**: a header is decided by one entity among 23, and after four graph-convolution layers on a fully connected frame graph the node embeddings collapse (mean pairwise cosine 0.999), so mean-pooling reduces the influence of the contact player's node on the frame representation to 0.27%, against 12.6% with no edges. Removing all graph edges is accordingly the best, most stable and fastest configuration (82.1 ± 0.6 vs 80.2 ± 1.6), and this is not an artefact of our hand-engineered relational features: when those are withheld at training time (the condition in which message passing should earn its keep), the fully connected model loses 7.5 mAP against the edgeless model's 2.3, widening the gap rather than closing it. Second, the task admits **two largely independent discriminative signals (geometry and kinematics), and an architecture's order of operations determines which it learns**: zeroing relational features destroys the graph-plus-recurrent model (header probability 0.978 → 0.057) while leaving the spatiotemporal model nearly intact, and zeroing velocities does the reverse (0.995 → 0.243). As predicted by that result, combining the two models multiplicatively yields our best detector (84.8). We conclude that single-entity contact events call for architectures that *select* rather than *aggregate*, and we document a label-provenance problem that caps what any such study on this dataset can claim. We then lift that cap: joining an independent event feed yields 5,723 header labels across all 64 matches, on which the rule reaches 97.5% recall but under 48% precision, the best learned model leads it by **22.3 mAP** with a 95% interval from +19.8 to +25.0 while winning all ten test matches, and the no-edges margin widens from +1.9 to +4.3 (Section 7.6). Two claims made under the old labels do not survive: the flat per-frame model does not beat the rule, and temporal convolution is an information gain rather than a sample-efficiency prior. Pushing the single-entity thesis to its end, we find that a flat temporal model gains 7.4 points when 21 of the 22 players are removed from the input while per-node temporal models are indifferent to them, that the skeleton of the one remaining player matches the field graph for an attention model and, read by CTR-GCN over its bone graph, gives the best detector we measured at 86.2 ± 0.3 over three seeds, and that events defined by context rather than by one body are better served by the field graph.

---

## 1. Introduction

Action spotting in football is normally posed as a video problem. Player tracking offers an alternative: modern optical systems output 3-D joint positions for every player at 50 Hz, and for contact events the relevant physics, namely how close a body part came to the ball and what the ball did next, is directly represented in those coordinates rather than latent in pixels. Detection from tracking is also far cheaper: in our pipeline a match reduces to 260 MB of features and under a minute of GPU inference, against tens of gigabytes of video decoding.

For heading, a rule-based spotter already exists in opensportslib [Karki, 2026]. It thresholds interpretable quantities (ball-to-head distance, ball height, trajectory bend, hand and ankle positions, contact duration) and reaches 69.2 tight-average mAP with 86.5% precision on the 2022 World Cup final. This is an unusually favourable setting for a research question that is normally hard to pose: **when a competent hand-written detector already exists, what exactly does learning contribute?**

Answering with a leaderboard delta would be unpersuasive. Our test set is one match with 105 annotated headers, and a bootstrap over those headers puts every model-minus-rule difference inside a 95% interval that crosses zero (Section 7.4). We therefore target mechanism: which part of the rule a model repairs, which architectural choices can represent the available evidence, and which cannot.

**Contributions.**

1. **A faithful reproduction and a shared protocol.** We reproduce all seven rule variants exactly (Section 6.1) and evaluate every learned model through the rule's own scorer, making the comparison a difference in method rather than in measurement.
2. **A decomposition of the gain.** We show the learned advantage is ranking, not detection: re-scoring the rule's unchanged detections gives +11.9 mAP, and the rule's confidence variable is non-discriminative by construction (Section 7.2).
3. **A measured negative result on graph structure, with its mechanism.** Removing message passing improves the graph model. We attribute this to embedding collapse followed by mean-pooling, and quantify both (Section 8.1).
4. **A division-of-labour result.** Two architectures trained on identical data learn mutually exclusive evidence sets (geometry versus kinematics), and their combination outperforms both (Section 8.2). We verify independence by prediction, not post hoc.
5. **A label-provenance audit** showing that all available labels for this dataset descend from the rule being evaluated, which bounds the claims any study here can make (Section 3.3).

---

## 2. Related work

**Action spotting** evaluates temporally precise event detection with tolerance-based mean average precision; SoccerNet's tight average over 1 to 5 s tolerances is the convention we adopt, as does the baseline spotter we compare against.

**Tracking-based event models.** opensportslib provides a graph pipeline for tracking action spotting (`graph_conv_seq` plus a recurrent head) operating on per-frame graphs of 23 objects with eight features each, together with six edge-construction strategies (fully connected, kNN, radius, ball-centric variants, formation-based). We reuse its graph encoder, its edge definitions and its metric; our representation differs in using 3-D skeletal joints rather than 2-D player centroids.

**Over-smoothing** in graph convolutional networks, the convergence of node representations with depth, is well documented in the GNN literature. Our contribution is not the phenomenon but the demonstration that it is *decisive* for a single-entity event under mean-pooling readout, with a direct measurement of lost node influence.

**Rule-based and hybrid detectors.** Two-stage detection (propose, then classify) is standard in vision. We find the pattern particularly apt here, for a reason the mechanism analysis explains: the rule's proposals are good and its confidence is poor.

---

## 3. Data

### 3.1 Source

64 matches of the 2022 FIFA World Cup, published as `OpenSportsLab/FWC2022-skeleton-headers`. Per match: a ball track at 50 Hz (position, UTC timestamp, period) and a joints table with 29 3-D joints for every tracked person (about 22 players plus officials), 12.4 M rows and roughly 14 GB per match. The dataset card gives 673 GB for ball and joints together, but our own files do not reconcile with that figure: the 64 ball tracks average 184 MB each, 11.7 GB in total, and the one joints file we retained is 14.22 GB, which extrapolates to roughly 0.9 TB for joints alone. We therefore treat 673 GB as the card's figure rather than a measurement.

Data quality notes that affect any pipeline here: rows are not sorted by frame; missing coordinates use the sentinel `-1.0` rather than NaN; the ball position is invalid on a quarter to a third of frames, and the exact figure is match specific rather than a dataset constant (33.5% of the final's raw 50 Hz rows, 26.9% of its in play frames, and a 22.8 to 50.6% range across 22 sampled matches); officials appear in the joints table with `is_home = -1` and must be filtered; and two matches, 133008 and 133026, carry long recording tails spanning 13.2 and 11.2 hours of UTC, 1.18 M and 1.01 M frames at 25 fps against a normal 174k to 180k, although their in play spans are ordinary at 99 and 103 minutes, so the `half = 0` filter removes the excess.

### 3.2 Annotations

Two sources, with different provenance:

- **Human labels**, for one match only (the final, game 128083): 139 `Header` and 2 `Kickoff` events on the video clock with millisecond precision. 105 headers fall inside regular-time play windows and constitute our test set.
- **Dataset labels**, for all 64 matches: `headers_annotations.json`, 11,435 header events, carrying the metadata `"type": "predictions", "created_by": "h5_header_skeleton_recall_rule"`.

### 3.3 Label-provenance audit

The dataset labels are, by their own metadata, the output of the `skeleton_recall` rule variant. The human labels for the test match also appear to derive from rule candidates. For each of the 139 human headers we measured the gap to the nearest `skeleton_recall` detection in the same match:

| Gap (ms) | 0 to 10 | 10 to 20 | 20 to 40 | 40 to 100 | 100 to 250 | 250 to 500 | 500 to 1000 | >1000 |
|---|---|---|---|---|---|---|---|---|
| Count | 57 | 50 | 25 | 4 | 2 | 0 | 1 | 0 |

**107 of 139 agree to within one 50 Hz frame (20 ms), all 139 within 1 s, median gap 11 ms.** For uniformly random times inside the same window the corresponding rates are 0.08% and 4.7%. The human annotation file also shares the event schema of the spotter's own output, including the empty `metadata: {"note": ""}` field.

**Implication, stated plainly.** On this dataset one can measure how well a method *ranks or filters the rule's candidate set*; one cannot measure whether a method *finds headers the rule misses*, because such events are absent from both label sources. `skeleton_max_recall`'s 100% recall is therefore true by construction, within this dataset's own labels. Section 3.5 introduces a third label source that lifts the bound and Section 7.6 measures what it was hiding. Sections 7.1 to 7.5 should still be read under this bound, and it motivates our mechanism-first framing: the mechanism claims in Section 8 concern what evidence exists in the tracking signal, and are independent of whether the labels are exhaustive.

### 3.4 Representation

We reduce each match once, offline, to a per-frame node tensor and discard the raw joints:

- resample to **25 fps**; drop officials; convert the `-1.0` sentinel to missing
- per player, reduce 29 joints to a **head centre** (mean of nose, eyes and ears), hips, and wrist and ankle heights
- compute velocities by differencing **within each player's own track** (before any re-ordering)
- append ball-relative quantities: offset `rel_x/y/z`, head-to-ball distance, nearest-wrist-to-ball distance
- place the ball in slot 0 and **sort players by head-to-ball distance** into slots 1 to 22, zero-padding absent nodes with a `valid` flag

The result is `X ∈ R^{T × 23 × 21}` per match (float16), 230 MB on average against 14 GB of raw joints; 14.7 GB for all 64 matches, which fits in memory during training. Keys (`frame`, UTC `t_ms`) are retained so any prediction traces back to the source row.

Two choices deserve comment. **Proximity sorting** gives a canonical slot semantics ("slot 1 is the player nearest the ball"), which is what makes a flattened, permutation-sensitive model viable at all. **Relational features** hand every model the quantities the rule uses, so comparisons concern how methods combine evidence rather than what they can see; Section 8.1 notes that this choice also confounds the graph ablation, and Section 10 describes the experiment that isolates it.

---

### 3.5 A third label source: the PFF event feed

The circularity in Section 3.3 is a property of the two label sources shipped with the tracking data, not of the matches themselves. The same 64 games are annotated independently in the PFF event feed, from which this tracking dataset is itself derived, and which labels a header as a possession event played with the head: a pass, a shot or a clearance with `bodyType == "HE"`. That definition is made on the event stream and never consults the skeleton rule, so it gives a label source the rule cannot have contaminated.

Joining the two needs a game id crosswalk and a clock bridge. The feed numbers its matches 3812 to 3859 and 10502 to 10517 while the tracking data uses 128068 to 128084 and 132995 to 133041, and its event times are relative to the broadcast video while ours are UTC. One offset per match does not hold, because the video clock runs through half time while the match clock stops, so we fit an offset per period from the modal difference between the two event sets. The result is a one to one mapping of all 64 matches with no collisions, which is itself evidence the mapping is right. Contrary to the dataset documentation, all 64 feed matches are World Cup fixtures: the 16 numbered 10502 to 10517 are the knockout rounds, not unrelated games.

Two properties of the join matter for what follows. The feed stamps the possession event, which precedes the contact that the rule and the human annotator mark, by a median of 167 ms with a standard deviation of 61 ms against the final's human labels. We correct the constant and leave the 61 ms, which is under two frames at 25 fps and well inside the metric's tolerances. And on the one match with human annotations the feed agrees with them on 93% to 100% of events per period, which cross-validates both the crosswalk and the feed's own quality.

The feed also carries nine further action classes, from 57,516 passes down to 89 high passes, which Section 10 lists as the natural extension. Here we use only its 5,723 `HEADER` events, 89.4 per match on average, against the 139 human labels available for a single match. Two limits are worth stating. PFF is a commercial feed, not ground truth marked for this task, and its own error rate is unaudited. And its single-label resolution ranks `HEADER` below tackles, throw-ins, free kicks and goals, so a headed goal is labelled `GOAL` and 4,963 labels were resolved away corpus-wide; the precision figures we report against it are therefore lower bounds.

## 4. Task formulation

Frame-level binary classification, decoded into events.

| Component | Choice |
|---|---|
| Prediction unit | one frame at 25 fps (40 ms) |
| Training target | positive within **±2 frames (±80 ms)** of an annotated header; out-of-play frames (`half = 0`) excluded |
| Decoding | per-frame probability → greedy peak picking with ±0.5 s suppression → events with confidence |
| Classes | one (`Header`); kickoff and final whistle only define scoring windows |

---

## 5. Evaluation protocol

**Frozen before any model was trained.** Learned models emit the same OSL v2 JSON as the rules and are scored by the baseline's own `GroundTruth` + `evaluate` routines, which call `delta_curve` from `opensportslib/metrics/localization_metric.py`. UTC is mapped to the video clock via the annotation's `UTC_time_start`; both sides are restricted to play windows (kickoff to the last tracked ball sample of each period, plus 60 s); bins are 20 ms.

**Metrics.** Tight-average mAP (the mean of mAP at 1, 2, 3, 4 and 5 s tolerances) is the headline, matching the baseline's own reporting. We also report recall and precision at 1 s, and, new in this work, **precision at matched recall**, because thresholds chosen on rule-derived validation labels are not comparable across method families (Section 7.3).

**Protocols.**

| | Main | Human-only | PFF |
|---|---|---|---|
| Train | 56 matches, rule pseudo-labels | the final's period 1 (48 headers, human) | 44 matches, 3,986 headers |
| Validation | 7 matches (every 10th id), pseudo-labels | none | 9 matches, 870 headers |
| Test | the final, **human labels**, 105 headers | the final's period 2, 57 headers | 10 matches, **867 headers** |
| Label source | the rule's own output | human annotation | the PFF event feed (Section 3.5) |
| Purpose | realistic data volume | contains no rule-derived label | labels independent of the rule |

Splits are by match and the test match never enters training. **Each protocol draws its labels from exactly one source**: we never take the union of two, because mixing the PFF feed with the rule's output would reintroduce the rule's false positives as training targets, which is the dependence the third protocol exists to remove. What the PFF protocol does merge is the feed's labels onto our tracking features, through the per-period clock alignment of Section 3.5.

The first two protocols use three seeds (0, 1, 2) per configuration and we report mean ± standard deviation; the PFF protocol is single-seed.

---

## 6. Methods

### 6.1 B0: the rule-based baseline

Seven variants in two families. The *distance* family thresholds ball-to-head-joint distance, optionally requiring a trajectory bend or speed change; the *skeleton* family adds checks on ball height, trajectory, hand clearance, facing direction, ankle height and contact dwell. Confidence is `1 − distance/threshold` in both families; every other check is a hard gate.

We ran the shipped configurations unmodified apart from data paths, and verified that running the YAML directly reproduces the scoring pipeline's output event-for-event (147 and 200 events respectively). All seven variants reproduce the published numbers to two decimals.

### 6.2 The learned ladder

Each rung adds exactly one capability; features, clip length (64 frames), sampling, loss, optimiser, iteration count, seeds, decoding and evaluator are held constant.

| | Adds | Architecture | Params |
|---|---|---|---|
| **B1** | nothing (control) | flatten 23×21 → MLP 483→512→256→1, applied per frame | 380k |
| **B2** | temporal context | flatten → embed 256 → 4 residual Conv1d blocks (k=3, dilations 1-2-4-8; ±15 frames) → logit | 914k |
| **B3** | graph structure | per-frame graph → **opensportslib `GraphEncoder`** (4 × GraphConv(64), mean-pool) → 2-layer bidirectional GRU → logit | 159k |
| **B4** | joint space-time | 3 × [masked multi-head attention across nodes → per-node Conv1d(k=5) ×2 → FFN] → masked mean **and max** pool → MLP | 234k |

B3 instantiates the library's own design (`graph_conv_seq` + GRU head). Edges follow the library's definitions (`full`, `knn`, `distance`, `ball_knn`, `ball_distance`, `none`), which we re-implemented as batched GPU tensor operations because the reference per-frame Python loops cannot serve 4,096 graphs per batch. B4 is ours; its distinguishing choices are attention (selection) over summation and max-pooling alongside mean. Two further rungs test the taxonomy claim of Section 9 directly rather than by analogy. **B5** adapts CTR-GCN to player graphs: it learns a shared topology over the proximity-sorted slots and refines it per channel from pairwise differences of two reduced projections, then applies a multi-scale temporal branch of two dilated convolutions, a max-pool path and a 1x1; at 63k parameters it is the smallest model here. **B6** is a hypergraph network: nodes are softly assigned to eight hyperedges, features pool to the hyperedges and scatter back, with the same per-node temporal convolution B4 uses, at 198k parameters. B5 is a more selective aggregator and B6 a more aggregative one, so Section 9 predicts B5 above a plain graph convolution above B6. Two further models apply to the skeleton graph of Section 7.7. **B7** learns which player's skeleton to read: a per-frame self-attention over the four nearest players scores each candidate, and a straight-through Gumbel-softmax picks one, so the choice is hard but the selector is trained end to end, after the part-level selection of IIP-Transformer [arXiv 2110.13385]. **B8** is an Adaptive Hyper-GCN [arXiv 2411.14796]: joints are embedded, each joint's k nearest in that space form a soft hyperedge, propagation is D_v⁻¹ H W D_e⁻¹ Hᵀ fused per head with the bone topology, and three learnable virtual hyper-joints connect to every real joint under a divergence loss.

### 6.3 Training

Headers occupy under 0.05% of frames. Each batch of 64 clips is sampled 40% centred on a header, 30% on **hard negatives** (ball within 1 m of a head with no header within ±1 s), 30% uniformly in play; positive frames carry loss weight 5. AdamW, one-cycle schedule, 6,000 iterations, gradient clipping. Checkpoints and confidence thresholds are selected on validation matches only.

### 6.4 Two-stage detector

Stage 1 proposes candidates at near-exhaustive recall (a trained model's probability peaks at threshold 0.02, about 700 per match, or a rule's detections). Stage 2 scores each candidate with a gradient-boosted classifier over 24 per-candidate features: the shape of stage 1's probability peak (value, windowed means, width), contact geometry, ball kinematics (speed before and after, direction change, vertical acceleration), crowding, and dwell.

---

## 7. Results

### 7.1 The ladder

Main protocol; test is the final's 105 human-labelled headers.

| Method | Seeds | Tight avg | mAP@1s | Rec@1s | Prec@1s |
|---|---|---|---|---|---|
| **B3 × B4 ensemble** (geometric mean) | n/a | **84.8** | 85.3 | 100.0 | 15.3 |
| Two-stage: rule candidates + classifier | 1 | 83.1 | 83.8 | 100.0 | 61.8 |
| **B3, `edges = none`** | 3 | **82.1 ± 0.6** | 82.1 | 98.4 | 61.1 |
| Re-scored rule: `skeleton_max_recall` + learned confidence | 1 | 81.7 | 81.9 | 100.0 | 61.4 |
| B3, `ball_knn` | 3 | 81.2 ± 1.6 | n/a | 97.8 | 61.9 |
| **B3, `full`** (library default) | 3 | **80.2 ± 1.6** | 79.5 | 93.0 | 68.8 |
| **B4, `full`** | 3 | **79.4 ± 2.1** | 80.1 | **99.7** | 61.1 |
| B2 | 3 | 76.6 ± 2.1 | 75.5 | 97.5 | 63.5 |
| B1 | 3 | 76.6 ± 1.4 | 74.8 | 91.4 | 58.1 |
| **B0 `skeleton`** (best rule) | 1 | 69.2 | 70.1 | 91.4 | **86.5** |
| B0 `skeleton_recall` | 1 | 69.2 | 67.1 | 97.1 | 69.4 |
| B0 `skeleton_max_recall` | 1 | 66.2 | 65.3 | 100.0 | 61.4 |
| B0 `distance` | 1 | 59.4 | 55.3 | 95.2 | 70.4 |
| B0 `distance_angle` | 1 | 59.0 | 57.1 | 92.4 | 72.4 |
| B0 `distance_speed_angle` | 1 | 25.7 | 23.5 | 46.7 | 56.3 |
| B0 `distance_speed` | 1 | 25.1 | 23.5 | 46.7 | 55.7 |

Every learned configuration beats every rule variant on mAP, although Section 7.6 shows that this does not hold for B1 once the labels are independent of the rule. Structure helps where time does not: B1 and B2 are indistinguishable (76.6 both), which Section 7.6 also overturns, while B3 gains 3.6 points over B2 **with 5.7× fewer parameters**.

### 7.2 The gain is ranking, not detection

We replaced the confidence of each rule variant's **unchanged** detections with a learned per-frame probability, leaving the detections, their count and their timing identical:

| Candidate set | Rule confidence | Learned confidence | Δ |
|---|---|---|---|
| `skeleton` (111 detections) | 69.2 | 74.0 | +4.8 |
| `skeleton_recall` (147) | 69.2 | **81.1** | **+11.9** |
| `skeleton_max_recall` (171) | 66.2 | **81.7** | **+15.5** |

Recall and precision are by definition unchanged. False alarms among the top-ranked detections of `skeleton_recall` fall from 12 to 4 in the top 50, 23 to 10 in the top 80, and 26 to 14 in the top 100.

The cause is visible in the rule's own diagnostics, comparing its true and false detections on the test match:

| Median | True (102) | False (45) |
|---|---|---|
| **contact distance, the rule's confidence variable** | **0.19 m** | **0.20 m** |
| trajectory direction change | 107° | 54° |
| ball speed change | 17.5 m/s | 8.3 m/s |
| dwell (frames ball remains near a head) | 3 | 6 |
| learned model's score | 0.995 | 0.68 |

The rule ranks by the single quantity that does not separate its own classes, while the quantities that do separate them are consumed as hard gates and discarded. This is a specific, repairable design flaw rather than a general deficiency of hand-written rules.

### 7.3 Operating-point comparison

Thresholds selected on rule-derived validation labels are not comparable across families, so at its own threshold a learned model appears less precise than the strict rule. Comparing at **matched recall**, with identical matching code for all rows, reverses that reading:

| Method | P @80% recall | @91.4% | @95% | Max recall |
|---|---|---|---|---|
| **B4 `full`** | **90.4** | **85.0** | **76.6** | 100% |
| **B3 `none`** | 89.1 | 80.8 | 71.1 | 100% |
| B0 `skeleton` | 84.8 | unreachable | n/a | 89.5% |
| B2 | 84.3 | 78.0 | 70.2 | 100% |
| B3 `full` | 82.6 | 63.0 | 45.0 | 100% |
| B1 | 77.6 | 56.0 | 42.3 | 100% |
| B0 `skeleton_recall` | 73.7 | 74.4 | 74.1 | 96.2% |
| B0 `skeleton_max_recall` | 71.2 | 70.6 | 70.4 | 99.0% |

The two graph models dominate every rule at every attainable recall; the flat models do not.

### 7.4 Uncertainty

A bootstrap over the 105 test headers (B = 200), scoring each resample with the frozen evaluator:

| Comparison | Mean Δ | 95% CI | P(better) |
|---|---|---|---|
| B3 − B0 `skeleton` | +5.1 | [−2.5, +12.1] | 90% |
| B4 − B0 | +3.2 | [−3.9, +9.7] | 82% |
| B2 − B0 | +2.8 | [−3.4, +10.5] | 78% |
| B1 − B0 | +2.6 | [−5.4, +11.2] | 72% |

**No model-versus-rule difference is significant on a single match.** The direction is consistent across all seeds, models and protocols; the magnitude is not established. We report this prominently because it is the principal reason our conclusions are framed mechanistically. Section 7.6 supersedes this subsection, on a test set eight times larger and labels independent of the rule. The limitation was one of statistical power and of label provenance, not of the effect.

Seed variance also cautions against single-seed ablations: `ball_knn` scores 82.5 on seed 0 but 81.2 ± 1.6 over three seeds, and `edges = none` 81.6 on seed 0 but 82.1 ± 0.6 over three.

### 7.5 Low-label regime

Human-only protocol (train on the final's period 1, 48 headers; test on period 2, 57 headers):

| Method | Tight avg |
|---|---|
| B0 `skeleton_recall` | **72.3** |
| B0 `skeleton` | 71.3 |
| B2 | 63.0 ± 2.0 |
| B4 | 57.8 ± 1.8 |
| B3 | 50.7 ± 7.8 |
| B1 | 47.7 ± 1.7 |

With 48 training events no learned model beats the rules, and the ordering inverts: architectures carrying temporal priors (B2, B4) lead those without (B1, B3). Temporal convolution is worth about +15 mAP here and 0 at full data, identifying it as a sample-efficiency prior rather than an information gain. A stage-2 classifier trained on human labels alone likewise fails (81.5 vs 84.3 for stage 1 alone), with candidate-level AP 0.997 on train against 0.815 on test: 55 positive candidates cannot support 24 features.

---

### 7.6 Independent labels: the PFF protocol

Sections 7.1 to 7.5 are measured against labels that descend from the rule being evaluated, which Section 3.3 shows caps what they can establish. We therefore repeat the comparison against the PFF event feed, which labels a header as a possession event played with the head and is independent of the skeleton rule. Section 3.5 describes the join. The protocol trains on 44 matches and 3,986 headers, validates on 9 matches and 870, and tests on 10 matches and 867, so the test set is eight times the size of the one used above. The labels are PFF alone, never a union with the rule's output (Section 5); the human annotations enter only as the timing calibration of Section 3.5. One match is consequently unused here: the final, game 128083, falls in the feed's own train split, and we hold it out so that the results of Sections 7.1 to 7.5 keep an untouched point of comparison, which is why there are 44 training matches rather than 45. Task, decoding and metric are unchanged, so absolute scores are not comparable with the tables above but the gap to B0 is.

The rule's own behaviour is the first thing independent labels settle. On the test split `skeleton_recall` reaches 97.5% recall and 47.6% precision, for a tight average mAP of 61.0 ± 4.4 across the 10 matches. Recall transfers almost exactly from the single human-labelled match, 97.1%, while precision falls from 69.4% to 47.6%. Section 3.3's warning that `max_recall`'s 100% recall is true by construction is therefore a methodological hole rather than a fatal one: against labels it never saw, the candidate set still covers almost every header. What the rule lacks is precision, which is the claim Section 7.2 makes from one match and this confirms on sixty-four.

The ladder, retrained on PFF labels at seed 0 and compared at the operating point chosen on the validation matches, where every model emits between 900 and 1,030 detections against the rule's 1,774:

| Method | Params | Tight avg | sd | R@1s | P@1s |
|---|---|---|---|---|---|
| B0 `skeleton_recall` | n/a | 61.0 | 4.4 | 97.5 | 47.6 |
| B1 MLP | 380k | 61.9 | 6.0 | 71.9 | 68.9 |
| B2 temporal conv | 914k | 73.4 | 7.8 | 87.7 | 76.0 |
| B3 GCN, `edges = full` | 159k | 75.3 | 7.1 | 86.4 | 76.2 |
| B3 GCN, `edges = none` | 159k | 79.6 | 6.1 | 89.2 | 75.0 |
| B5 CTR-GCN | **63k** | 82.1 | **3.9** | 90.8 | **87.7** |
| B6 HyperGCN | 198k | 82.1 | 5.7 | 91.8 | 86.3 |
| **B4 spatiotemporal** | 234k | **83.4** | 4.9 | 93.4 | 86.8 |

Three results differ from the rule-label protocol, and each is a correction rather than a refinement.

First, B1 and B2 are no longer indistinguishable. An 11.5 point gap at the operating point, 73.4 against 61.9, replaces the dead heat at 76.6 reported in Section 7.1. The explanation is mechanical: the rule is a per-frame geometric test, so a model trained to reproduce it gains nothing from temporal context, while a real header carries a temporal signature. Section 9's reading of temporal convolution as a sample-efficiency prior rather than an information gain was an artefact of the labels.

Second, B1 does not beat the rule. Its advantage is +0.9 with a 95% interval from −2.9 to +4.8, and it wins 6 of the 10 matches. The claim in Section 7.1 that every learned configuration beats every rule variant does not survive independent labels. What beats the rule is temporal context, from B2 onward, not learning as such.

Third, B3 and B4 exchange places. B4 leads at 83.4 against B3's 79.6, reversing the 82.1 against 79.4 of Section 7.1, and it is the only configuration to win every match. Its margin is in precision as much as recall: 86.8% at 93.4% recall, against 75.0% at 89.2% for B3 with edges off.

The uncertainty Section 7.4 reports as the principal limitation of this work is resolved. Paired per-match differences against B0, over 20,000 bootstrap resamples of the 10 matches:

| Comparison | Mean Δ | 95% CI | P(better) | Matches won |
|---|---|---|---|---|
| B1 − B0 | +0.9 | −2.9 to +4.8 | 66% | 6 of 10 |
| B2 − B0 | +12.3 | +7.9 to +16.6 | 100% | 9 of 10 |
| B3 `full` − B0 | +14.3 | +10.5 to +18.4 | 100% | 10 of 10 |
| B3 `none` − B0 | +18.5 | +15.6 to +21.7 | 100% | 10 of 10 |
| B5 − B0 | +21.1 | +18.9 to +23.4 | 100% | 10 of 10 |
| B6 − B0 | +21.1 | +18.0 to +24.2 | 100% | 10 of 10 |
| **B4 − B0** | **+22.3** | +19.8 to +25.0 | 100% | **10 of 10** |

Every comparison from B2 upward excludes zero by a wide margin, and the best model is +22.3, four times the +5.1 that Section 7.4 could report only as directionally consistent. The earlier measurement was suppressing the effect, because the models were graded on imitating a rule they had been trained to imitate while the rule was credited with defining its own candidate set.

The mechanism claim of Section 8.1 survives the change of labels and strengthens. Removing message passing is worth +4.3 at the operating point, 79.6 against 75.3, where the rule-label protocol gave +1.9, and the edgeless model still trains in a third of the time, 62 minutes against 179.

**The spatial operator barely matters; the temporal design does.** B4, B5 and B6 use three very different spatial operators, masked attention over nodes, channel-wise topology refinement, and pooling through learned hyperedges, and they land within 1.3 points of each other (83.4, 82.1, 82.1), which is inside seed noise. All three share a per-node temporal convolution. B3, whose spatial operator is the simplest of the four but which pools nodes *before* its recurrent head, sits 2.5 points below the group even with edges removed. And the step that bought the most, 11.5 points, was simply giving a flat model temporal context at all (B1 to B2). The ordering of this ladder is therefore explained by how much temporal structure survives to the readout, not by which graph operator is used. Section 9 revisits the taxonomy claim in that light.

B5 deserves a separate note on cost. It reaches the group's score with **63k parameters**, 3.7 times fewer than B4, the best precision of any configuration (87.7%) and the smallest spread across matches (±3.9), and it had the highest validation AP of all seven runs (0.9245). It is also by far the slowest to train, 501 minutes against B4's 193, because its channel-wise topology materialises a tensor of shape [B·L, N, N, C].

Two caveats. Every row is a single seed, so differences under about two points are not interpretable; the +4.3 edge gap and the +22.3 best-model gap are. And only `skeleton_recall` could be rescored, because the other six variants need the joints tables the feature extraction deletes.

### 7.7 Reducing the input: one player, one body

The single-entity thesis of Section 8 makes a prediction the ladder had not tested: if a header is decided by one player, a model should not need the other 21. Three experiments test it, each on PFF labels at seed 0.

**Nearest player only.** We kept the ball and the player nearest it, two nodes, and retrained.

| model | 23 slots | ball + nearest | Δ |
|---|---|---|---|
| B2 | 73.4 | **80.8** | +7.4 |
| B4 | 83.4 | **84.4** | +1.0 |
| B5 | 82.1 | **84.2** | +2.1 |
| B6 | 82.1 | **84.1** | +2.0 |

B2 with five slots scores 77.7, between its two and 23 slot results, so degradation is monotone in player count. **The flat temporal model improves by 7.4 points when 21 of 22 players are removed**, far outside any seed spread. The per-node temporal models are indifferent: over three seeds B4 scores 84.3 ± 0.7 on 23 nodes and 84.9 ± 0.5 on two, a tie, and B4, B5 and B6 converge on two nodes as they must when a spatial operator has two nodes to act on. So the other players are noise that a flattened model cannot ignore and a per-node model can. The 3.6 points between B2 and B4 on two nodes is per-node temporal processing and max readout with nothing else left to credit.

**Identity-consistent slots.** Slots are re-sorted by proximity every frame, so a slot keeps the same player on the next frame 97.6% of the time at slot 1 and 91.3% at slot 22, measured over all 64 matches after re-extracting player ids. Holding each player in one slot for the whole clip, assigned by proximity at the clip's middle, gives B4 +1.0 (83.4 to 84.4, inside noise, with lower spread) and B3 with no edges −5.2 (79.6 to 74.4). B3 has no per-node temporal processing, so identity gives it nothing and removes the per-frame meaning of slot 1 as the player nearest the ball now. Limitation 4 was real but cost B4 at most a point.

**The skeleton of the nearest player.** Having found that one player suffices, we gave the models the one thing none had seen: that player's body. Each frame becomes a 30-node graph, the ball plus the 29 tracked joints of the player nearest it, with 12 features per node (position, velocity along the player's own track, offset and distance to the ball, flags) and fixed edges, the 28-bone kinematic tree plus the ball linked to nose, wrists and ankles. This is the setting CTR-GCN was designed for. B3 passes messages along the bones, B4 attends across them, B5 seeds its learned topology from them, and B8 is an Adaptive Hyper-GCN [arXiv 2411.14796] over the joints with three learnable virtual hyper-joints. Tight average mAP, with mAP at 1 s in parentheses for headers:

| class | train events | B3 | B4 | B5 CTR-GCN | B6 | B8 AH-GCN | best field model |
|---|---|---|---|---|---|---|---|
| **HEADER** | 3,986 | 82.3 (81.8) | 84.2 (84.8) | **86.6 (86.4)** | 84.9 (85.1) | 85.1 (85.0) | 84.4 |
| SHOT | 720 | 49.5 | **60.3** | 53.2 | 57.0 | 48.5 | 55.9 |
| PASS | 40,745 | 83.2 | 81.6 | 81.4 | 81.7 | 80.9 | **83.8** |
| THROW IN | 1,834 | 69.3 | 71.7 | 75.1 | 70.2 | 75.4 | **77.6** |
| CROSS | 1,514 | 62.8 | 36.2 | 61.9 | 58.7 | 57.4 | **69.8** |
| OUT | 4,184 | 50.4 | 43.1 | 46.1 | 48.8 | 48.5 | **59.4** |
| TACKLE | 7,716 | 40.2 | 43.5 | 42.7 | 43.3 | 47.3 | n/a |
| FREE KICK | 1,261 | 31.3 | 18.0 | 23.9 | 26.1 | 26.4 | n/a |

**On headers the skeleton matches the field graph for B4 and exceeds it for CTR-GCN.** Over three seeds B4 scores 84.8 ± 0.4 on the skeleton against 84.9 ± 0.5 on the two-node field input, a tie: for the attention model the body adds nothing the summary lacked. CTR-GCN, the model built for bone graphs, reaches 86.2 ± 0.3 over three seeds (86.6, 86.2, 85.9), the best result in this work, 1.4 points above B4 on the same input with non-overlapping spreads, and above B8 at 84.2 ± 1.2. Its 1 s score is within half a point of its tight average, so whatever gain there is lies in which headers are found, not in timing. SHOT, the other event one body owns, gains 4.4. **Events defined by context lose**: OUT by 9, CROSS by 7, THROW IN by 2, PASS ties. Where the event is about where the ball goes relative to the pitch or a teammate, one body's joints are not enough. The representation question therefore has a conditional answer rather than a winner: body-owned contact events want the skeleton; context events want the field.

Two cautions. B4 is unstable on the sparse skeleton classes, 36.2 on CROSS and 18.0 on FREE KICK against 62.8 and 31.3 for B3 on identical data, which at one seed reads as a threshold-selection failure on a small validation set rather than a property of attention. And GOAL (188 events) and HIGH PASS (89) could not be scored at all: one test match has no goal, and the evaluator cannot form a curve from an empty set.

**Edges on the other classes.** Section 9 of the original draft predicted that message passing, harmful for headers, should help on events defined by inter-player structure. On the field graph the prediction fails: PASS, the most two-entity class, shows the largest no-edges advantage of any class (+6.5), OUT +2.8, THROW IN 0.0; CROSS (−2.9) and SHOT (−4.0) flip sign but with standard deviations near 10 across matches and under 1,600 training events. The pattern that fits is data size rather than event type.

**A selector instead of a rule.** The nearest player is a hand-written choice, the same kind of rule the paper began by questioning. B7 replaces it: the four nearest players' skeletons are presented per frame, a self-attention over their summary features scores each, and a straight-through Gumbel pick selects one skeleton for the body model, hard at inference. The selector does not beat the heuristic. Against B5 with the same body model and the hard nearest-player rule it loses on the three classes with enough data to trust, HEADER 82.9 against 86.6, PASS 78.7 against 81.4, CROSS 51.0 against 61.9, and ties within noise on the sparse ones (SHOT +1.4, THROW IN 0.0, OUT −0.5, TACKLE +0.6, FREE KICK +3.9). Learning which player to read, on this data, is worse than taking the nearest. The hand rule stands.

## 8. Mechanism

### 8.1 Message passing dilutes a single-entity event

**Hypothesis.** A header is decided by one node among 23. A graph-convolution layer updates each node as `W₁·own + W₂·Σ(neighbours)`; on a fully connected graph every node's neighbour sum is the global sum minus itself, so all nodes receive nearly the same message and their individual contribution is diluted by a factor of order 1/22 per layer. With four layers and a mean-pooling readout, the contact node's evidence should be largely erased.

**Measurement.** Node embeddings after B3's four graph-convolution layers, on real header frames:

| | `edges = full` | `edges = none` |
|---|---|---|
| Mean pairwise cosine similarity among the 23 node embeddings | **0.999** | 0.656 |
| Relative change in the pooled frame vector when the contact node is removed | **0.27%** | **12.6%** |

With a full graph the node representations are collapsed, and deleting the player who actually headed the ball perturbs the frame representation by a quarter of one percent, a factor of 47 less influence than without edges.

**Score consequence,** across the configurations we ran with three seeds:

| Edges | Mean degree | Edges/frame | Tight avg |
|---|---|---|---|
| `none` | 0.0 | 0 | **82.1 ± 0.6** |
| `ball_knn` | 1.8 | 42 | 81.2 ± 1.6 |
| `full` | 22.0 | 504 | 80.2 ± 1.6 |

Monotone in the amount of mixing, and `none` is also the most stable (±0.6 against ±1.6) and the fastest (49 min against 97). Section 7.6 repeats this comparison against labels independent of the rule and the margin widens. This ordering is not an artefact of the relational features we supply: Section 8.3 withholds them and retrains, and the `none`-over-`full` margin widens to +5.8. **Honest caveat:** single-seed rows do not line up with degree (`knn` 10.4 → 80.8, `distance` 6.9 → 79.6, `ball_distance` 4.4 → 78.4), and their seed noise is comparable to the whole effect. The direct embedding measurement, not the score ordering, is the load-bearing evidence.

**Why `full` nonetheless scores 80.2.** The collapsed consensus vector still encodes that *some* node is near the ball at head height, since the ball's features reach every node. What is lost is identity and sharpness, which is where precision at high recall degrades (63.0% at 91.4% recall for `full`, 80.8% for `none`).

**Predictions.** Selection should beat aggregation for this event class: max-pooling over mean-pooling, attention over summation, fewer layers over more. B4 embodies the first two and attains the best operating curve (Section 7.3) and 99.7% recall. Layer-count reduction remains untested.

### 8.2 Two independent signals, and architecture decides which is learned

**Hypothesis.** Two physically distinct signatures exist: **geometry** (head-ball proximity plus header-like pose), a per-frame property; and **kinematics** (the ball's deflection and deceleration), a per-entity-across-time property. Computing the latter requires an entity to remain individuated while temporal processing occurs. B3 pools nodes *before* its recurrent head; B4 convolves *per node* before pooling. Therefore B3 should be able to represent geometry but not kinematics, and B4 the reverse.

**Measurement.** Zeroing feature groups on trained models and measuring the gap between mean probability on real headers and on hard negatives:

| Zeroed | B3 `none` | B4 `full` |
|---|---|---|
| nothing (baseline) | **+0.686** (0.978 / 0.292) | **+0.747** (0.995 / 0.249) |
| relational (`rel_*`, head-ball and wrist-ball distance) | **−0.006** (0.057 / 0.063) | +0.645 (−0.10) |
| velocity (`vx, vy, vz`) | +0.700 (+0.01) | **+0.133** (0.243 / 0.110) |
| pose (wrists, ankles, hips) | +0.217 (−0.47) | +0.761 (+0.01) |

Each model is nearly wholly dependent on one signal and nearly indifferent to the other. B3 is a **geometry** detector, B4 a **kinematics** detector, from identical inputs and labels.

**Independent confirmation by prediction.** If the two use disjoint evidence their errors should be weakly correlated, so a conjunctive combination should exceed both. Using only saved predictions:

| | Tight avg |
|---|---|
| B3 `none` (seed-averaged) | 82.0 |
| B4 (seed-averaged) | 82.5 |
| **B3 × B4 (geometric mean)** | **84.8** |
| B3 + B4 (arithmetic mean) | 84.7 |
| max(B3, B4) | 80.4 |

The conjunctive forms gain **+2.3** over the better component; the disjunctive form (max) *loses* 2.1, exactly as expected when the two models' false alarms are disjoint. This is a prediction made from the ablation and then verified, not a post hoc search over combination rules.

**Retraining control.** Zeroing a feature at test time places inputs off-distribution, so collapse could reflect distribution shock rather than reliance. Retraining without the feature removes that confound. All six control runs are now complete. Each is seed 0 and is compared against the *same* seed-0 configuration trained on the full feature set, so every row below is a paired comparison; the three-seed means quoted elsewhere in this paper are not directly comparable to these rows.

| Configuration | Full features | Retrained without velocities | Δ |
|---|---|---|---|
| B1 | 78.2 | 76.2 | −1.9 |
| B2 | 75.6 | 75.9 | +0.2 |
| B3 `full` | 81.1 | 80.3 | −0.8 |
| B3 `none` | 81.6 | 82.2 | +0.6 |

No configuration loses more than seed noise when velocities are withheld *at training time*. The flat models and both graph configurations are therefore geometry detectors in the strong sense: motion inputs are available to them and they decline to use them. This is the retraining-grade version of the test-time measurement above, and it now covers B3 directly rather than by analogy with B1 and B2.

### 8.3 Edges are not redundant with hand-engineered relations: they fail to replace them

Section 8.1 showed that removing message passing improves B3, but that ablation was confounded: we hand every model `rel_x/y/z`, head-to-ball distance and wrist-to-ball distance, which are precisely the relational quantities a graph convolution would otherwise have to compute. "Edges do not help" could therefore have meant only "edges are redundant **given these features**". The decisive experiment is to withhold the relational features and retrain, with and without edges. If edges are merely redundant, the fully connected model should now hold up *better* than the edgeless one, because message passing is the only remaining route to relational information.

It does the opposite (seed 0, paired against the same configuration trained with the full feature set):

| Configuration | With relational features | Relational withheld | Δ |
|---|---|---|---|
| B3 `edges = none` | 81.6 | **79.4** | −2.3 |
| B3 `edges = full` | 81.1 | **73.6** | −7.5 |

Withholding the relations costs the edgeless model 2.3 mAP and the fully connected model 7.5. The advantage of `none` over `full` therefore **widens from +0.5 to +5.8** in exactly the condition where edges were supposed to pay for themselves. Message passing did not recover the withheld geometry; it degraded the model's ability to use what remained, consistent with the collapse measurement of Section 8.1: the relational information a header depends on is a property of *one* node pair, and averaging it across 23 nodes destroys it whether or not that information also arrives pre-computed.

Two readings are worth separating. The edgeless model's −2.3 says the hand-engineered relations are genuinely useful but not indispensable: with raw coordinates alone a per-node model recovers most of the signal, because proximity sorting already encodes which player is nearest the ball in the slot index. The full graph's −7.5 says the aggregating architecture cannot substitute for them.

**Caveat.** Both rows are single runs. Seed spread for B3 is ±1.6 on `full` and ±0.6 on `none`, so the −2.3 is of the order of noise while the −7.5 is roughly five times it; the direction of the *difference* between the two rows is what we rely on, and a three-seed repeat of these four runs is the cheapest remaining confirmation.

### 8.4 What the two-stage classifier reveals

Stage 2 improves rule candidates substantially (66.2 → 83.1) and model candidates not at all (80.5 → 80.2). Permutation importance on the test candidates explains the asymmetry: the dominant features are **the shape of stage 1's probability curve** (mean over ±1 s, +0.299; peak value, +0.073) and **dwell** (+0.146). A learned stage 1 already computes those; a rule does not expose them. Stage 2 is therefore best read not as a new capability but as a second confirmation that the rules' deficit lies in scoring, not proposing.

---

## 9. Discussion

**A taxonomy claim.** Events whose evidence concentrates in one or two entities among many, contacts in general, are poorly served by aggregation-heavy graph readouts. The appropriate inductive bias is selection: attention rather than summation, max rather than mean, shallow rather than deep message passing. We expect the ordering we measured (no edges ≥ sparse ball-centric edges ≥ dense edges) to transfer to other contact events in tracking data, and to invert for events defined by inter-player structure (offside lines, passing options, pressing), where relations are the signal rather than a distraction. Our own attempt to test this directly is inconclusive and we flag the reason. A hypergraph network (B6), which aggregates through eight shared hyperedges and should therefore be penalised by the claim, outscores both graph-convolution configurations on independent labels (Section 7.6). But B6 shares B4's per-node temporal convolution while B3 pools nodes before a recurrent head, so the comparison varies the temporal design as well as the spatial one, and we already know from Section 7.6 that the temporal design is worth more than ten points here. Holding the temporal design fixed, the three spatial operators we tried are indistinguishable (Section 7.6). On this evidence the claim as stated is not supported. Section 7.7 settles it: removing the other 21 players costs a per-node temporal model nothing, over three seeds, and gains a flat one 7.4 points, so for this event class the relevant spatial structure is not between players; and it is within one player's body, where CTR-GCN on a bone graph leads by 1.4 points over three seeds. We withdraw the taxonomy claim. The replacement is narrower: select the entity that owns the event, keep it individuated through time, and model its internal structure; relations between entities matter only for events that are themselves relational, and there the field graph wins. The experiment that would still separate selection from aggregation gives B3 a per-node temporal head, or B6 a pooled recurrent one, so that the spatial operator varies alone.

**Rule-based detectors are better proposers than scorers.** Thresholded conjunctions discard magnitude and cannot trade evidence across axes; their confidences are typically a single geometric quantity. The practical recipe that follows, keep the rule's proposals and learn the confidence, gave +15.5 mAP on the most permissive variant here at essentially no cost, and requires no modification to the rule.

**Priors versus information.** Temporal convolution bought +15 mAP with 48 training events and nothing with 9,900, which we first read as sample efficiency rather than information. Section 7.6 shows that reading was wrong, and why: the null result measured the labels rather than the architecture.

---

## 10. Limitations and threats to validity

1. **One test match, for the rule-labelled protocol.** 105 headers, and every model-versus-rule gap there has a 95% bootstrap interval containing zero (Section 7.4). Section 7.6 addresses this with a 10 match, 867 header test split, on which every gap from B2 upward excludes zero. The PFF ladder's own seed exposure is noted in Section 7.6.
2. **Label circularity, for the rule-labelled protocol.** All of its training labels are rule output, and the human labels on its test match agree with rule detections to a median of 11 ms (Section 3.3). Within that protocol we can measure ranking inside the rule's candidate set but not discovery beyond it, and the mechanism results in Section 8 are the part least exposed, since they concern what evidence the tracking signal carries. Section 7.6 removes the limitation rather than working around it, by scoring against the PFF event feed. What it replaces the limitation with is stated in Section 3.5.
3. **The graph ablation's feature-engineering confound is now addressed, on single seeds.** We supply `rel_x/y/z` and head-ball distance, precisely the relational quantities message passing would compute, so "edges do not help" could have meant "edges are redundant given these features". Section 8.3 tests this by withholding the relational features and retraining: the edgeless model loses 2.3 mAP and the fully connected model 7.5, so the result is not a redundancy artefact. The residual weakness is that these four runs are single-seed; a three-seed repeat is outstanding.
4. **Node identity is not maintained over time** (now measured and mostly resolved, Section 7.7)**.** Slots are re-sorted by head-to-ball distance every frame, so B4's per-node temporal convolution operates on "the k-th nearest player", not a fixed player. Near slots are stable during a contact; far slots churn. This is a defect in our design, and it means B3 and B4 have not yet been evaluated as *fully* spatiotemporal graph models. Identity-consistent slots, or explicit temporal edges between the same `player_id` across frames, are the natural fix and the most informative remaining experiment.
5. **Uncalibrated confidences.** Positive over-sampling and loss weighting inflate probabilities (selected thresholds 0.85 to 0.95); they are ranking scores, not probabilities.
6. **Single-seed ablation rows,** particularly the convolution-operator comparison (`gin` 81.7, `graphconv` 80.2, `gen` 79.9, `gat` 78.6, `sageconv` 78.3), where differences are within seed noise. We note separately that `gat`, `gen` and `sageconv` cost 6 to 10 h per run against 1.6 h for `graphconv`.
7. **One event type, one competition.** Transfer claims in Section 9 are hypotheses, not results. The event feed of Section 3.5 carries nine further classes on the same matches, from 57,516 passes to 89 high passes, which is the natural extension and the direct test of the taxonomy claim: passes and crosses involve two entities, while outs, throw-ins and free kicks are positional, so the no-edges ordering should weaken or invert on them.

---

## 11. Conclusion

A competent rule-based header spotter loses to learned models by 10 to 13 mAP points, and the reason is specific and measurable: it collects the right evidence and ranks by the one component of it that does not discriminate. Re-scoring its own unchanged detections recovers most of the gap.

Within the learned models, graph structure helps and graph *edges* do not. We trace this to a mechanism (embedding collapse under message passing, followed by mean-pooling readout, which reduces the deciding entity's influence on the frame representation to 0.27%), and we show the task decomposes into two largely independent signals, geometry and kinematics, with an architecture's order of operations determining which it acquires. Combining a geometry model with a kinematics model yields the strongest detector we measured.

For single-entity contact events in tracking data, the design principle is to **select rather than aggregate**, and to ensure the architecture can follow an individual entity through time. The question of whether graph structure might still contribute once hand-engineered relational features are withheld, the one remaining escape route for message passing in this setting, is now answered in the negative: withholding those features widens the edgeless model's advantage from +0.5 to +5.8 mAP, because an architecture that averages over 23 nodes cannot represent a relation that holds for one node pair, whether or not that relation is also supplied as an input.

**Future work.** Three-seed repeats of the four feature-withholding runs in Section 8.3; identity-consistent nodes and explicit temporal edges; depth reduction in the graph encoder as a direct test of the smoothing account; confidence calibration on human labels; and, most importantly, **independent annotation of one or two further matches**, without exposing rule candidates to the annotator, which is required for statistical significance, for measuring discovery beyond the rules, and for training a candidate classifier on real labels.

---

## Appendix A: Reproducibility

Compute: about 40 GPU-hours on Ibex (NVIDIA V100/A100), CPU-only for the rules.

```bash
# 1. features for all 64 matches (download → extract → delete raw joints)
sbatch jobs/extract_array.sh
# 2. baseline: all seven rule variants, scored
python opensportslib/scripts/run_h5_header_rule_inference.py \
  --data-root /ibex/user/alkhudmk/fwc2022 --games 128083 \
  --variants skeleton,skeleton_recall,skeleton_max_recall,distance,distance_angle,distance_speed,distance_speed_angle \
  --annotations FWC2022-final-224p-Milli-OpenSportsLib.json
# 3. one learned model
sbatch jobs/train.sh --model b3 --protocol pseudo --edge-type none --iters 6000 --seed 0 --out runs/b3_none_s0
# 4. two-stage detector
python stage2.py probs --ckpt runs/b4_pseudo_s0/best.pt && python stage2.py features && python stage2.py train
# 5. every table in this paper
python collect_results.py          # → notes/ladder.md, notes/ladder.csv
```

Code: `~/ai4sports_semester2/headers/` (`extract_features.py`, `models.py`, `train.py`, `stage2.py`, `collect_results.py`). Baseline: opensportslib `main` @ `4757f4f`, unmodified. Feature cache: `/ibex/user/alkhudmk/fwc2022/features` (14 GB).

## Appendix B: Architecture detail

**B3 graph construction.** For a batch of 64 clips × 64 frames, 4,096 per-frame graphs are packed into a single node list (~78,000 present nodes) with a `batch` index and a remapped `edge_index`, as required by PyTorch Geometric. The ball node is forced present so no graph is empty (which would break pooling). Edge rules are evaluated batched: one `cdist` per batch, then `topk` or a radius test, then masking so both endpoints are present.

**B4 block.** LayerNorm → 4-head attention over nodes, masked by adjacency plus self-loops → residual; LayerNorm → two `Conv1d(64→64, k=5)` along each node's own temporal row → residual; LayerNorm → FFN(64→128→64) → residual; absent nodes re-zeroed. Three blocks give a temporal receptive field of ±12 frames (±0.48 s). Readout concatenates masked mean and masked max over nodes.

## Appendix C: Full ablation tables

See `notes/ladder.md` (regenerated by `collect_results.py`) for all 37 runs, including per-seed values, the convolution-operator comparison, the B4 edge sweep, and the human-only protocol.

## Appendix D: Video baseline on the FIFA feed (mirror of Doc section 7.5, 2026-12-02)

Setup: FIFA events mapped to the ten SN-GAR classes (GAR10, 77,927 events, 44/9/10 PFF split); Program Feed of all 64 matches from the FDP-2022 Hugging Face release, transcoded to 398 by 224 at 25 fps; the library's own E2E-Spot recipe (video_ocv.yaml, 10 epochs). Tracking models retrained on the same GAR10 labels with the joint multi-class recipe.

Status on Dec 3: the first video run (23.9) was void (corrupt frames); the clean run gives 40.0 on the library table (0 to 4 s; 42.9 over 1 to 4 s) and 44.5 on the per-game evaluator over nine classes. Prediction peaks sit within a quarter second of the FDP labels. The group's earlier 62.8 to 65.2 were on the SoccerNet-GAR spotting release (PFF labels, its own 64-game set), so a replication of this pipeline on that release is in progress to separate pipeline from labels.

Earlier note: The Ibex ffmpeg modules (5.1 to 8.0) corrupt every frame on the yuv420p scaler path (magenta and green stripes), while decoding the 1080p source is fine; frame counts and metadata passed. The 64 games are being transcoded again with bitexact scaler flags and a pixel check, and the run will be repeated. The timing check from the void run stands: predictions peaked within half a second of the FDP labels, no drift.

Table 12. Tracking on the GAR10 labels: test mean tight average mAP over ten games at the per class operating point (unthresholded field B2 mean 83.5). Video: library E2E-Spot recipe on the 224p Program Feed, 10 epochs, one seed.

| class | train events | video E2E-Spot | field B2 | field B4 | skel B4 | skel B5 | B9 hier |
|---|---|---|---|---|---|---|---|
| PASS | 35,636 | 77.1 | 89.1 | 87.2 | 87.6 | 87.4 | 87.3 |
| HEADER | 2,497 | 33.0 | 76.4 | 72.8 | 74.7 | 65.7 | 79.0 |
| HIGH PASS | 4,664 | 55.2 | 77.8 | 74.3 | 76.5 | 73.0 | 76.5 |
| OUT | 2,776 | 40.4 | 69.2 | 68.5 | 74.3 | 69.7 | 70.6 |
| CROSS | 1,476 | 47.3 | 80.5 | 81.4 | 80.3 | 81.0 | 74.4 |
| THROW IN | 1,806 | 44.7 | 89.4 | 91.9 | 92.9 | 89.1 | 91.0 |
| SHOT | 665 | 47.1 | 73.0 | 60.1 | 73.6 | 62.7 | 72.8 |
| PLAYER SUCCESSFUL TACKLE | 2,907 | 19.0 | 45.7 | 42.5 | 42.5 | 44.0 | 51.9 |
| FREE KICK | 1,245 | 36.3 | 57.4 | 44.9 | 52.4 | 37.9 | 53.1 |
| mean | | 44.5 | 73.2 | 69.3 | 72.7 | 67.8 | 73.0 |

B9 (hierarchical graph) had the best validation score (AP at 1 s 0.853) and ties field B2 on test (73.0 against 73.2 at the operating point), with the best HEADER (79.0) and TACKLE (51.9) rows.

### Appendix D, control (mirror of Doc Table 13, 2026-12-04)

Same recipe, same clean videos, PFF labels (the SoccerNet-GAR labels): library table 49.3 (0 to 4 s; 53.1 over 1 to 4 s) against 40.0 with FDP labels, so the label source is worth about 9 points of video mAP. The remaining 11 points to the group's 60.6 to 62.8 on SoccerNet-GAR come from the data (their 29.97 fps broadcast with 16 non World Cup matches in training; our 25 fps Program Feed). Per game, PFF labels, eight classes: video 56.9 against field B2 68.6 and B9 68.3.

Table 13. Video AP at 1 s on the ten test games.

| class | FDP labels (this run) | PFF labels (this run) | SoccerNet-GAR (Merey, 100 epochs) |
|---|---|---|---|
| PASS | 82.8 | 88.7 | 90.4 |
| HEADER | 28.1 | 58.3 | 70.9 |
| HIGH PASS | 55.1 | 23.1 | 14.4 |
| OUT | 37.1 | 45.9 | 50.0 |
| CROSS | 45.8 | 67.6 | 84.4 |
| THROW IN | 40.8 | 60.6 | 69.4 |
| SHOT | 43.5 | 52.4 | 70.8 |
| PLAYER SUCCESSFUL TACKLE | 13.6 | 37.7 | 34.7 |
| FREE KICK | 32.4 | 43.2 | 52.8 |
| GOAL | 20.9 | 24.6 | 75.9 |
| mAP | 40.0 | 50.2 | 61.4 |

### Appendix D, one metric against the strongest video number (mirror of Doc Table 14, 2026-12-04)

Tracking candidates rescored with the library's table metric (AP at tolerances 0 to 4 s on the 2 fps frame axis, unthresholded), PFF labels, eight classes, same ten test games as Merey's 100-epoch SoccerNet-GAR video run. Merey 65.2 over the eight classes; field B2 75.2, B9 74.1. On FDP labels the same rescoring gives B2 82.7 and B9 81.9 against video 40.0.

| class | video, Merey 100 epochs (SN-GAR) | tracking field B2 | tracking B9 hier |
|---|---|---|---|
| PASS | 88.0 | 89.3 | 89.9 |
| HEADER | 68.7 | 88.3 | 89.9 |
| OUT | 54.7 | 61.5 | 59.2 |
| CROSS | 82.2 | 86.2 | 84.7 |
| THROW IN | 68.0 | 80.8 | 79.9 |
| SHOT | 69.4 | 77.3 | 73.3 |
| PLAYER SUCCESSFUL TACKLE | 36.4 | 64.5 | 66.8 |
| FREE KICK | 54.2 | 53.5 | 49.1 |
| mAP | 65.2 | 75.2 | 74.1 |
