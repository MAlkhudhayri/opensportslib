# Header spotting, working log

Live handoff document. Updated as work lands so a dropped session loses nothing.
Last updated: 2026-10-19.

## Where things stand in one paragraph

The manuscript is a Google Doc, "Benchmarking Modalities for Action Spotting
AI4Sports", id `1owfWWcz0ZB_EmOXyawh-sE2jnXvZypOt3wsGkAA5p4g`. It is the source
of truth and `notes/paper_draft.md` mirrors it. Everything in it up to section 11
was measured on rule derived labels, which section 3.3 flags as circular. On
2026-10-18 that circularity was broken: the PFF event feed gives header labels
independent of the rule for all 64 games, the game id crosswalk is solved, and
the ladder is being retrained on those labels.

## Manuscript

- Doc: https://docs.google.com/document/d/1owfWWcz0ZB_EmOXyawh-sE2jnXvZypOt3wsGkAA5p4g/edit
- Owned by `malkhudhairi@lucidya.com`; the Claude session's account
  `m.alkhudhayri2@gmail.com` has writer access. Editing in place needs the
  **Google Docs** connector, not Drive (Drive's `update_file` is metadata only).
  A newly enabled connector needs a CLI restart to appear.
- Applied 2026-10-18: abstract added, section 8.1 forward reference, section 8.2
  retraining control table, new section 8.3 on relational withholding (old 8.3
  renumbered 8.4), limitation 3 rewritten, conclusion and future work updated,
  all 47 punctuation dashes removed, section 3.1 factual corrections.
- **Held deliberately**: the section 3.3 corrections, because the whole argument
  may be superseded by the PFF results below.

### Known errors still in the Doc

1. Section 3.3's gap table is `skeleton_max_recall`'s numbers but the text says
   `skeleton_recall`. Verified: the table reproduces bin for bin against
   max_recall (57/50/25/4/2/0/1/0). Against skeleton_recall it is
   55/47/26/4/1/0/3/3, so "all 139 within 1 s" is false for that variant, three
   headers fall beyond 1 s. Those three matter: they are headers a human marked
   that skeleton_recall never proposed.
2. Section 3.3's random baseline does not reproduce exactly: measured 0.061%
   within 20 ms and 5.06% within 1 s against the stated 0.08% and 4.7%.
3. Section 3.4 claims proximity sorting makes "slot 1 the player nearest the
   ball". True on 73% of in play frames only. See the representation defect below.

## Representation defect worth a paragraph in the paper

On 26.9% of in play frames the ball is untracked, and on those frames every
relational feature degenerates: `rel_x/y/z` exactly 0, `dist_head_ball` and
`dist_wrist_ball` both the 50.0 m filler, and the proximity sort key ties at
`1e6` so slot order is arbitrary. Measured on the final, ball valid vs ball
missing in play frames: sentinel present on 0.0% vs 100.0% of present slots.

All 139 human headers sit on ball valid frames, zero on invalid ones, against a
73.1% base rate. So `dist_head_ball == 50.0` rules out a header with certainty
and covers a quarter of the search space: a shortcut feature currently credited
to architecture. Separately, absent player slots are all zero, so their
`dist_head_ball` is 0.0, the most header like value possible, flagged only by
`valid = 0`; at least one slot is absent on 12.8% of in play frames.

## The PFF join

**Why**: PFF labels a header as a possession event (`PA` pass, `SH` shot, `CL`
clearance) with `bodyType == "HE"`. That is vendor annotation of the event feed,
independent of `h5_header_skeleton_recall`.

**Labels are already on disk**, no gated download needed:
`/ibex/user/alkhudmk/sngar-frames/annotations_{train,valid,test}.json`
(the `soccernetpro-classification-GAR` snapshot, 322 GB). 87,939 events, 64
games, 10 classes: PASS 57516, TACKLE 10943, OUT 5878, **HEADER 5723**, THROW IN
2598, CROSS 2175, FREE KICK 1788, SHOT 1041, GOAL 188, HIGH PASS 89.
On HF, `OpenSportsLab/PFF` is gated behind contact sharing and
`SNGAR-Action-Spotting-Tracking` behind a SoccerNet NDA. We need neither.

**Crosswalk solved**: `headers/crosswalk.py` then `headers/crosswalk2.py`,
output `headers/crosswalk2.json`. 64 to 64 bijection, no collisions. PFF ids
`3812`-`3859` plus `10502`-`10517` map onto our `128068`-`128084` plus
`132995`-`133041`. All 64 are World Cup matches, so the library doc's "World Cup
(3812-3859) plus 16 further matches" is wrong, the 16 are the knockout rounds.
The final is PFF `10517` = our `128083`.
Method: `position_ms` is video relative, ours is UTC, so fit the modal offset
**per period**. One offset per game fails (0.35 match rate) because the video
clock runs through halftime; per period reaches 0.98.

**Validation**: on the final, PFF headers against the 139 human labels match at
93%, 95%, 100%, 92% across periods 1 to 4.

**Timing**: PFF stamps the possession event, earlier than contact. Median +167 ms
vs human labels with sd 61 ms; +94 ms vs rule detections, sd 141 ms. `pff_labels.py`
applies `SHIFT_MS = 167`.

## Results

### Rule vs independent labels, all 64 games
- recall 97.5% (5,578 of 5,723), per game mean 97.4%, min 88.0%
- precision at most 48.7% (5,865 of 11,435 detections unmatched)
- **precision is a LOWER BOUND**: the single label dedup ranks HEADER at priority
  5, below TACKLE 6, THROW IN 7, FREE KICK 8, GOAL 9, and 4,963 labels were
  resolved away corpus wide. Fix needs the pre dedup extraction
  (`extract_expanded_annotations` before `deduplicate_annotations`) or raw PFF.
  **Cheapest unblocking ask: get the pre dedup events from Drishya.**

### B0 `skeleton_recall` on the PFF test split (done)
10 games, 867 headers, scored with the baseline's own evaluator per game.
`/ibex/user/alkhudmk/fwc2022/pff_b0/results.json`

| | |
|---|---|
| mean tight avg mAP | **61.0 +- 4.4** over 10 games |
| pooled AP | 61.0 |
| pooled recall | 97.5% |
| pooled precision | 47.6% |

Against the paper's single match figure (69.2, R 97.1%, P 69.4%): recall
transfers exactly, precision collapses from 69.4 to 47.6. The thesis "better
proposers than scorers" holds on independent data.

Only `skeleton_recall` is scoreable: the other six variants need
`live_joints.h5`, which the extraction job deletes. Rerunning them means
re-downloading ~126 GB for the test games.

### PFF ladder (running, seed 0)
| job | id | config | status |
|---|---|---|---|
| `pff_b1` | 53974334 | MLP | running |
| `pff_b2` | 53974335 | temporal conv | running |
| `pff_b3_full` | 53974336 | GCN, library default edges | running |
| `pff_b3_none` | 53974337 | GCN, edges off | pending |
| `pff_b4` | 53974338 | spatiotemporal | pending |

Smoke test (B1, 200 iters) gave mean tight 67.5 all peaks / 57.8 at threshold,
so the path is validated end to end.

**What to watch**: the old ladder was trained on rule pseudo labels, so it partly
measured who imitates the rule best. The B1-B4 ordering may reorder. And
`edges = none` beating `edges = full` is the paper's headline mechanism claim,
measured only on rule labels, so `pff_b3_none` vs `pff_b3_full` is its first
independent test.

## Setup for the PFF protocol

- Split: SNGAR's published 45/9/10 contract mapped through the crosswalk, with
  one departure: the final `128083` sits in SNGAR's train split, but it is our
  only human annotated game and the test game of every earlier result, so it is
  **held out of training**. Train 44 games / 3,986 headers (3,854 after in play
  filtering), valid 9 / 870, test 10 / 867.
- Test games: 133030 133031 133034 133035 133036 133037 133038 133039 133040 133041
- Evaluation: the library's `evaluate` is single game, so `pff_eval.py` calls it
  per game and reports both the mean of per game tight averages (games weighted
  equally, comparable to B0's 61.0) and a pooled AP (headers weighted equally).

## Files

| path | what |
|---|---|
| `headers/extract_features.py` | raw h5 to `X[T,23,21]` float16, 25 fps |
| `headers/models.py` | `MODELS` registry, `build_adjacency`, B1-B4 |
| `headers/train.py` | training, protocols `pseudo` / `human` / `pff`. `train.py.bak` is the pre-PFF copy |
| `headers/crosswalk.py`, `crosswalk2.py`, `crosswalk2.json` | PFF to FWC2022 game id map |
| `headers/pff_labels.py` | PFF labels as UTC, plus OSL v2 annotation files |
| `headers/pff_eval.py` | multi game scorer, and B0 rescoring in `__main__` |
| `headers/collect_results.py` | regenerates `notes/ladder.md` and `.csv`. **Does not know about `runs/mech_*` or `runs/pff_*`** |
| `notes/paper_draft.md` | mirror of the Doc |
| `notes/manuscript_edits_2026-10-18.html` | paste blocks, now redundant |

Data: `/ibex/user/alkhudmk/fwc2022/` holds `features/` (64 npz, 14 GB), 64
`<game>/live_ball.h5`, `128083/live_joints.h5` only, `headers_annotations.json`
(rule output, 11,435), `pff_annotations/` (64 OSL v2 files), `pff_b0/`.
Env: `/ibex/user/alkhudmk/envs/osl/bin/python`. GPUs via `--gres=gpu:1` only,
never `--partition=gpu`.

## Open threads

1. **Ask Drishya** how the final's human labels were made, whether the annotator
   saw rule candidates. Open since 2026-09-21 and section 3.3 rests on inferring
   it from timing.
2. **Ask Drishya** for the pre dedup PFF extraction, to firm up the precision bound.
3. Three seed repeats of the four `runs/mech_*` feature withholding runs; the
   abstract currently carries a single seed claim.
4. Rerun the other six B0 variants against PFF labels (needs joints re-download).
5. Test the section 9 prediction on the other nine classes: the no edges ordering
   should invert for events defined by inter player structure.
6. CTR-GCN and HyperGCN, in progress, see below.

## CTR-GCN and HyperGCN (B5, B6)

Added to `headers/models.py` (pre-change copy at `models.py.bak`), registered as
`b5` and `b6`, so `train.py --model b5` works with any protocol.

**B5, CTR-GCN** (`B5_CTRGCN`), after Chen et al. 2021. A plain graph conv shares
one adjacency across all channels; CTR-GC learns a shared topology plus a
**per-channel** refinement taken from pairwise differences of two reduced
projections, then adds a multi-scale temporal branch (two dilated convs, a
max-pool path, a 1x1). Our nodes are proximity-sorted slots rather than skeleton
joints, so the learnable static topology over slots carries the slot semantics.
62,951 params at hidden 64, 3 blocks, which is the smallest model in the ladder.
Defaults to `edge_type = none`, the data-driven adjacency is optional and added
to the learned topology when asked for.

**B6, HyperGCN** (`B6_HyperGCN`). Soft assignment of nodes to 8 hyperedges,
pool node features to hyperedges, scatter back, HGNN style
`X' = Dv^-1 H W De^-1 H^T X Theta`, with node-wise temporal conv between blocks.
198,065 params.

**Why these two are a test, not just two more rows.** Section 9 claims selection
beats aggregation for single-entity contact events. CTR-GCN is a *more selective*
aggregator, it lets each channel pick its own neighbourhood. HyperGCN is a *more
aggregative* one, it routes everything through a handful of shared hyperedges.
So the taxonomy claim predicts **B5 above plain GCN above B6**. If instead B6
wins, section 8.1's mechanism story is wrong.

Memory note: B5 materialises `[B*L, N, N, C]`, about 0.5 GB per block at
batch 64 and clip 64, so it is the one at risk of OOM on a 32 GB V100.

Smoke tests submitted at 200 iters before the full runs.

## PFF ladder results as they land (seed 0)

Headline metric is **mean tight average mAP over the 10 test games**, which is
what B0's 61.0 +- 4.4 is. The pooled figure reported alongside is AP at the 1 s
tolerance only, pooled over all 867 headers, so it is NOT comparable to a tight
average, it is a second view that weights headers rather than games.

Detection counts matter when reading these. B0 emits 1,774 detections over the
10 games. "all" is every probability peak above 0.01, which for B1 is 12,310
detections, and extra low confidence detections can only raise an AP. "thr" is
the operating point chosen on the 9 validation games, which lands B1 at 904 and
B2 at 1,000 detections, i.e. comparable to B0's budget. **Read the thr rows
against B0.**

| run | point | params | mean tight | sd | pooled AP@1s | R | P | nPred | min |
|---|---|---|---|---|---|---|---|---|---|
| B0 skeleton_recall | own | - | **61.0** | 4.4 | 61.0 | 97.5 | 47.6 | 1774 | - |
| pff_b1 | all | 380k | 74.6 | 4.6 | 75.3 | 99.3 | 7.0 | 12310 | 10 |
| pff_b1 | thr | 380k | **61.9** | 6.0 | 62.4 | 71.9 | 68.9 | 904 | 10 |
| pff_b2 | all | 914k | 77.4 | 5.0 | 85.8 | 96.3 | 47.4 | 1761 | 17 |
| pff_b2 | thr | 914k | **73.4** | 7.8 | 80.0 | 87.7 | 76.0 | 1000 | 17 |

### The ladder has already reordered

On rule derived labels the paper reports B1 and B2 **indistinguishable**, 76.6
both. On independent labels B2 beats B1 by 2.8 points all peaks and by **11.5
points at the operating point** (73.4 vs 61.9), with better recall and precision
at once.

The explanation is mechanical and it matters for the paper. The rule is a per
frame geometric test, so a model trained to imitate it needs no temporal context,
and B2's temporal convolution had nothing to contribute. A real header has a
temporal signature, so once the labels stop being rule output the temporal
context pays. **Section 9's "priors versus information" paragraph is therefore
backwards**: it concludes temporal convolution is a sample efficiency prior worth
+15 mAP at 48 events and 0 at full data. The 0 at full data was a label artifact.

Also note B1 at its own operating point only ties B0 (61.9 vs 61.0). The claim
that every learned configuration beats every rule variant does not survive on
independent labels for the flat model.

Still running: `pff_b3_full`, `pff_b3_none`, `pff_b4`, then the `b5`/`b6` smokes.

### B5 / B6 smoke tests (200 iters only, NOT comparable to the 6000 iter runs)

No OOM on either, so B5's `[B*L,N,N,C]` tensor fits at batch 64 / clip 64.

| run | val AP@1s | all: mean tight | thr: mean tight |
|---|---|---|---|
| b5 CTR-GCN | 0.851 | 82.4 +- 4.0 | 73.9 +- 5.0 |
| b6 HyperGCN | 0.818 | 79.6 +- 4.1 | 70.3 +- 4.4 |

Two things stand out, both provisional at 200 iterations:
1. **B5 at 200 iterations already matches B2's full 6000 iteration run** (73.9 vs
   73.4 at the operating point) with 15x fewer parameters, 63k vs 914k.
2. **B5 > B6 on every figure**, which is the direction section 9's taxonomy claim
   predicts: the more selective aggregator beats the more aggregative one.

Full 6000 iteration runs submitted as `pff_b5`, `pff_b6`.

### Standings after B1, B2, B3 `none` (seed 0, 6000 iters)

| run | point | params | mean tight | sd | AP@1s | R | P | nPred | min |
|---|---|---|---|---|---|---|---|---|---|
| B0 skeleton_recall | own | - | 61.0 | 4.4 | 61.0 | 97.5 | 47.6 | 1774 | - |
| pff_b1 | thr | 380k | 61.9 | 6.0 | 62.4 | 71.9 | 68.9 | 904 | 10 |
| pff_b2 | thr | 914k | 73.4 | 7.8 | 80.0 | 87.7 | 76.0 | 1000 | 17 |
| **pff_b3_none** | thr | **159k** | **79.6** | 6.1 | 80.2 | 89.2 | 75.0 | 1030 | 62 |
| pff_b1 | all | 380k | 74.6 | 4.6 | 75.3 | 99.3 | 7.0 | 12310 | 10 |
| pff_b2 | all | 914k | 77.4 | 5.0 | 85.8 | 96.3 | 47.4 | 1761 | 17 |
| **pff_b3_none** | all | **159k** | **84.8** | 3.9 | 86.1 | 99.2 | 8.2 | 10534 | 62 |

B3 with edges off leads on every figure and has the smallest spread across games
(3.9 all peaks), with the fewest parameters of the three. The ordering so far is
B3_none > B2 > B1 ~ B0, a steeper ladder than the paper's rule-label version
where B1, B2 and B3 sat within 3.6 points of each other.

Awaiting `pff_b3_full` (the edges comparison, which is the paper's headline
mechanism claim on independent labels), `pff_b4`, `pff_b5`, `pff_b6`.

### Full PFF ladder, seed 0, 6000 iters (B5 still running)

At the operating point chosen on the 9 validation games (all rows ~900-1030
detections, B0 emits 1,774, so these are comparable budgets):

| run | params | mean tight | sd | R | P | min |
|---|---|---|---|---|---|---|
| B0 skeleton_recall | - | 61.0 | 4.4 | 97.5 | 47.6 | - |
| B1 MLP | 380k | 61.9 | 6.0 | 71.9 | 68.9 | 10 |
| B2 TCN | 914k | 73.4 | 7.8 | 87.7 | 76.0 | 17 |
| B3 GCN `full` | 159k | 75.3 | 7.1 | 86.4 | 76.2 | 179 |
| B3 GCN `none` | 159k | 79.6 | 6.1 | 89.2 | 75.0 | 62 |
| B6 HyperGCN | 198k | 82.1 | 5.7 | 91.8 | 86.3 | 130 |
| **B4 ST-GNN** | 234k | **83.4** | 4.9 | 93.4 | 86.8 | 193 |

All peaks: B1 74.6, B2 77.4, B3full 82.6, B3none 84.8, B6 87.7, **B4 88.0**.
Validation AP@1s: B4 0.922, B6 0.923, B3none 0.874, B3full 0.849, B2 0.855, B1 0.753.

### What changed versus the paper (rule labels)

1. **The edges result SURVIVES and strengthens.** `none` beats `full` by 4.3
   points at the operating point (79.6 vs 75.3) and 2.2 all peaks (84.8 vs 82.6),
   same direction as the paper's +1.9, and `none` trains in 62 min against 179.
2. **B3 and B4 swap.** The paper has B3 `none` 82.1 above B4 79.4. On independent
   labels B4 leads at 83.4 with B3 `none` at 79.6. Consistent with the B2 >> B1
   finding: real headers carry temporal signature, and B4 is the architecture
   that models time per node rather than after pooling.
3. **The ladder is far steeper.** 18 points B1 to B4 at the operating point,
   against 3.6 points B1 to B3 in the paper. Rule labels were compressing it.
4. **B4's precision advantage is new**: 86.8% at 93.4% recall, against 75-76% for
   both B3 configurations.

### B6 HyperGCN contradicts my prediction, with a confound

I predicted B5 > plain GCN > B6 from section 9's taxonomy claim, that
aggregation hurts single-entity events. **B6 beat both B3 configurations**, 82.1
against 79.6 and 75.3.

**But the comparison is confounded.** B6 shares B4's temporal design, per-node
Conv1d between blocks and a mean+max readout, and differs from it only in the
spatial operator (hyperedge pooling vs masked attention). B3 differs from both in
the spatial operator *and* the temporal one (pool first, then a GRU). So
B6 > B3 may be the per-node temporal conv, not the hypergraph.

The clean test of the taxonomy claim, holding the temporal design fixed, is
**B4 (attention, selection) vs B6 (hyperedges, aggregation): 83.4 vs 82.1**, a
1.3 point gap that is inside seed noise. So on this evidence the taxonomy claim
is **not supported and not refuted**, it is untested at the resolution we have.
B5 (CTR-GCN, selective aggregation, same per-node temporal family) is the third
point and is still running.

To settle it properly: run B3 with a per-node temporal head, or B6 with a pooled
GRU head, so spatial operator varies alone. That is the experiment the paper
actually needs for section 9.

### Paired significance vs B0 across the 10 test games (this replaces section 7.4)

Paired per-game differences, 20,000 bootstrap resamples over the 10 games,
operating-point rows:

| model | mean | vs B0 | 95% CI | P(better) | games won |
|---|---|---|---|---|---|
| B0 | 61.0 | - | - | - | - |
| B1 | 61.9 | +0.9 | [-2.9, +4.8] | 66% | 6/10 |
| B2 | 73.4 | +12.3 | [+7.9, +16.6] | 100% | 9/10 |
| B3 full | 75.3 | +14.3 | [+10.5, +18.4] | 100% | 10/10 |
| B3 none | 79.6 | +18.5 | [+15.6, +21.7] | 100% | 10/10 |
| B6 HyperGCN | 82.1 | +21.1 | [+18.0, +24.2] | 100% | 10/10 |
| **B4 ST-GNN** | 83.4 | **+22.3** | [+19.8, +25.0] | 100% | **10/10** |

**Section 7.4 of the paper is now obsolete.** It reports that no model-versus-rule
difference is significant on a single match, B3 - B0 = +5.1 with CI [-2.5, +12.1].
The same comparison on 10 games with independent labels is **+18.5 with CI
[+15.6, +21.7]**, and the best model is +22.3 winning every game.

**But B1 does not beat the rule**: +0.9 with CI [-2.9, +4.8], crossing zero, 6/10
games. The paper's claim that every learned configuration beats every rule
variant is **false on independent labels** for the flat per-frame model. What
beats the rule is temporal context (B2 onward), not learning as such.

**Do NOT compare these numbers to the paper's.** 83.4 here and 82.1 there measure
different things: different ground truth (PFF vs rule-derived), different test set
(10 games / 867 headers vs 1 game / 105 headers). The comparison that transfers
is the gap to B0 measured on the same labels, which is what the table above is.

## Redundancy pass, 2026-10-19

Eight cuts, 1,274 characters, all of them duplication the PFF update introduced
or superseded. Applied to `notes/paper_draft.md`. **Not yet applied to the Doc**:
both Google connectors dropped when the session's account changed, so the Doc is
one revision behind. The eight cuts are stored as ready-to-send `replaceAllText`
requests in `headers/dedup_doc_replay.json`, each verified to match the Doc's
current text exactly once, so they can be replayed in a single call.

| # | Where | Cut |
|---|---|---|
| 1 | 3.3 | The consequence-test paragraph, deleted. It argued indirectly that the labels cannot reveal missed headers; 7.6 now measures the rule's recall directly at 97.5%. |
| 2 | 3.3 | Implication paragraph restated 7.6's headline number; reduced to a pointer. |
| 3 | 10, limitation 2 | Repeated 3.5's "two limits" paragraph nearly in full; reduced to a pointer. |
| 4 | 10, limitation 1 | Restated 7.6's seed caveat; reduced to a pointer. |
| 5 | 8.1 | Repeated the +1.9 and +4.3 figures 7.6 gives in full. |
| 6 | 7.4 | Restated the figures from 7.6's significance table. |
| 7 | 9, priors paragraph | Repeated 7.6's explanation of the temporal-context result verbatim in substance. |
| 8 | 7.6 caveats | Pre-empted the B4 vs B6 analysis that Section 9 then does properly. |

Kept deliberately: the abstract's restatement of headline numbers, and all
cross-references between sections. Those are not redundancy.

### A divergence found and fixed

Limitations 1 and 2 had been applied to the Doc but **never mirrored into
`paper_draft.md`**, so the two copies had silently diverged for one round. The
markdown now carries them. Lesson for the mirroring step: apply the same edit
list to both in one pass rather than assembling the list twice.

### Gap closed: 7.6 never said the labels were not merged (2026-10-19)

User asked whether we train on PFF merged with the shipped annotations. Checked
the code: we do not. `train.py --protocol pff` takes train, valid and test labels
from `pff_labels.labels()`, which is PFF HEADER events only. No union with the
11,435 rule pseudo-labels and none with the 139 human labels. The human labels
enter once, as the +167 ms offset calibration in `pff_labels.py`.

Section 7.6 said "retrained on PFF labels", which implies this but never stated
it, and never said what became of the other two sources. Now stated explicitly,
including that game 128083 is unused in this protocol: it falls in the feed's
train split and is held out so Sections 7.1 to 7.5 keep an untouched comparison
point, hence 44 training matches rather than 45.

Queued for the Doc as a ninth request in `headers/dedup_doc_replay.json`.

## B5 CTR-GCN landed: the full ladder, and what it changes

| model | params | tight | sd | vs B0 | 95% CI | won | min |
|---|---|---|---|---|---|---|---|
| B0 skeleton_recall | - | 61.0 | 4.4 | - | - | - | - |
| B1 MLP | 380k | 61.9 | 6.0 | +0.9 | [-2.9, +4.8] | 6/10 | 10 |
| B2 TCN | 914k | 73.4 | 7.8 | +12.3 | [+7.9, +16.6] | 9/10 | 17 |
| B3 GCN full | 159k | 75.3 | 7.1 | +14.3 | [+10.5, +18.4] | 10/10 | 179 |
| B3 GCN none | 159k | 79.6 | 6.1 | +18.5 | [+15.6, +21.7] | 10/10 | 62 |
| B5 CTR-GCN | **63k** | 82.1 | **3.9** | +21.1 | [+18.9, +23.4] | 10/10 | 501 |
| B6 HyperGCN | 198k | 82.1 | 5.7 | +21.1 | [+18.0, +24.2] | 10/10 | 130 |
| **B4 ST-GNN** | 234k | **83.4** | 4.9 | **+22.3** | [+19.8, +25.0] | 10/10 | 193 |

B5 at its own operating point: all-peaks 87.5 +- 2.9, thr 82.1 +- 3.9, R 90.8,
P 87.7 (the best precision of any run), nPred 897. Best val AP of all seven
(0.9245 at iter 3000). Slowest to train by far, 501 min, because the channel-wise
topology materialises `[B*L, N, N, C]`.

### The taxonomy claim is not supported, and the replacement is better

My prediction was B5 > plain GCN > B6. Half right: B5 beats B3 `none` by 2.5, but
B6 ties B5 exactly rather than trailing. More importantly the three spatial
operators, masked attention, channel-wise topology refinement and hyperedge
pooling, land within **1.3 points** (83.4 / 82.1 / 82.1), inside seed noise.

All three share a per-node temporal convolution. B3, which pools nodes *before*
its recurrent head, sits 2.5 points below the group even with edges removed. And
the largest single step in the ladder is B1 to B2, +11.5, which is just giving a
flat model temporal context.

So the ladder is explained by **how much temporal structure survives to the
readout**, not by which graph operator is used. That is a weaker claim than
"selection beats aggregation" but it is the one the data supports, and it still
explains the edges result: message passing hurts because it destroys node
identity before the temporal stage, not because aggregation is bad per se.

Written into 7.6 and Section 9 of `notes/paper_draft.md`.

### Doc replay state

`headers/dedup_doc_replay.json` now holds **11** verified `replaceAllText`
requests: 8 redundancy cuts, the label-sourcing clarification, the 7.6 caveat
rewrite, and the Section 9 rewrite.

**Two things cannot be replayed that way** and must be done live after a read,
because adding a row to an existing table needs `insertTableRow` plus cell fills:
1. the B5 row in 7.6's ladder table: `B5 CTR-GCN | 63k | 82.1 | 3.9 | 90.8 | 87.7`
2. the B5 row in 7.6's significance table: `B5 - B0 | +21.1 | +18.9 to +23.4 | 100% | 10 of 10`
Both go immediately above the B6 row in each table.

### Section 5 had no PFF protocol (2026-10-19)

User spotted that Section 5's protocols table still showed only Main and
Human-only, both on rule pseudo-labels, with no PFF column, even though 7.6
reports a PFF-trained ladder. The new protocol was documented where its results
live and not in the section whose job is to define protocols. Fixed: the table
now has a third column and a "Label source" row, and the trailing sentence states
that each protocol uses exactly one label source and never a union.

Terminology worth keeping straight, because it caused a round of talking past
each other: the PFF protocol DOES merge the feed's labels onto our tracking
features (that is what the crosswalk is for), and does NOT merge the PFF label
set with the rule's pseudo-label set.

**Doc replay note:** the prose sentence is queued (now 12 requests). The extra
table column cannot be replayed as replaceAllText and needs `insertTableColumn`
plus cell fills against a fresh read, alongside the two B5 rows.

## Multi-class extension launched (2026-10-19)

Pipeline parameterised by PFF class: `train.py --label <CLASS>`, `pff_labels.py <CLASS>`
writes `/ibex/user/alkhudmk/fwc2022/pff_annotations_<class>/`, `pff_eval.score_games(label=)`.
Non-header classes: hard negatives are any in-play frame with a tracked ball not
near a positive (head-ball proximity is a header notion); timing shift is 0.

Classes and split counts (train/valid/test): SHOT 720/135/186, CROSS 1514/314/347,
PASS 40745/7762/9009, OUT 4184/810/884, THROW IN 1834/372/392. Foul is not a class
we hold. GOAL (188) and HIGH PASS (89) too few.

15 jobs submitted, seed 0, 6000 iters: for each class, B3 none, B3 full, B4.
Run dirs `headers/runs/pff_<class>_<model>_<edges>`. Purpose: test Section 9's
prediction that the no-edges ordering inverts for events defined by inter-player
structure (PASS, CROSS) and positional events (OUT, THROW IN), with SHOT as the
single-contact control. No rule baseline exists for these classes.

`notes/summary_8pp.md` section 7 holds the design and a results table marked
"running"; fill it when the runs land and rebuild `summary_8pp.docx`.

## Player identity: re-extraction launched (2026-10-19)

**Finding**: slots are proximity-sorted per frame and `player_id` was discarded at
slotting, so B2/B4/B5/B6's temporal convolutions run along "k-th nearest player",
not a player (manuscript limitation 4). Measured on the final: a slot keeps the
same player on the next in-play frame 97.3% of the time at slot 1, 89.7% at slot
5, 90.4% at slot 15, 86.6% at slot 22. Near slots are stable, far slots churn.

**Fix**: `extract_features.py` now also saves `pid[T,23]` (index into
`player_ids`, -1 if empty), `player_ids` (<U6) and `jersey`. `X` is bit-identical
to the old cache (verified). Pre-change copy at `extract_features.py.bak`.

**Re-download**: `jobs/extract_array_v2.sh`, array job 53999345, 64 matches at 8
concurrent, streams joints then deletes (peak ~14 GB/task; 808 GB free on
/ibex/user). Writes to `/ibex/user/alkhudmk/fwc2022/features_v2/` so the 15
running multi-class jobs keep reading `features/` untouched. Last time 63
matches took ~1.5 h. Only `128083/live_joints.h5` is kept afterwards.

**Next step once done**: an identity-consistent clip sampler in `train.py` that
assigns each player a slot at the clip's first frame (proximity-ordered then)
and holds it for all 64 frames, so per-node temporal convs follow one player.
Then rerun B4 (and B3 none) on PFF headers to see what the limitation cost.

### v2 cache done; identity-consistent slots implemented (2026-10-19)

`features_v2/`: 64 files, 15 GB, all with `pid`, no failures. Slot stability
averaged over 64 matches (same player on the next in-play frame): slot1 97.6%,
slot5 93.0%, slot11 92.9%, slot22 91.3%.

`train.py --identity` (pre-change copy `train.py.bak2`): reads `features_v2`,
builds `inv[T, n_players]` (player -> slot per frame), and `identity_clip(g,s,L)`
assigns players to slots by proximity order at the clip's MIDDLE frame and holds
them for all L frames (ball stays slot 0; a player absent on a frame leaves a
zero row; a player not present at the anchor is dropped for that clip).

Inference in identity mode uses sliding 64-frame windows, stride 32, each
anchored at its own middle, overlaps averaged. The default path runs 640-frame
chunks, for which a single anchor would be stale. Train/test are therefore
matched in identity mode.

First class results (B3 none): CROSS 63.2 +- 10.7, SHOT 48.6 +- 7.8. Waiting on
full/B4 before reading them.

### Nearest-player ablation queued (2026-10-19)

`train.py --slots K` keeps the ball plus the K-1 nearest players (not combinable
with `--identity`). Three runs, PFF headers, seed 0: `pff_b2_slots2` (ball +
nearest player, temporal conv), `pff_b2_slots5`, `pff_b4_slots2`. B2 on all 23
slots is 73.4, B4 is 83.4. If slots2 lands near those, the other players are
noise; if near B0's 61, context matters. Cheapest test of the paper's
"single-entity" thesis, and the precursor to a nearest-player skeleton model.

Also: `_HyperConv` docstring claimed two seeded hyperedges; there are none, all
eight are learned. Docstring corrected.
- [slots2] b5 CTR-GCN and b6 HyperGCN queued on ball + nearest player

## All 23 queued runs landed (collected 2026-10-27, seed 0, PFF labels, thr operating point)

### Other classes (B3 none / B3 full / B4; none-full)
HEADER 79.6/75.3/83.4 (+4.3) | PASS 83.8/77.3/80.5 (+6.5) | THROW IN 74.2/74.2/77.6 (0.0)
| CROSS 63.2/66.1/69.8 (-2.9) | OUT 59.4/56.6/47.1 (+2.8) | SHOT 48.6/52.6/55.9 (-4.0)
Section 9's prediction (edges help on structural events) NOT supported: PASS, the
most two-entity class, has the largest no-edges advantage. CROSS and SHOT flip
sign but with sd ~8-10 and <1,600 training events, inside noise. Better fit: with
>=4k events none >= full; below 2k the comparison is unreadable at one seed.
B4 not universally best: B3 none wins PASS; B4 collapses on OUT (47.1).

### Nearest-player ablation (ball + slot 1 only, --slots 2)
B2 73.4 -> 80.8 (+7.4) | B4 83.4 -> 84.4 | B5 82.1 -> 84.2 | B6 82.1 -> 84.1
B2 --slots 5: 77.7 (monotone in player count).
EVERY model improves when 21 of 22 players are removed. Two-node input is the best
in the ladder; B4/B5/B6 converge (spatial operator over 2 nodes is trivial). The
B2->B4 gap of 3.6 on two nodes = per-node temporal conv + max readout, nothing
else left. Single-entity thesis confirmed by subtraction.

### Identity-consistent slots (--identity, features_v2)
B4 83.4 -> 84.4 (+1.0, sd 4.9 -> 3.0) | B3 none 79.6 -> 74.4 (-5.2)
B3 has no per-node temporal processing so identity gives it nothing and removes
the per-frame "slot 1 = nearest now" semantics. Churn was costing B4 <= 1 point;
slot 1 was already 97.6% stable. Caveat: identity mode also switches inference to
sliding 64-frame windows (stride 32, averaged), which may contribute to either delta.
Smoke (B4, 200 iters): 70.5.

### Paper consequence
Headline becomes: select the nearest player and watch it through time; the rest
of the frame is noise. Best detector is a 2-node model at 84.4. Withdraw the
section 9 taxonomy claim rather than soften it. All seed 0; the 2-node B4/B5/B6
tie and the identity +1.0 need seeds 1-2 before they mean anything individually.

## Skeletal graph of the nearest player, all 10 classes (started 2026-10-27)

**Why**: the nearest-player ablation showed the other 21 players are noise; the
skeleton is the one thing no model has seen. This is CTR-GCN's native setting.

**Representation** (`headers/extract_skeleton.py` -> `/ibex/user/alkhudmk/fwc2022/skel/`):
`X[T, 30, 12]`, node 0 ball, nodes 1-29 the 29 joints of the player nearest the
ball (by head distance on the last valid ball position, so dropouts do not
deselect). Features: xyz, velocity along the player's own track, offset and
distance to ball, is_ball, valid. Verified on the final: player chosen 99.7% of
in-play frames, all 29 joints valid, nose-ball median 1.85 m, chosen player
stable 97.4% of frame pairs. 197 MB per match.

**Graph**: 28-bone kinematic tree + ball linked to nose, both wrists, both
ankles = 33 edges. `models.py` edge_type "skeleton"; B5's learned topology is
seeded from the bones when num_nodes == 30 (pre-change `models.py.bak3`).
`train.py --graph skeleton` reads `skel/`, hard negatives use node 1 (nose)
distance (pre-change `train.py.bak3`).

**Download**: `jobs/extract_skel_array.sh`, 64 matches at 8 concurrent, ~2 h.
**Planned runs**: B3 skeleton, B4 skeleton, B5 skeleton, B6 x 10 classes = 40,
seed 0. GOAL (188) and HIGH PASS (89) run as asked but are too few to trust.

Submitted 2026-10-27: B8 smoke 54650315 + 8 runs (skel_<class>_b8); B7 smoke 54650325 + 8 runs (skelk_<class>_b7). All --nice=500.

## Skeleton-graph results, 36 of 56 (collected Wed 2026-10-28 04:46, seed 0, thr point)

| class | B3 | B4 | B5 | B6 | B8 | field best |
|---|---|---|---|---|---|---|
| HEADER | 82.3 | 84.2 | **86.6** | 84.9 | 85.1 | 83.4 (B4) / 84.4 (2-node) |
| PASS | 83.2 | 81.6 | run | 81.7 | 80.9 | 83.8 |
| TACKLE | 40.2 | 43.5 | run | 43.3 | 47.3 | not run on field |
| OUT | 50.4 | 43.1 | 46.1 | 48.8 | 48.5 | 59.4 |
| THROW IN | 69.3 | 71.7 | 75.1 | 70.2 | 75.4 | 77.6 |
| CROSS | 62.8 | 36.2 | run | 58.7 | 57.4 | 69.8 |
| FREE KICK | 31.3 | 18.0 | run | 26.1 | 26.4 | not run on field |
| SHOT | 49.5 | 60.3 | 53.2 | 57.0 | 48.5 | 55.9 |
| GOAL / HIGH PASS | b3/b4/b6 FAILED (too few events), b5 running | | | | | |

**Reading.**
1. **HEADER: the skeleton is the best input in the project.** B5 CTR-GCN at 86.6
   is +2.2 over the best field model and +2.4 over its own two-node score; every
   skeleton model is >= 82.3. CTR-GCN in its native setting finally leads. B8
   Adaptive Hyper-GCN second at 85.1.
2. **SHOT also gains** (+4.4, B4 60.3 vs field 55.9): the other single-body
   contact event.
3. **Events defined by context lose**: OUT -9.0, CROSS -7.0, THROW IN -2.2, PASS
   tie. Where the event is about where the ball goes relative to pitch or
   teammates, one body's joints are not enough. Clean split: body-owned events
   -> skeleton; context events -> field graph.
4. **B4 is unstable on sparse classes** on the skeleton: CROSS 36.2, FREE KICK
   18.0, far below B3. Single seed; could be a threshold-selection failure on a
   small validation set. Flag, do not interpret.
5. TACKLE (47.3 best) and FREE KICK (31.3 best) are hard everywhere.
Remaining: 6 B5 (~14 h each) and 8 B7. Expect Thursday morning.
- cancelled skel_goal_b5 and skel_high_pass_b5: would fail at eval, test match 133037 has 0 GOAL events (evaluator max() on empty list). GOAL/HIGH PASS dropped from the skeleton table.

### Manuscript update written to source (2026-10-28)
`notes/paper_draft.md`: new Section 7.7 (nearest player, identity, skeleton
graph with tight and @1s, edges on other classes, B7 pending), B7/B8 in 6.2,
abstract extended, Section 9 taxonomy claim withdrawn, limitation 4 updated.
`manuscript.docx` rebuilt (192 paragraphs, 20 tables).
Doc replay queue now 20 text requests. Still needing LIVE operations after a
read: Section 7.7 insert (prose + 2 tables), B5 rows in 7.6's two tables,
protocol column in Section 5. Google Docs connector: `/mcp` -> select
"claude.ai Google Docs" -> browser OAuth as m.alkhudhayri2@gmail.com.

Seeds 1,2 submitted 2026-10-28 05:10 for: skel_header_b5, skel_header_b8, skel_header_b4, pff_b4_slots2, pff_b4 (10 runs). These are the configs the conclusions rest on.

## Seeds change the story (collected Wed 2026-10-28 12:31)
3 seeds: B4 field 84.3+-0.7 | B4 two-node 84.9+-0.5 | B4 skeleton 84.8+-0.4 | B8 skeleton 84.2+-1.2. B5 skeleton 86.6 (s0 only; s1,s2 running, ~14 h each).
=> For B4 the three representations TIE. "Every model improves when 21 players removed" was seed noise for B4; true for B2 (+7.4). Skeleton gives B4 nothing over the 2-node summary. The "skeleton is best" claim rests entirely on B5 seed 0. Manuscript, abstract, Section 9 and replay queue corrected accordingly; B5 marked pending.
B7 selector: header 82.9, OUT 45.6, FREE KICK 27.8, below the hard nearest-player rule on every class so far. Heuristic vindicated.
B5 remaining classes: PASS 81.4, CROSS 61.9, TACKLE 42.7, FREE KICK 23.9, all below field/B3.

## Google Doc synced (Wed 2026-10-28, account back on m.alkhudhayri2@gmail.com)
Found that redundancy cuts 1-8 and the long label-sourcing clause had been applied
to the Doc BY HAND since my last write (replacement text present, anchors gone).
Treated the live Doc as base. Applied in three guarded calls: 7 text edits (all
rebuilt from the corrected 3-seed paper_draft.md, after catching that the queued
abstract/Section-9 entries still carried the stale "every model improves" wording);
Section 7.7 prose + HEADING_3 + bold reset; replaced the Section 5 protocol table
(6x4, with PFF column and Label-source row), the 7.6 ladder (9x6, with B5) and the
7.6 significance table (8x5, with B5); inserted 7.7's two tables (5x4 nearest-player,
9x8 skeleton, B5 cells filled with 81.4/61.9/42.7/23.9). `dedup_doc_replay.json` is
now obsolete. paper_draft.md and manuscript.docx rebuilt to match.

## 'manuscript' Google Doc updated (Wed 2026-10-28)
The doc the user presented, id `162Q8oqPLOiwQQ1jM5jQjnY2eHjaxKL7DyQ6sdKFkNcw`
(title "manuscript"), is the 8-page summary uploaded before this week's work.
Added a new Section 6 "Results this week" in the summary register: to-do items
done, 3-seed table, nearest-player table, identity slots, edges on other classes,
skeleton-graph table (8 classes x B3/B4/B5/B6/B8 + best field), B7 selector.
Renumbered "What we conclude" -> 7 (extended with this week's advice) and "Open
items" -> 8 (two bullets rewritten). Removed the presentation "To Do's" paragraph
and a duplicated stub line, both now obsolete. Three guarded calls, all clean.
Note: local `notes/summary_8pp.md` is now BEHIND this doc (its Section 7 is the
older "extension" draft). The two Google Docs are the sources of truth.

## All runs finished (collected Sun 2026-11-01 16:44). Queue empty.
B5 CTR-GCN skeleton seeds: 86.6 / 86.2 / 85.9 = **86.2 +- 0.3**. Non-overlapping
with B4 skeleton 84.8 +- 0.4, B4 two-node 84.9 +- 0.5, B8 84.2 +- 1.2. CTR-GCN on
the nearest player's skeleton is the best detector in the project at three seeds.
B7 selector vs B5 nearest-rule, same body: HEADER -3.7, PASS -2.7, CROSS -10.9,
SHOT +1.4, THROW IN 0.0, OUT -0.5, TACKLE +0.6, FREE KICK +3.9. Loses on every
class with enough data; the "helps when actor is ambiguous" idea does not hold.
Nearest-player rule stands everywhere.
Both Google Docs and paper_draft.md updated to the settled wording. Summary doc seeds
table B5 row filled (86.6 / 86.2 / 85.9, 86.2 +- 0.3). Nothing pending.

## 2026-11-01 evening: new experiments (joint multi-class + two-level B9)
**Finding: every run so far trained on CPU.** The osl env has torch 2.14+cu130, the
cluster driver is CUDA 12.8, so `torch.cuda.is_available()` was False on all 158 jobs
("NVIDIA driver on your system is too old" in every logs/train/*.out). Numbers are
unaffected (same math), only wall time (8-15 h for B5 skeleton). Fix: overlay venv
`/ibex/user/alkhudmk/envs/osl_gpu` (system-site-packages over osl, torch 2.9.1+cu128);
jobs/train.sh now uses it via PYBIN default. osl itself untouched (freeze backup at
envs/osl_freeze_2026-11-01.txt).

**Code**: models.py `num_out` on every model (joint multi-class head); B9_HierHyper
(frame Adaptive Hyper-GCN over 23 field nodes -> nearest player's hyperedge gives
relevance weights over the K=4 candidate skeletons; shared CTR-GCN per skeleton;
candidates propagate over their hypergraph; readout weighted bodies + frame context).
train.py: `--label ALL` (8 classes, one BCE head each, val = mean AP@1s over classes,
per-class threshold, per-class test scoring into summary["test"][class]);
`--graph hier` (features/ + skel_k4/ joined by hier_layout, 143 nodes x 21 feats,
~76 GB in RAM -> --mem=200G); `--no-frame` B9 ablation. Backups *.bak4.
Smoke (CPU, truncated games): b9 hier, b4 skeleton, b2 field pass end to end.
**Jobs**: jobs/submit_multiclass.sh (15 runs, names all_<graph>_<model>[_sX]).
Submitted 2026-11-01 ~19:10 (ids in logs/submit_multiclass_2026-11-01.txt): 54934345-56 =
all_field_b1,b2,b3,b4,b5,b6,b8 / all_skel_b4,b5,b6,b8 / all_skelk_b7; B9 hier
54934362 (s0), 54934363 (s1), 54934364 (noframe), --mem=118G (Ibex caps 120 GB/A100).
All with --constraint="v100|a100". GPU check (54934008, V100): b9 1.38 s/iter batch 64,
17.6 GB peak; b5 0.22 s/iter; b7 0.22 s/iter. Expect B5 skel ~30 min, B9 ~3 h of
training plus validation/test inference.
Results land in headers/runs/<name>/summary.json: summary["test"][class]["all"].

## 2026-11-02 11:50 joint multi-class results (12 baselines done, B9 resubmitted)
NOTE: manuscript numbers are summary["test"][cls]["thr"] (operating point, threshold
from validation), not ["all"]. Use thr for comparisons with earlier tables.
Out dirs: jobs ran with --out headers/runs/<name> from inside headers/, so outputs landed
in headers/headers/runs; moved to headers/runs/all_*. Submit script fixed (--out runs/..).

Joint 8-class training, test mean tight-avg mAP at operating point (thr), seed 0:
run              HEAD  SHOT  PASS  THRW  CROS   OUT  TACK  FREE  mean
all_field_b1     71.3  37.5  56.6  64.1  60.2  36.7  45.5  26.4  49.8
all_field_b2     81.9  68.8  84.9  80.2  83.4  54.6  55.8  39.1  68.6
all_field_b3     82.3  56.5  79.5  75.5  71.7  35.4  51.6  38.8  61.4
all_field_b4     86.3  53.1  86.1  75.3  79.3  51.1  51.2  36.0  64.8
all_field_b5     83.9  60.4  82.1  79.2  75.7  47.4  58.8  39.2  65.8
all_field_b6     84.0  57.6  80.9  77.7  79.4  50.9  50.9  33.5  64.4
all_field_b8     84.5  60.9  82.9  77.7  67.4  50.7  54.4  40.2  64.8
all_skel_b4      85.8  65.9  81.8  78.7  71.9  49.9  45.9  25.6  63.2
all_skel_b5      82.2  65.7  83.8  76.3  71.4  53.6  50.9  27.5  63.9
all_skel_b6      84.2  63.7  85.4  77.3  75.8  51.3  46.2  25.7  63.7
all_skel_b8      84.7  68.9  82.5  75.6  71.3  50.4  50.0  25.0  63.6
all_skelk_b7     80.4  62.8  81.2  73.6  75.4  51.9  48.7  29.2  62.9
"all" (no threshold) scores are 4-25 points higher (e.g. field_b4 SHOT all 78.5 vs thr
53.1): the F1-chosen per-class threshold is often too strict for mAP. Consider
reporting "all" as the mAP figure, or choosing the threshold on validation mAP.
vs single-class (thr, seed 0): HEADER field_b4 86.3 vs 83.4 (+2.9), field_b2 81.9 vs
73.4 (+8.5), skel_b4 85.8 vs 84.2 (+1.6); skel_b5 82.2 vs 86.6 (-4.4), skel_b6/b8 ~ -0.5.
SHOT 68.9 vs 60.3 best single; PASS 86.1 vs 83.8; THROW IN 80.2 vs 77.6; CROSS 83.4 vs
69.8; OUT 54.6 vs 59.4 (-4.8); TACKLE 58.8 vs 47.3; FREE KICK 40.2 vs 31.3.
Joint training helps most classes, field graph B2/B4/B5 lead; the skeleton input loses
its header edge for B5 under joint training.

B9 first attempt: loss NaN from it 1 (all three runs). Cause: inf-filled distances in
empty frames (no players / no candidates present -> softmax over all -inf) and cdist
backward at zero distance (nearest player compared with itself). Fixed in models.py
(_safe_dist, finite 1e4 fills); CPU test with empty frames gives finite loss and grads.
Resubmitted 2026-11-02 11:45: 54992259 (s0), 54992260 (s1), 54992261 (noframe).
B9 data load alone is ~30 min (hier layout, 76 GB); training ~2.5 h on V100.

## 2026-11-02 13:30 FDP-2022 (FIFA event feed) joined as a second label source
Archive FDP-2022-original-event-data.zip (repo root) -> /ibex/user/alkhudmk/fdp2022/
(64 games, Events.csv/json + Metadata.json; all rows in events_all.pkl, 544,820 events).
- match_id == our game ids (128068..133041): no id crosswalk needed.
- Clock: match_run_time_in_ms runs through the break; per-period UTC offset fitted
  in headers/fdp_crosswalk.py (modal fit of head-body events vs rule headers, 200 ms
  bins; 94.2% of 4,227 head events matched within 500 ms; 7 short periods use
  phase_start + the game's modal-minus-phase correction). -> fdp_crosswalk.json.
- Timing: FDP marks the contact. vs human headers on the final: median +8 ms, sd 74
  (PFF needed +167). SHIFT_MS = 0.
- HEADER = body_type "head" (pass/clearance/attempt/throwin only): 4,227 vs PFF 5,723;
  92% of FDP head events have a PFF header within 500 ms; FDP covers 87/139 human
  headers on the final (PFF covered ~all). PFF stays the fuller header label; FDP is
  the cleaner clock and brings classes PFF lacks.
- headers/fdp_labels.py: CLASSES (15): HEADER, PASS, CROSS, THROW IN, FREE KICK, CORNER,
  GOAL KICK, SHOT(attempt_at_goal), CLEARANCE, TACKLE, INTERCEPTION, AERIAL DUEL, BLOCK,
  FOUL(foul_against), GOAL. labels()/annot_dir()/write_annotations() as pff_labels.
  Annotation files written: /ibex/user/alkhudmk/fwc2022/fdp_annotations_<class>/.
  Split = the SNGAR split (same games), final held out as before.
- train.py `--source fdp` (FDP_CLASSES = 14 for --label ALL, GOAL dropped: 27 test
  events, some games 0); pff_eval.score_games(annot_dir=...).
- B0 rule vs FDP headers (10 test games): mean tight 43.7 +- 4.9, pooled AP 40.6,
  recall 94.0, precision 33.8 (fdp_b0/results.json). Lower precision than vs PFF
  (48.7) because FDP logs fewer headers, not because the rule changed.
FDP jobs submitted Mon Nov  2 01:13:25 PM +03 2026
13:30 "manuscript" Google Doc (162Q8oqP...): new section "7. This week: one model for all
classes, a two level graph, and the FIFA feed" inserted before the conclusion (old 7, 8
renumbered 8, 9): 7.1 joint training + Table 8 (12 runs x 8 classes, thr), 7.2 B9
description + Status paragraph (placeholder: replace with test numbers when s0 lands),
7.3 FDP feed + Table 9 (alignment checks), 7.4 Compute (CPU finding). notes/summary_8pp.md
not mirrored yet.
GitHub: no gh CLI on Ibex, ~/.ssh/id_ed25519 not registered with GitHub (publickey
denied), no token in env. Publishing to OpenSportsLab needs the user to register the key
or provide a token.
13:40 Release package built: /ibex/user/alkhudmk/fwc2022/release/ (FWC2022-PFF-events.json
12.4 MB, 87,939 events / FWC2022-FDP-events.json 13.2 MB, 94,617 events, both OSL v2
multi-class, position_ms from first ball sample, kickOff per period, split per game;
crosswalks, label code, README.md). Built by headers/package_labels.py.
Access: HF login is user "alkhudmk", not a member of OpenSportsLab (cannot push to the
org); GitHub: no key/token. Waiting on the user for org access or tokens.
13:45 HDF5 export added (package_labels.py to_h5): release/FWC2022-{PFF,FDP}-events.h5, one
group per game with label, timestamp_utc, position_ms, frame (nearest 50 Hz ball frame),
ball_half (in-play flag of that frame), kickoff_utc/kickoff_period; root games/splits.
Committed on opensportslib branch `alkhudmk/fwc2022-events` (commit 1934efa, folder
data/FWC2022-events/, 12 files). Not pushed: no GitHub credentials on Ibex. User pushes
with: git -C opensportslib push -u origin alkhudmk/fwc2022-events (or to their fork).
14:05 B9 quick (all_hier_b9_s0_quick, 3000 it, 1.8 h V100): thr HEADER 83.7 SHOT 65.5
PASS 82.1 THROW 74.5 CROSS 66.3 OUT 49.5 TACKLE 55.5 FREE 31.4 mean 63.6; all 88.2 71.6
87.2 81.9 82.5 59.8 66.2 44.4 mean 72.7. Level with skeleton baselines (all 72.0-72.5),
below field graph (74.7-77.2). Doc §7.2 "First result" paragraph written (replace when
full s0/s1/noframe land).
14:20 Pushed: https://github.com/MAlkhudhayri/opensportslib/tree/alkhudmk/fwc2022-events
(data/FWC2022-events/). PR link offered by GitHub: .../pull/new/alkhudmk/fwc2022-events.
14:25 Table 8 in the doc: B9 (3,000 steps) row appended; caption updated.
14:50 Merged dataset: headers/merge_skeleton_fdp.py -> release/FWC2022-skeleton-headers-x-FDP
.json (46 MB) / .h5 (48 MB): rule headers (11,435, FIFA player ids) + FDP rows of the 15
classes (90,390), matched by player+time (500 ms): 3,974/4,227 FDP headers matched,
3,867 same player; 3,969 rule headers matched. KEY FACT: the rule's player_id and FDP
from_player_id share the FIFA id namespace (32/32 on the final).
Committed 06150f2 (no Claude attribution, per user) and pushed to the fork branch
alkhudmk/fwc2022-events.
15:10 Labelled skeleton dataset (materialised): headers/build_skeleton_clips.py cuts, for
every merged-file row with a tracked actor (99.4% of FDP events; actor among the 4
nearest in skel_k4, followed by player id frame to frame), xyz [N,101,30,3] float16
(+-2 s at 25 fps, ball + 29 joints) + valid + the label columns -> release/clips/<gid>.h5
(gzip, ~21 MB/game, ~1.3 GB total; too big for GitHub -> Hugging Face). Building all 64
in the background (clips_build.log). Final: 1998/2015 events kept.
16:20 B9 FULL seed 0 (all_hier_b9_s0, 6000 it, 3.3 h V100, best val 0.794 at 6000):
thr HEADER 86.3 SHOT 65.8 PASS 85.1 THROW 79.3 CROSS 76.8 OUT 51.6 TACKLE 60.4 FREE 40.9
mean 68.3 (B2 68.6, field B5 65.8); all 90.1 77.6 87.8 81.7 87.9 63.5 68.8 52.5 mean 76.2
(B2 77.2, field B5 75.6). Best/tied on HEADER (86.3 = field B4; all 90.1 best of all),
TACKLE (60.4) and FREE KICK (40.9); B2 keeps SHOT, CROSS, OUT, THROW IN. Above every
skeleton model on every context class. s1 at 5000/6000; noframe still queued.
16:45 B9 seed 1 (all_hier_b9_s1): thr 84.4 66.2 84.2 76.4 73.7 49.8 58.5 41.2 mean 66.8;
all 89.7 78.0 87.4 81.4 88.7 64.7 68.5 53.5 mean 76.5. Two seeds: thr mean 67.6 +- 0.8,
all mean 76.4 +- 0.2; HEADER thr 85.4 +- 1.0, all 89.9 +- 0.2. noframe still queued.
Doc: user hand-edited section 7 (7.2 and 7.4 removed, Table 9 trimmed, stray "7"
heading before 8). Only Table 8's B9 row and caption were updated by me after that.

## 2026-11-15 catch-up: everything finished (queue empty)
B9 noframe ablation (uniform candidate weights, no frame context): thr 86.0 59.7 84.2
77.6 71.2 53.0 57.9 38.5 mean 66.0; all 89.9 73.3 86.5 79.7 80.5 62.1 69.1 44.2 mean 73.2.
vs B9 two seeds (all mean 76.4 +- 0.2): the frame layer adds +3.2 mean, mostly SHOT
(+4.5), CROSS (+7.8), FREE KICK (+8.8); headers unchanged (89.9 vs 89.9). So the frame
layer is what lifts the context classes; the body stream alone equals skeleton B4/B5.
FDP joint runs (14 classes, seed 0), mean thr | all, HEADER thr/all:
  fdp_field_b2   63.1 | 72.6  HEADER 74.7/85.9
  fdp_hier_b9_s0 62.0 | 72.0  HEADER 80.0/87.5   (best HEADER by 5 thr / 1.6 all)
  fdp_field_b8   61.7 | 70.9  HEADER 71.3/83.5
  fdp_field_b5   60.5 | 70.1  HEADER 73.6/85.2
  fdp_field_b4   59.5 | 70.2  HEADER 69.9/84.1
  fdp_skel_b4    59.9 | 69.4  HEADER 70.7/81.3
  fdp_skel_b5    57.6 | 67.9  HEADER 71.5/81.3
  fdp_skelk_b7   55.3 | 65.4  HEADER 69.4/78.9
FDP per class (all, B2): CORNER 99, THROW IN 96, CROSS 91, PASS 90, SHOT 89, GOAL 86,
HEADER 86, CLEARANCE 75, FREE KICK 72, BLOCK 62, AERIAL DUEL 53, TACKLE 50, FOUL 48,
INTERCEPTION 19. Same ordering as PFF: B2 best mean, B9 best headers, skeleton-only
models last. INTERCEPTION near floor for every model.
Open: B9 subsection placement in the doc (user hand-edited section 7); seeds for FDP runs.
15:40 Meeting brief for Silvio (reasoning behind each result) written as a Claude Doc:
https://claude.ai/artifact/9vEaWt4TmCx5b8pHAe5k8V  (9 sections: joint training, B2, skeleton
vs context classes with the actor-is-nearest table, B9 ablation, B7, the single-class ladder,
thr vs all, FDP vs PFF, expected questions). Key new number: FDP actor is the nearest player
95% HEADER, 97% PASS, 99% FREE KICK, 92% CROSS, 78% SHOT, 47% AERIAL DUEL, 31% TACKLE,
24% FOUL, 9% GOAL; nearest nose-ball at header frames median 0.44 m, <1 m 89%.
2026-11-16 Doc: new 7.4 "Why each result looks the way it does" (intro paragraph + Table 10,
16 rows: result | number | why) inserted before "8. What we conclude" in the manuscript doc.
Same content as the Claude Doc brief, condensed.
2026-11-16 Doc: Table 10 (FDP joint results, 14 classes x 8 models, thr, + train counts and both
means) inserted after Table 9 in 7.3; the why table renumbered to Table 11. Note: the user is
trimming section 7 by hand (7.4 heading currently reads "7.4 " and its intro paragraph is gone).
2026-11-17 CVPR-format paper: paper/main.tex (+ refs.bib, cvpr.sty, preamble.tex,
ieeenat_fullname.bst from the CVPR author kit), compiled with texlive/2022
(PATH=/sw/rl9c/texlive/2022/rl9_binary/install-tl-20221109/bin/x86_64-linux). 8 pages incl.
references, 9 tables, no figures. PDF: paper/main.pdf and notes/paper_cvpr_2026-11-17.pdf.
Title: "Who Owns the Event? Body and Context in Action Spotting from 3D Skeletal Tracking
of the 2022 FIFA World Cup". Covers: label circularity, PFF+FDP joins, 3 inputs, B0-B9,
single-class ladder with CIs, one-player/one-body, per-class skeleton, joint 8-class,
B9 ablation, FDP 14-class, actor-is-nearest table, mechanisms, threshold caveat.
Correction noted: single-class B8 was run on the skeleton only (85.1 seed 0, 84.2+-1.2),
never on the field graph; the meeting brief (Claude Doc) wrongly listed 85.1 as field B8.
2026-11-17 Paper PDF published as a private claude.ai page with the PDF attached:
https://claude.ai/artifact/EY5zhDecR48FDRNapuH3RG (paper.pdf). Direct Google Drive upload
failed: the Drive connector takes file bytes inline (base64, 168 KB for the 126 KB
compressed PDF), which exceeds what can be passed in one tool call from this session.
renamed 2026-11-17: paper title -> 'Benchmarking Modalities for Action Spotting AI4Sports' (tex, PDF, artifact page)
2026-11-17 author email set to mohammed.alkhuhdayri@kaust.edu.sa (as typed by the user; spelling differs from the surname 'Alkhudhayri', flagged). PDF recompiled, artifact republished.

## 2026-12-01 Video baseline on FDP (deadline 2026-12-04)
Goal: video action spotting on FDP-2022 to compare with our tracking results.
Data: KAUST-FRI/FDP-2022 revision `events` (gated, we have access): per game
FeedProgram.mp4 1080p 25fps (~6 GB), gar10.json = FIFA events mapped to the 10 SN-GAR
classes with SN-GAR priority (77,927 events), headers.json (4,079), synchronization.
Video positions = (timestamp_utc + annotation_offset_ms) - video UTC_time_start.
Pipeline: jobs/fdp_video_array.sh (56839827, 64 tasks, %12): download -> ffmpeg 398x224
25fps (4x realtime, ~35 min/game) -> /ibex/scratch/alkhudmk/fdp_video/224p/<gid>.mp4 +
.ok, delete 1080p. headers/build_fdp_video.py -> annotations_{train,valid,test}.json
(SN-GAR split, final held out: 44/9/10 games, 53,790/10,598/12,095 events).
Model: opensportslib E2E-Spot (rny008_gsm + GRU), config headers/configs/fdp_video_ocv.yaml
(video_ocv recipe: clip 100 @ 2 fps, mixup, 20 epochs, val mAP every 5 from epoch 4),
launcher jobs/train_video.sh (osl_gpu env, WANDB offline). Smoke config
fdp_video_smoke.yaml on the final only (smoke/annotations_*.json).
Tracking on the same labels: headers/gar10_labels.py (+ gar10_annotations_<class>/),
train.py --source gar10 (9 classes, GOAL dropped). Submitted gar10_field_b2/b4,
gar10_skel_b5/b4, gar10_hier_b9_s0 (56839944-48).
Drishya's reference (PFF/SN-GAR video, 10 epochs): avg mAP 62.82; Merey 100 epochs 65.16.
12:00 GPU queue: our 5 gar10 tracking jobs have Slurm start estimates of Dec 3 00:00-04:00
(all a100/v100 nodes planned by backfill); time limits cut to 5 h (8 h for b9) to help
backfill. Smoke video test will go to the debug partition (2 h). Spark option prepared:
spark/README.md, setup.sh, run.sh, fdp_video_spark(.smoke).yaml (paths via FDP_ROOT/RUN_ID);
data to rsync from Ibex: annotations + 224p (~11 GB). Scratch is the same filesystem as
/ibex/user (653 GB free, fdp_video at 77 GB during the transcode wave).
12:20 Array fix: hf_hub_download keeps repo layout (raw/games/Mxx/); first array (56839827)
failed at the mv for 63 games after downloading all of them (371 GB). Resubmitted as
56841915 (transcode only, %20): ~10 min/game on compute nodes; 41/64 done at 12:16.
Final 128083 done (286,150 frames). Smoke video job 56842725 queued on debug (Priority).
Spark: user installed Claude Code on the Spark; its key added to Ibex authorized_keys
(repaired a line-wrapped paste). setup.sh now picks python3.12 (no CUDA ARM wheels for 3.14).
224p sizes 230 MB..1.2 GB/game (bitrate varies), total ~35-45 GB, not 11 GB.
12:35 all 64 games transcoded to 224p (raw deleted); annotations complete for 63 games.
13:10 configs rewritten in canonical schema (components+topology+IO); smoke resubmitted
13:20 Dry run on login node OK: smoke train dataset (ActionSpotDataset, clips [100,3,224,398],
labels [100,11] incl. background, ~1 s/clip CPU decode) and whole-game eval dataset load.
Smoke job 56846285 (gpu, 1 h) + debug smoke 56842725 + full run 56846036 (12 h) queued; all read
the canonical configs now. Spark configs regenerated (spark/*.yaml) -> user must rsync spark/ again.
13:40 smoke OOM on V100-32GB at batch 8 x 100 frames (+mixup): configs now batch 2 with acc_grad_iter 4 (effective 8), eval batch 4; resubmitted
13:50 library asserts batch % acc_grad_iter == 0: acc_grad_iter splits the batch into micro-batches. Configs: batch 8, acc 4 (2 clips per forward). Smoke resubmitted.
13:55 acc_grad_iter accumulates ACROSS loader batches (e2e.py: loss/acc, step every acc batches), so batch 8 would still OOM. Final: batch 4, acc 2 (4 clips/forward, effective 8).
14:00 Smoke 56847235 (V100) finished end to end in 5 min: 2 epochs on 16k frames, valid mAP, test inference, library
table (Avg mAP 2.44, untrained model) and headers/score_video_preds.py on results_spotting_test.high_recall.json
(mean 2.7 over classes; use the high_recall file, the plain results JSON is empty after thresholding). Bridge validated.
Epoch of 160 clips = 70 s -> full epoch (5000 clips) ~35-45 min. 20 epochs would not fit the 12 h limit, and the
library's own recipe (default.yaml, video_ocv.yaml) and Drishya's SN-GAR run are 10 epochs, so configs set to
epochs 10, valid_map_every 1, base_num_valid_epochs 30 (library values). Cancelled 56846036 (20 ep) and 56842725
(debug smoke). Submitted 56848004 fdp_video_e2e_10ep (11 h, v100|a100), RUN_ID e2e_10ep ->
/ibex/user/alkhudmk/fdp_video_runs/ocv_e2e/rny008_gsm/e2e_10ep. Spark README/yaml updated (10 ep); user must rsync spark/.

## 2026-12-02
09:35 Video baseline DONE: job 56848004 (V100, 6 h 40 min, 10 epochs, ~32 min/epoch). Library table on test game
128083 (tolerances 0..4 s): mAP@0 12.8, @1 23.3, @2 26.2, @3 28.1, @4 29.2; "Avg mAP (across tolerances)" 23.9
(mean of 0..4 s), checkpoint criterion avg_mAP (1..4 s) 26.7. Best valid epoch 8 (23.9 valid). Per class AP@4s: PASS 63.2,
HIGH PASS 37.4, SHOT 37.7, CROSS 32.8, OUT 30.7, THROW IN 26.3, FREE KICK 19.0, HEADER 17.6, GOAL 15.4, TACKLE 12.3.
Per-game evaluator (score_video_preds.py on results_spotting_test.high_recall.json, 10 test games, GAR10 dirs):
tight-avg mAP PASS 45.2, SHOT 38.6, HIGH PASS 34.3, CROSS 32.3, OUT 28.7, THROW IN 24.3, FREE KICK 21.3, HEADER 17.6,
TACKLE 11.8; mean 28.2 over 9 classes (GOAL has no GAR10 annot dir). Output /ibex/user/alkhudmk/fdp_video_runs/ocv_e2e/score_test_10ep.
Alignment check (pred peak minus label, +-6 s window): medians -0.1 to -0.45 s for PASS/HEADER/CROSS/SHOT/THROW IN/OUT,
so the video labels are on the video clock correctly; the gap is model capacity/epochs, not an offset.
GAR10 tracking (9 classes, same labels/evaluator, mean tight-avg mAP thr/all): field B2 73.2/83.5, field B4 69.3/80.3,
skel B4 72.7/80.5, skel B5 67.8/78.2. HEADER: B2 76.4/87.0 vs video 17.6. B9 (56839948) trained all 6000 iters
(val AP@1s mean 0.853, best of all) but TIMEOUT at 9 h during test eval (data load alone 3.9 h). Added --eval-only to
train.py (loads best.pt + normalizer, one train game for shapes) and submitted 56909719 gar10_hier_b9_s0_eval (4 h, 118G).
09:55 Doc: section 7.5 + Table 12 (video vs tracking on GAR10) inserted before section 8; mirrored as Appendix D in notes/paper_draft.md. B9 eval job 56909719 running.
10:25 VIDEO RESULT VOID. The 224p transcodes are corrupt: every frame is magenta/green stripes (checked with cv2 and
with ffmpeg -> PNG; the 1080p source decodes fine). Cause: the Ibex ffmpeg modules (5.1.2, 6.1.1, 7.0.1, 8.0.1 all
tested) corrupt the SIMD yuv420p->yuv420p scaler path; any encoder (x264, mpeg4, lossless ffv1) gets garbage, decode+scale
to PNG is fine. Fixes verified on a 2 s snippet: scale flags bicubic+bitexact+accurate_rnd+full_chroma_int (module ffmpeg)
or PyAV (bundled ffmpeg). The 10-epoch run (23.9 mAP) trained on stripes, so it is not a video baseline. Doc section 7.5
must be corrected. jobs/fdp_video_array.sh: bitexact flags + stripe-fraction assert on 3 frames; old files moved to
/ibex/scratch/alkhudmk/fdp_video/224p_corrupt; array resubmitted (%16).
10:35 Doc 7.5 corrected (video numbers replaced by 'rerun', cause stated); mirror updated. Transcode array 56910180 submitted.
10:40 Full video run resubmitted as 56910xxx fdp_video_e2e_10ep_clean with --dependency=afterok on the transcode array; RUN_ID e2e_10ep_clean.
10:05 B9 GAR10 eval done (56909719, 25 min): thr mean 73.0 (B2 73.2), best HEADER 79.0 and TACKLE 51.9; all-mean 83.0 (B2 83.5).
Per class thr: PASS 87.3, HEADER 79.0, HIGH PASS 76.5, OUT 70.6, CROSS 74.4, THROW IN 91.0, SHOT 72.8, TACKLE 51.9, FREE KICK 53.1.
Transcode array 56910180 running 16 tasks since 09:57.
10:50 Doc Table 12: B9 hier column added and filled; B9 sentence in 7.5 updated.

## 2026-12-03
12:45 Clean video run DONE (56910207, V100, 5 h 29 min train + eval, best epoch 7 by valid mAP 39.9). Library test table
(tolerances 0..4 s): mAP 28.4 / 40.0 / 42.8 / 44.1 / 44.9; "Avg mAP" 40.0 (0..4 s), 42.9 over 1..4 s. Per class AP@4s:
PASS 87.7, HIGH PASS 60.0, CROSS 48.8, SHOT 46.2, THROW IN 45.6, OUT 41.7, FREE KICK 39.5, HEADER 36.6, GOAL 23.2, TACKLE 19.6.
Per-game evaluator (score_test_10ep_clean, 9 classes): PASS 77.1, HIGH PASS 55.2, CROSS 47.3, SHOT 47.1, THROW IN 44.7,
OUT 40.4, FREE KICK 36.3, HEADER 33.0, TACKLE 19.0; mean 44.5 (tracking field B2 73.2, B9 73.0, same labels and evaluator).
KEY: /ibex/user/alkhudmk/sngar-frames README = SoccerNet-GAR is a CLIP dataset (4.5 s windows centred on each event,
16 frames at 720p, 94,285 events) for group activity recognition; Merey/Drishya's 62.8-65.2 "video" table is E2E on those
event-centred clips (frames_npy inputs), i.e. classify+localise inside a window that always contains the event, not
full-game spotting. Our 40-45 is full-game spotting on continuous 224p video, a different and harder protocol.
12:55 CORRECTION to the KEY note above: the library docs (docs/tools/sngar-spotting.md) describe full-game SN-GAR spotting
releases (OpenSportsLab/SNGAR-Action-Spotting-Video, 28 GB, 398x224 mp4 per game + annotations; and -Tracking), and
Drishya's table is the E2E localization output, so their 62.8 is full-game spotting on PFF labels, not clip classification.
sngar-frames (clips) is the separate GAR classification set. Differences vs our run: labels (PFF vs FDP), games (SN-GAR has
48 WC games + 16 other matches), video source. Next: replicate on SNGAR-Action-Spotting-Video with the same recipe.
13:10 Doc 7.5 + Table 12 updated with the clean video numbers (per-game 44.5; library 40.0); mirror updated.
OpenSportsLab/SNGAR-Action-Spotting-Video is gated (manual approval), download refused for alkhudmk -> user must request access.
Its README: 64 games (48 WC 3812-3859 + 16 other 10502-10517), 398x224 at 29.97 fps, splits 45/9/10, valid 12,091 and test 13,689
events = EXACTLY our packaged PFF valid/test counts, so our PFF valid/test games are their valid/test games.
headers/build_pff_video.py -> /ibex/scratch/alkhudmk/fdp_video/annotations_pff_{train,valid,test}.json (44/9/10 games,
60,412/12,091/13,689 events) on our clean 224p videos; headers/configs/pff_video_ocv.yaml (save_dir ocv_e2e_pff);
submitted 57007584 pff_video_e2e_10ep (RUN_ID pff_10ep). Same recipe, PFF labels: if ~60 -> pipeline fine, FDP labels harder.
13:50 PFF run 57007584 est. start 22:42; spark/fdp_video_spark_pff.yaml added for a Spark run of the same job.

## 2026-12-04
04:20 PFF replication 57007584 had FAILED at launch on 2026-12-03 15:38 (check_config: annotation "labels" must be
{"action": {"type": "single_label", "labels": [...]}}, I wrote a plain list); not caught because the session dropped.
build_pff_video.py fixed, files regenerated, check_config passes, resubmitted as 57076624 pff_video_e2e_10ep.
04:40 PFF run 57076624 started 04:34 on gpu212-18 (V100); training proceeding; expected finish ~10:15 plus eval.
14:10 PFF-label video run DONE (57076624, V100, 04:34-10:22, best epoch 7). Library test table, tolerances 0..4 s:
mAP 34.2 / 50.2 / 53.0 / 54.1 / 55.0; "Avg mAP" 49.3 (0..4 s), 53.1 over 1..4 s. Per class AP@1s: PASS 88.7, CROSS 67.6,
HEADER 58.3, THROW IN 60.6, SHOT 52.4, OUT 45.9, FREE KICK 43.2, TACKLE 37.7, GOAL 24.6, HIGH PASS 23.1 (62 train events).
Drishya's SN-GAR 10-epoch run: 62.8 (excel), her printed table avg 60.6 with AP@1 PASS 90.4, HEADER 70.9, CROSS 84.4,
SHOT 70.8, GOAL 75.9, THROW IN 69.4, OUT 50.0, FREE KICK 52.8, TACKLE 34.7, HIGH PASS 14.4. So on our video: FDP labels
40.0 -> PFF labels 49.3 (labels worth ~9 points), remaining ~11 points to SN-GAR = video source/train set (their broadcast
29.97 fps with 16 non-WC matches; our 25 fps Program Feed). Largest per-class deficits: GOAL (24.6 vs 75.9), CROSS, SHOT,
HEADER; TACKLE and HIGH PASS are higher for us. Per-game scoring of the PFF run -> ocv_e2e_pff/score_test_pff.
14:25 PFF video per game (8 PFF classes with annot dirs; HIGH PASS/GOAL none): PASS 81.1, CROSS 66.5, THROW IN 59.6, HEADER 59.0,
SHOT 57.1, OUT 46.2, FREE KICK 45.6, TACKLE 39.9; mean 56.9 (tracking on PFF labels: B2 68.6, B9 68.3 thr).
Doc 7.5: control paragraph + Table 13 (AP@1s: FDP run / PFF run / Drishya SN-GAR) inserted before section 8; mirror updated.
14:40 Attribution fix: the pasted SN-GAR per-class table (avg 60.6, avg_mAP 65.2) is Merey's 100-epoch run; Drishya's 10-epoch run is the excel row (62.8, per-class Average mAP). Doc Table 13 header/caption and mirror corrected.
15:30 headers/score_tracking_library_metric.py: tracking candidates ("all" preds) rescored with the library's table metric
(compute_average_precision, tolerances 0..4 s at 25/12 fps). PFF labels, 8 classes, avg 0-4 s: field B2 75.2 (1-4 s 81.6),
B9 74.1 (80.1); Merey's 100-epoch SN-GAR video over the same 8 classes 65.2 (her columns are frame-based steps, i.e. no
stricter than ours). FDP labels, 9 classes: B2 82.7, B9 81.9 vs video 40.0. Per class vs Merey: tracking ahead on 7 of 8,
FREE KICK level (53.5 vs 54.2). Doc: Table 13 insertion had displaced the "8" of heading 8 (table landed after it); fixed.
Adding "one metric" paragraph + Table 14 to 7.5.
15:45 Doc 7.5: 'one metric' paragraph + Table 14 (Merey 100-epoch video vs B2/B9 on the library metric, PFF, 8 classes) inserted before section 8 and filled; mirror updated.
16:00 Library-metric rescoring, B4 (GCN, full edges). PFF 8 classes avg 0-4 s: field B4 72.3 (1-4 s 78.3), skel B4 70.3 (76.2).
FDP 9 classes: field B4 78.5 (82.1), skel B4 79.6 (83.0). Both above Merey's video 65.2 on PFF and video 40.0 on FDP.
