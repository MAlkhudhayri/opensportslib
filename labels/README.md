---
pretty_name: FDP 2022 — native video, TRACAB and FIFA events
language:
- en
tags:
- soccer
- sports
- multimodal
- video
- tracking
- opensportslib
---

# FDP-2022

This `events` branch contains all 64 FIFA World Cup Qatar 2022 matches. The three root manifests share the same original 1080p Program Feed and native TRACAB inputs. Raw FIFA event JSON Lines, CSV and metadata remain available for every match. No source media or native tracking bytes are changed.

## Manifests

| File / OpenSportsLib split | Matches | Annotations | Size | Scope |
| --- | ---: | ---: | ---: | --- |
| [all-classes.json](all-classes.json) / `all-classes` | 64 | 549,047 | 84.03 MB | All original FIFA event classes and the original secondary headers head |
| [gar10.json](gar10.json) / `gar10` | 64 | 77,927 | 9.69 MB | Ten GAR10 classes with priority rules |
| [headers.json](headers.json) / `headers` | 64 | 4,079 | 2.37 MB | FIFA source-confirmed head-to-ball contacts, including headed goals |

`all-classes.json` preserves 544,820 original FIFA event annotations under `action` and 4,227 original secondary `headers` annotations. Those legacy secondary annotations follow the original head-body tag, including ambiguous throw-in tags. Use `headers.json` for the current confirmed-header definition: 4,079 actions, including 27 headed goals. The all-class labels, timestamps and both original heads are retained for compatibility.

To keep manifests compact, a `source_event_id` refers to the original `event_id` in the game’s raw JSONL/CSV. Full FIFA records, including null fields, are stored once in the original event files rather than repeated inside every annotation. An event without `metadata` inherits its sample’s `metadata.event_metadata_default`; an event with `metadata` replaces that default. Estimated `timestamp_utc` values in the all-class view are retained.

## Game folders

Every folder from `games/M01/` through `games/M64/` follows this base structure; Completed H5 games additionally have the three files described below. The four native TRACAB files retain their original six-digit FIFA match ID and filenames; M01 uses `128084`, as shown below:

```text
games/M01/
  FeedProgram.mp4
  128084.dat
  128084_metadata.json
  128084_TF05_PMS.xml
  128084_TF08_PMS.xml
  events.jsonl
  events.csv
  events_metadata.json
  synchronization.json
  header_review.csv
  evidence.zip
```

The Program Feed video is named `FeedProgram.mp4` so additional video feeds can have distinct filenames in the same game folder. The first eight files contain byte-identical original FIFA inputs. The four TRACAB files preserve their original numeric filenames; video and event exports use consistent display names. `events.jsonl` is the original FIFA JSON Lines export with a descriptive extension. `synchronization.json` retains the calibration equations, observations and measured uncertainty. `header_review.csv` lists uncertain head-contact candidates. `evidence.zip` packages game-specific inspection evidence, derivation reports and original calibration/metadata snapshots; `index.json` inside each archive records every member’s size and SHA-256. A manifest evidence reference such as `games/M01/evidence.zip#evidence/frame_sync/pass9_detail.jpg` identifies an exact archive member to extract for inspection.

Only the three combined manifests are kept. Superseded per-match/pilot manifests, derived Parquet files, redundant tracking ZIPs, duplicate root mappings and loose inspection files are removed from the current tree. The original files and numerical synchronization results are preserved. `SHA256SUMS` covers current artifacts except itself and the standard Git attributes file.

## H5 tracking and reference UTC

**64 of 64 games completed.** Each completed game has the untouched source files `live_centroids.h5`, `live_joints.h5` and `live_ball.h5`, from OpenSportsLab/FWC2022-skeleton-headers at revision `54b91609a6e0f9993c08522e75df4058238d0a4c`. Input types `player_centroids_h5` and `player_joints_h5` both reference the same ball file. Files are processed one game at a time; local H5 downloads are removed only after destination checksums and all three manifests are verified.

Unmodified H5 `timestamp_utc` is the reference for completed games. Alignment matches player identities and trajectories to native TRACAB independently per playing period, using disjoint fitting and held-out windows. Actual UTC timestamps take precedence over source frame counters: dropped H5 captures and timestamp rounding are retained. The per-game `synchronization.json` and evidence archive record fits, residual distributions, source checksums, timestamp/identity coverage and reader checks.

The preceding per-period alignment description refers to the initial calibration; its period-specific mappings remain active only for matches not yet listed in [Header contact audit with one constant clock per input](#header-contact-audit-with-one-constant-clock-per-input). For those unaudited matches, video seeking may use the original video positions or the existing per-period equations. For audited matches, use the current whole-match video and native TRACAB origins in `synchronization.json`; the legacy per-period and drift equations are historical. Apply the per-game global annotation UTC transform described in [Global annotation UTC offset](#global-annotation-utc-offset) before deriving the video position from corrected UTC and the current video origin. Individual event records and H5 UTC remain unchanged. These residuals do not certify absolute UTC or physical-contact accuracy.

Raw `is_home` encoding is recorded per game in the descriptors: consumers must use the explicit team-ID mapping. Ball observations with all three XYZ coordinates equal to -1 are missing and must be masked. Source half labels are preserved but are not used for matching. All original source records, including gaps and records outside the playing periods, are retained.

Where native shootout centroids are absent, shootout UTC is explicitly marked as an extrapolation of the last measured period; this is not a measured shootout alignment. No missing native data is synthesized.

| Game | Fixture | Held-out absolute p95 by period (ms) | Maximum (ms) | UTC caveat |
| --- | --- | --- | ---: | --- |
| [M01](games/M01/synchronization.json) | Qatar - Ecuador | 1: 20.7; 2: 30.1 | 43.4 | Measured periods; global accuracy unverified |
| [M02](games/M02/synchronization.json) | Senegal - Netherlands | 1: 32.6; 2: 35.3 | 74.0 | Measured periods; global accuracy unverified |
| [M03](games/M03/synchronization.json) | England - IR Iran | 1: 23.9; 2: 35.6 | 57.5 | Measured periods; global accuracy unverified |
| [M04](games/M04/synchronization.json) | USA - Wales | 1: 20.8; 2: 27.7 | 41.2 | Measured periods; global accuracy unverified |
| [M05](games/M05/synchronization.json) | France - Australia | 1: 18.0; 2: 24.4 | 33.3 | Measured periods; global accuracy unverified |
| [M06](games/M06/synchronization.json) | Denmark - Tunisia | 1: 23.4; 2: 19.3 | 40.8 | Measured periods; global accuracy unverified |
| [M07](games/M07/synchronization.json) | Mexico - Poland | 1: 17.7; 2: 25.7 | 35.2 | Measured periods; global accuracy unverified |
| [M08](games/M08/synchronization.json) | Argentina - Saudi Arabia | 1: 34.0; 2: 31.3 | 74.4 | Measured periods; global accuracy unverified |
| [M09](games/M09/synchronization.json) | Belgium - Canada | 1: 23.6; 2: 26.2 | 54.5 | Measured periods; global accuracy unverified |
| [M10](games/M10/synchronization.json) | Spain - Costa Rica | 1: 19.1; 2: 28.3 | 42.7 | Measured periods; global accuracy unverified |
| [M11](games/M11/synchronization.json) | Germany - Japan | 1: 13.8; 2: 17.4 | 34.0 | Measured periods; global accuracy unverified |
| [M12](games/M12/synchronization.json) | Morocco - Croatia | 1: 33.3; 2: 41.8 | 58.0 | Measured periods; global accuracy unverified |
| [M13](games/M13/synchronization.json) | Switzerland - Cameroon | 1: 20.4; 2: 22.9 | 36.7 | Measured periods; global accuracy unverified |
| [M14](games/M14/synchronization.json) | Uruguay - Korea Republic | 1: 32.7; 2: 29.9 | 77.0 | Measured periods; global accuracy unverified |
| [M15](games/M15/synchronization.json) | Portugal - Ghana | 1: 15.3; 2: 22.0 | 41.7 | Measured periods; global accuracy unverified |
| [M16](games/M16/synchronization.json) | Brazil - Serbia | 1: 33.0; 2: 30.2 | 55.1 | Measured periods; global accuracy unverified |
| [M17](games/M17/synchronization.json) | Wales - IR Iran | 1: 31.8; 2: 28.4 | 54.2 | Measured periods; global accuracy unverified |
| [M18](games/M18/synchronization.json) | Qatar - Senegal | 1: 25.6; 2: 34.8 | 46.2 | Measured periods; global accuracy unverified |
| [M19](games/M19/synchronization.json) | Netherlands - Ecuador | 1: 16.8; 2: 19.8 | 33.2 | Measured periods; global accuracy unverified |
| [M20](games/M20/synchronization.json) | England - USA | 1: 32.9; 2: 33.2 | 40.9 | Measured periods; global accuracy unverified |
| [M21](games/M21/synchronization.json) | Tunisia - Australia | 1: 18.6; 2: 22.9 | 28.0 | Measured periods; global accuracy unverified |
| [M22](games/M22/synchronization.json) | Poland - Saudi Arabia | 1: 38.4; 2: 29.6 | 51.9 | Measured periods; global accuracy unverified |
| [M23](games/M23/synchronization.json) | France - Denmark | 1: 15.4; 2: 23.2 | 32.8 | Measured periods; global accuracy unverified |
| [M24](games/M24/synchronization.json) | Argentina - Mexico | 1: 31.5; 2: 33.6 | 211.6 | Measured periods; global accuracy unverified |
| [M25](games/M25/synchronization.json) | Japan - Costa Rica | 1: 22.3; 2: 30.3 | 84.7 | Measured periods; global accuracy unverified |
| [M26](games/M26/synchronization.json) | Belgium - Morocco | 1: 19.7; 2: 18.1 | 94.7 | Measured periods; global accuracy unverified |
| [M27](games/M27/synchronization.json) | Croatia - Canada | 1: 19.1; 2: 19.5 | 52.2 | Measured periods; global accuracy unverified |
| [M28](games/M28/synchronization.json) | Spain - Germany | 1: 23.7; 2: 24.2 | 74.3 | Measured periods; global accuracy unverified |
| [M29](games/M29/synchronization.json) | Cameroon - Serbia | 1: 40.7; 2: 19.8 | 95.0 | Measured periods; global accuracy unverified |
| [M30](games/M30/synchronization.json) | Korea Republic - Ghana | 1: 24.9; 2: 28.6 | 65.1 | Measured periods; global accuracy unverified |
| [M31](games/M31/synchronization.json) | Brazil - Switzerland | 1: 27.6; 2: 34.7 | 50.4 | Measured periods; global accuracy unverified |
| [M32](games/M32/synchronization.json) | Portugal - Uruguay | 1: 21.3; 2: 32.6 | 78.8 | Measured periods; global accuracy unverified |
| [M33](games/M33/synchronization.json) | Wales - England | 1: 24.2; 2: 21.1 | 57.0 | Measured periods; global accuracy unverified |
| [M34](games/M34/synchronization.json) | IR Iran - USA | 1: 22.8; 2: 20.2 | 33.3 | Measured periods; global accuracy unverified |
| [M35](games/M35/synchronization.json) | Ecuador - Senegal | 1: 18.2; 2: 17.8 | 39.9 | Measured periods; global accuracy unverified |
| [M36](games/M36/synchronization.json) | Netherlands - Qatar | 1: 21.2; 2: 25.5 | 54.7 | Measured periods; global accuracy unverified |
| [M37](games/M37/synchronization.json) | Australia - Denmark | 1: 18.5; 2: 27.0 | 61.6 | Measured periods; global accuracy unverified |
| [M38](games/M38/synchronization.json) | Tunisia - France | 1: 21.2; 2: 32.6 | 46.6 | Measured periods; global accuracy unverified |
| [M39](games/M39/synchronization.json) | Poland - Argentina | 1: 20.6; 2: 15.7 | 42.4 | Measured periods; global accuracy unverified |
| [M40](games/M40/synchronization.json) | Saudi Arabia - Mexico | 1: 23.5; 2: 31.8 | 55.4 | Measured periods; global accuracy unverified |
| [M41](games/M41/synchronization.json) | Croatia - Belgium | 1: 22.6; 2: 25.6 | 35.6 | Measured periods; global accuracy unverified |
| [M42](games/M42/synchronization.json) | Canada - Morocco | 1: 18.1; 2: 35.2 | 39.1 | Measured periods; global accuracy unverified |
| [M43](games/M43/synchronization.json) | Japan - Spain | 1: 13.4; 2: 16.8 | 33.6 | Measured periods; global accuracy unverified |
| [M44](games/M44/synchronization.json) | Costa Rica - Germany | 1: 18.3; 2: 40.0 | 65.7 | Measured periods; global accuracy unverified |
| [M45](games/M45/synchronization.json) | Ghana - Uruguay | 1: 30.9; 2: 24.7 | 60.3 | Measured periods; global accuracy unverified |
| [M46](games/M46/synchronization.json) | Korea Republic - Portugal | 1: 21.2; 2: 24.3 | 58.3 | Measured periods; global accuracy unverified |
| [M47](games/M47/synchronization.json) | Serbia - Switzerland | 1: 24.9; 2: 29.5 | 91.7 | Measured periods; global accuracy unverified |
| [M48](games/M48/synchronization.json) | Cameroon - Brazil | 1: 18.2; 2: 34.5 | 56.2 | Measured periods; global accuracy unverified |
| [M49](games/M49/synchronization.json) | Netherlands - USA | 1: 14.8; 2: 25.8 | 35.5 | Measured periods; global accuracy unverified |
| [M50](games/M50/synchronization.json) | Argentina - Australia | 1: 18.5; 2: 21.9 | 35.0 | Measured periods; global accuracy unverified |
| [M51](games/M51/synchronization.json) | England - Senegal | 1: 23.4; 2: 21.0 | 46.9 | Measured periods; global accuracy unverified |
| [M52](games/M52/synchronization.json) | France - Poland | 1: 23.2; 2: 31.2 | 52.7 | Measured periods; global accuracy unverified |
| [M53](games/M53/synchronization.json) | Japan - Croatia | 1: 15.6; 2: 25.1; 3: 23.4; 4: 24.2 | 40.2 | Shootout extrapolated; unverified |
| [M54](games/M54/synchronization.json) | Brazil - Korea Republic | 1: 18.1; 2: 19.7 | 138.2 | Measured periods; global accuracy unverified |
| [M55](games/M55/synchronization.json) | Morocco - Spain | 1: 26.3; 2: 22.7; 3: 17.2; 4: 35.2 | 73.7 | Shootout extrapolated; unverified |
| [M56](games/M56/synchronization.json) | Portugal - Switzerland | 1: 29.5; 2: 29.4 | 83.6 | Measured periods; global accuracy unverified |
| [M57](games/M57/synchronization.json) | Netherlands - Argentina | 1: 20.2; 2: 93.4; 3: 27.9; 4: 18.4 | 572.8 | Shootout extrapolated; unverified |
| [M58](games/M58/synchronization.json) | Croatia - Brazil | 1: 21.5; 2: 14.8; 3: 19.3; 4: 60.5 | 174.7 | Shootout extrapolated; unverified |
| [M59](games/M59/synchronization.json) | England - France | 1: 19.8; 2: 41.3 | 187.5 | Measured periods; global accuracy unverified |
| [M60](games/M60/synchronization.json) | Morocco - Portugal | 1: 26.2; 2: 26.6 | 32.8 | Measured periods; global accuracy unverified |
| [M61](games/M61/synchronization.json) | Argentina - Croatia | 1: 39.2; 2: 33.5 | 70.5 | Measured periods; global accuracy unverified |
| [M62](games/M62/synchronization.json) | France - Morocco | 1: 26.7; 2: 32.5 | 97.2 | Measured periods; global accuracy unverified |
| [M63](games/M63/synchronization.json) | Croatia - Morocco | 1: 23.4; 2: 20.6 | 51.9 | Measured periods; global accuracy unverified |
| [M64](games/M64/synchronization.json) | Argentina - France | 1: 23.1; 2: 39.2; 3: 21.7; 4: 48.9 | 75.8 | Shootout extrapolated; unverified |

## Native TRACAB loading

Each active tracking input uses `type: tracking_tracab` with `path`, `metadata_path`, `tf05_path` and `tf08_path`: one DAT, one metadata JSON and two distinct XML feeds. Native source FPS, frame IDs, coordinates and unknown fields remain intact. Games awaiting H5 processing retain the existing calibrated video clock. Completed games use H5-reference anchors and separate video-to-UTC equations described above. None of the four native source files is rewritten.

Use OpenSportsLib commit [b6dff3cb5fe2cb18c9ed049a41b5189b40108270](https://github.com/OpenSportsLab/opensportslib/commit/b6dff3cb5fe2cb18c9ed049a41b5189b40108270), or a later version containing [native per-period clock support](https://github.com/OpenSportsLab/opensportslib/pull/93). Older native readers do not apply this rate correction. The change passed 658 local tests and CI.

```python
from opensportslib.tools.hf_transfer import download_dataset_split_from_hf

download_dataset_split_from_hf(
    repo_id="KAUST-FRI/FDP-2022",
    revision="events",
    split="headers",  # or "all-classes" or "gar10"
    download_format="json",
    output_dir="fdp2022",
)
```

The OpenSportsLib transfer includes each referenced DAT and its JSON/TF05/TF08 companions. Configure the tracking modality as `tracking_tracab`. Raw event exports, calibration and evidence sidecars can be fetched separately. A local feature cache created by a model is not a hosted tracking input.

## Synchronization and source limits

**Global frame accuracy is not certified.** All existing annotation frame indices, timestamps, reviewed overrides and numerical uncertainty values are retained. Measured residuals apply to inspected contacts, not the whole match; unreviewed events, camera shots and replays remain unverified. UTC uses the source H5 reference for completed games; remaining games retain their prior estimated UTC until processed. Each sample’s `metadata.synchronization` and game’s `synchronization.json` retain the measurements and scope.

Native shootout tracking remains absent for M53, M55, M57, M58 and M64. Those missing records are not synthesized. The raw DAT retains native gaps and complete supplied observations. The native clock equations match the preceding fitted equations within 0.001 ms before integer timestamp rounding; that migration check is not a new physical-contact accuracy measurement.

## Annotation definitions

GAR10 has PASS, HEADER, HIGH PASS, OUT, CROSS, THROW IN, SHOT, PLAYER SUCCESSFUL TACKLE, FREE KICK and GOAL. Its priority is GOAL > FREE KICK > THROW IN > PLAYER SUCCESSFUL TACKLE > HEADER > SHOT > CROSS > OUT > HIGH PASS > PASS, with one label per video frame. FIFA-derived HIGH PASS, TACKLE and OUT remain documented proxies; OUT is derived from native boundary crossings and compatible restarts. Full mapping rules and parameters are embedded in `gar10.json` metadata. Supporting per-game derivation records are inside `evidence.zip`.

The confirmed header manifest uses explicit FIFA `body_type: head` on passes, clearances and attempts at goal, without GAR10 priority filtering. The original CSV and JSON agree on these fields. Of 2,330 won aerial duels, 382 support existing headed actions and are not counted again; the remaining 1,948 are listed in the game-local `header_review.csv` files and archived candidate annotations. They report ball contact but not its body part and are not labelled confirmed HEADER. The 148 contradictory head-tagged throw-ins are retained in the raw files and archived anomaly reports. No SN-GAR annotations or cross-provider event matching are used to create these FIFA annotations.

## Provenance

The layout and compaction preserve all source inputs and resolved annotation semantics from revision [d56080ae8c4237cc2da796a5664840952c0c456d](https://huggingface.co/datasets/KAUST-FRI/FDP-2022/tree/d56080ae8c4237cc2da796a5664840952c0c456d). Prior global build/validation reports remain accessible at that immutable revision; game-specific evidence and calibration snapshots are packaged with each game. This cleanup updates the current `events` tree and retains repository history, the `main` branch and existing access settings.

<!-- ANNOTATION-CLOCK:START -->
## Global annotation UTC offset

Audited games declare one `sample.metadata.annotation_offset_ms` scalar, including explicit zero estimates. Consumers must compute **effective annotation UTC = stored `timestamp_utc` + this scalar** for every class. H5 UTC and all stored event dictionaries remain unchanged.

Reconstruct video positions as effective annotation UTC minus the current video input `UTC_time_start`. Stored `position_ms` and `frame_index` remain historical coordinates; adding the scalar directly to them is insufficient when the video origin changed. Readers must explicitly implement this contract. The inspected current OpenSportsLib reader paths do not implement this scalar. Declaring metadata does not change reader software or establish runtime application.

Offsets use only the alternating chronological training subset of unique supported header contacts. Held-out residuals remain independent. Source H5 breakpoint uncertainty is heuristic, not a calibrated confidence interval; event error, drift and period differences remain. Physical frame accuracy is not certified. The annotation-offset metadata alone does not modify source inputs, evidence ZIPs or synchronization files; separate modality-audit publications are documented independently.

| Game | Annotation offset (ms) | Training / held-out contacts | Held-out p95 / max after offset (ms) |
|---|---:|---:|---:|
| M01 | 0 | 25 / 24 | 60.0 / 60.0 |
| M02 | -20 | 30 / 29 | 292.0 / 360.0 |
| M03 | -50 | 30 / 29 | 102.0 / 150.0 |
| M04 | -20 | 42 / 41 | 80.0 / 160.0 |
| M05 | -10 | 24 / 24 | 130.0 / 150.0 |
| M06 | 0 | 33 / 32 | 60.0 / 100.0 |
| M07 | -40 | 39 / 39 | 82.0 / 120.0 |
| M08 | 0 | 31 / 31 | 90.0 / 140.0 |
| M09 | -20 | 26 / 25 | 76.0 / 80.0 |
| M10 | -20 | 21 / 20 | 81.0 / 100.0 |
| M11 | 0 | 36 / 36 | 145.0 / 220.0 |
| M12 | 10 | 22 / 21 | 90.0 / 90.0 |
| M13 | -19 | 37 / 36 | 115.5 / 341.0 |
| M14 | -10 | 36 / 36 | 50.0 / 50.0 |
| M15 | -20 | 24 / 23 | 76.0 / 100.0 |
| M16 | -60 | 20 / 20 | 100.0 / 100.0 |
| M17 | -20 | 43 / 42 | 60.0 / 100.0 |
| M18 | -20 | 29 / 28 | 73.0 / 100.0 |
| M19 | -20 | 34 / 33 | 60.0 / 60.0 |
| M20 | 0 | 24 / 23 | 40.0 / 60.0 |
| M21 | -20 | 47 / 46 | 80.0 / 120.0 |
| M22 | -20 | 27 / 26 | 55.0 / 60.0 |
| M23 | 40 | 29 / 29 | 168.0 / 200.0 |
| M24 | -20 | 27 / 27 | 94.0 / 120.0 |
| M25 | -20 | 25 / 24 | 80.0 / 80.0 |
| M26 | -20 | 25 / 25 | 36.0 / 60.0 |
| M27 | -20 | 32 / 32 | 78.0 / 100.0 |
| M28 | -20 | 30 / 30 | 40.0 / 60.0 |
| M29 | 0 | 35 / 35 | 66.7 / 80.0 |
| M30 | -20 | 44 / 44 | 80.0 / 120.0 |
| M31 | 20 | 25 / 25 | 132.0 / 140.0 |
| M32 | -40 | 35 / 35 | 80.0 / 100.0 |
| M33 | -20 | 26 / 25 | 40.0 / 80.0 |
| M34 | 20 | 32 / 31 | 80.0 / 80.0 |
| M35 | 50 | 34 / 34 | 271.0 / 350.0 |
| M36 | 20 | 19 / 18 | 83.0 / 100.0 |
| M37 | 20 | 61 / 60 | 180.0 / 200.0 |
| M38 | -20 | 20 / 19 | 80.0 / 80.0 |
| M39 | -20 | 26 / 25 | 60.0 / 80.0 |
| M40 | 20 | 45 / 44 | 117.0 / 240.0 |
| M41 | -20 | 29 / 29 | 60.0 / 80.0 |
| M42 | 0 | 28 / 27 | 140.0 / 140.0 |
| M43 | -20 | 24 / 24 | 77.0 / 101.0 |
| M44 | 0 | 27 / 26 | 40.0 / 60.0 |
| M45 | -70 | 28 / 28 | 70.0 / 190.0 |
| M46 | 10 | 30 / 29 | 50.0 / 90.0 |
| M47 | 0 | 31 / 30 | 40.0 / 60.0 |
| M48 | 20 | 27 / 26 | 80.0 / 100.0 |
| M49 | 20 | 37 / 36 | 125.8 / 160.0 |
| M50 | 0 | 26 / 25 | 108.0 / 140.0 |
| M51 | 20 | 25 / 25 | 76.0 / 140.0 |
| M52 | 10 | 26 / 25 | 70.0 / 70.0 |
| M53 | -20 | 55 / 54 | 107.6 / 120.0 |
| M54 | 10 | 20 / 19 | 112.0 / 130.0 |
| M55 | -20 | 33 / 32 | 60.0 / 60.0 |
| M56 | -80 | 26 / 25 | 132.0 / 180.0 |
| M57 | -20 | 37 / 37 | 60.0 / 80.0 |
| M58 | 0 | 32 / 32 | 140.0 / 160.0 |
| M59 | 0 | 34 / 34 | 60.0 / 120.0 |
| M60 | 20 | 31 / 30 | 60.0 / 80.0 |
| M61 | 20 | 23 / 22 | 60.0 / 1320.0 |
| M62 | 40 | 26 / 25 | 176.0 / 180.0 |
| M63 | -40 | 24 / 24 | 100.0 / 140.0 |
| M64 | 0 | 45 / 44 | 160.0 / 200.0 |

<!-- ANNOTATION-CLOCK:END -->

M59 E2619 source-attribution limitation: a post-fit diagnostic could not confirm the original expected England 8 Henderson identity in the crowded head/ball sequence. The original training residual of -320 ms remains in the all-contact statistics (61 video pairs; absolute maximum 320 ms, held-out maximum 40 ms). No replacement contact, source or eligibility change, trimming, refit or origin adjustment was made. This discrepancy is not established as a 320 ms physical clock error. The diagnostic and preservation proof are retained in `games/M59/evidence.zip` under `audit/header-offset/video-review/`, and the limitation is recorded in `games/M59/synchronization.json`.

M61 E5922 model-pairing limitation: both independent source reviewers localized the same first visible head contact, while the fixed tracking model selected a later head-supported candidate; the earlier candidate failed existing expected-head, competing-player and breakpoint-profile rules. The retained video residual is +1340 ms in the fit split (38 video pairs; all-contact maximum 1340 ms, held-out maximum 40 ms). Annotation all-contact and held-out maxima are 1320/1320 ms across 45 contacts under the declared +20 ms scalar. A uniform exact-record availability guard excluded E1713 for missing expected-player tracking rows; source observations stayed fixed and chronological splits were regenerated. Pre-gate counts/splits/scalar are superseded and preserved. No residual-based trimming, individual timestamp change or alternate-candidate promotion was made. This pairing ambiguity is not established as a 1340 ms physical clock error. The diagnostic, structural correction and preservation proofs are in `games/M61/evidence.zip` under `audit/header-offset/video-review/`; the limitation is also in `games/M61/synchronization.json`.

<!-- HEADER-OFFSET-AUDIT:START -->
## Header contact audit with one constant clock per input

H5 source UTC timestamps and all individual annotations remain unchanged. Each audited match replaces its earlier input clock calibration with one fixed-rate whole-match video origin and one native TRACAB frame-counter origin. Playing-period entries delimit source availability only; their anchors derive from the same native origin. H5 centroid, skeleton, and shared ball offsets are zero.

Every manifest header label is considered. Contacts without usable visual or trajectory evidence remain explicitly unverified. Fit and held-out residuals describe consistency of modelled ball trajectory changes and reviewed video frame ranges. Unknown source filtering, sensor latency, and absolute UTC accuracy prevent physical frame certification. A constant cannot remove residual drift or discontinuities; they remain reported. Existing event position_ms, frame_index, timestamp_utc, labels, and metadata are immutable.

Completed matches: 64/64. Reports and review images are retained in each game's evidence.zip under audit/header-offset/; synchronization.json contains the full fit and superseded historical calibration.

| Game | Headers reviewed | Video pairs | Native pairs | Video origin UTC | Native frame-zero UTC | Video held-out p95 / max (ms) | Native held-out p95 / max (ms) |
|---|---:|---:|---:|---|---|---:|---:|
| M01 | 51 | 41 | 49 | 2022-11-20 15:50:03.885000 | 2022-11-19 21:00:00.005000 | 141.0 / 160.0 | 20.0 / 20.0 |
| M02 | 61 | 44 | 59 | 2022-11-21 15:50:12.425000 | 2022-11-20 21:00:00.005000 | 59.0 / 60.0 | 20.0 / 20.0 |
| M03 | 61 | 51 | 55 | 2022-11-21 12:49:59.085000 | 2022-11-20 21:00:00.005000 | 20.0 / 40.0 | 14.0 / 20.0 |
| M04 | 87 | 65 | 82 | 2022-11-21 18:49:48.365000 | 2022-11-20 21:00:00.005000 | 20.0 / 40.0 | 20.0 / 20.0 |
| M05 | 48 | 39 | 46 | 2022-11-22 18:49:59.785000 | 2022-11-21 21:00:00.005000 | 22.0 / 40.0 | 20.0 / 20.0 |
| M06 | 69 | 55 | 64 | 2022-11-22 12:49:54.205000 | 2022-11-21 21:00:00.005000 | 108.0 / 120.0 | 20.0 / 21.0 |
| M07 | 80 | 68 | 70 | 2022-11-22 15:50:08.045000 | 2022-11-21 21:00:00.005000 | 20.0 / 60.0 | 20.0 / 20.0 |
| M08 | 66 | 52 | 61 | 2022-11-22 09:49:56.645000 | 2022-11-21 21:00:00.005000 | 40.0 / 40.0 | 20.0 / 20.0 |
| M09 | 52 | 48 | 50 | 2022-11-23 18:50:10.525000 | 2022-11-22 21:00:00.005000 | 20.0 / 40.0 | 20.0 / 40.0 |
| M10 | 42 | 32 | 40 | 2022-11-23 15:49:59.105000 | 2022-11-22 21:00:00.005000 | 25.0 / 40.0 | 1.0 / 20.0 |
| M11 | 75 | 63 | 69 | 2022-11-23 12:50:02.015000 | 2022-11-22 21:00:00.005000 | 80.0 / 90.0 | 20.0 / 20.0 |
| M12 | 46 | 39 | 42 | 2022-11-23 09:49:52.985000 | 2022-11-22 21:00:00.005000 | 42.0 / 60.0 | 20.0 / 21.0 |
| M13 | 75 | 64 | 70 | 2022-11-24 09:49:48.365000 | 2022-11-23 21:00:00.005000 | 20.0 / 20.0 | 20.0 / 20.0 |
| M14 | 74 | 63 | 72 | 2022-11-24 12:50:18.565000 | 2022-11-23 21:00:00.005000 | 20.0 / 40.0 | 20.0 / 20.0 |
| M15 | 50 | 40 | 45 | 2022-11-24 15:50:38.705000 | 2022-11-23 21:00:00.005000 | 21.0 / 40.0 | 20.0 / 20.0 |
| M16 | 44 | 33 | 39 | 2022-11-24 18:49:50.285000 | 2022-11-23 21:00:00.005000 | 40.0 / 40.0 | 20.0 / 20.0 |
| M17 | 89 | 74 | 81 | 2022-11-25 09:49:49.585000 | 2022-11-24 21:00:00.005000 | 24.0 / 40.0 | 20.0 / 20.0 |
| M18 | 57 | 47 | 56 | 2022-11-25 12:51:14.525000 | 2022-11-24 21:00:00.005000 | 56.0 / 80.0 | 0.0 / 20.0 |
| M19 | 67 | 59 | 66 | 2022-11-25 15:50:03.825000 | 2022-11-24 21:00:00.005000 | 20.0 / 40.0 | 8.0 / 20.0 |
| M20 | 51 | 43 | 45 | 2022-11-25 18:50:07.145000 | 2022-11-24 21:00:00.005000 | 20.0 / 40.0 | 20.0 / 20.0 |
| M21 | 100 | 68 | 91 | 2022-11-26 09:49:58.325000 | 2022-11-25 21:00:00.005000 | 27.0 / 40.0 | 20.0 / 20.0 |
| M22 | 56 | 40 | 50 | 2022-11-26 12:50:13.085000 | 2022-11-25 21:00:00.005000 | 20.0 / 20.0 | 20.0 / 20.0 |
| M23 | 60 | 48 | 55 | 2022-11-26 15:50:03.705000 | 2022-11-25 21:00:00.005000 | 40.0 / 60.0 | 20.0 / 20.0 |
| M24 | 55 | 44 | 53 | 2022-11-26 18:50:16.845000 | 2022-11-25 21:00:00.005000 | 40.0 / 60.0 | 20.0 / 20.0 |
| M25 | 49 | 41 | 49 | 2022-11-27 09:50:29.505000 | 2022-11-26 21:00:00.005000 | 20.0 / 20.0 | 20.0 / 40.0 |
| M26 | 51 | 40 | 50 | 2022-11-27 12:56:13.265000 | 2022-11-26 21:00:00.005000 | 61.0 / 80.0 | 20.0 / 20.0 |
| M27 | 67 | 57 | 63 | 2022-11-27 15:50:22.805000 | 2022-11-26 21:00:00.005000 | 20.0 / 20.0 | 20.0 / 40.0 |
| M28 | 61 | 54 | 60 | 2022-11-27 18:50:06.265000 | 2022-11-26 21:00:00.005000 | 34.0 / 60.0 | 20.0 / 20.0 |
| M29 | 75 | 58 | 69 | 2022-11-28 09:49:48.925000 | 2022-11-27 21:00:00.005000 | 20.0 / 20.0 | 20.0 / 20.0 |
| M30 | 90 | 72 | 87 | 2022-11-28 12:50:07.285000 | 2022-11-27 21:00:00.005000 | 40.0 / 120.0 | 20.0 / 20.0 |
| M31 | 52 | 42 | 47 | 2022-11-28 15:51:33.325000 | 2022-11-27 21:00:00.005000 | 40.0 / 40.0 | 20.0 / 20.0 |
| M32 | 72 | 58 | 69 | 2022-11-28 18:49:47.485000 | 2022-11-27 21:00:00.005000 | 20.0 / 100.0 | 20.0 / 20.0 |
| M33 | 55 | 44 | 50 | 2022-11-29 18:50:09.505000 | 2022-11-28 21:00:00.005000 | 40.0 / 120.0 | 16.0 / 20.0 |
| M34 | 66 | 47 | 62 | 2022-11-29 18:50:15.785000 | 2022-11-28 21:00:00.005000 | 38.0 / 40.0 | 10.0 / 20.0 |
| M35 | 70 | 58 | 63 | 2022-11-29 14:50:14.685000 | 2022-11-28 21:00:00.005000 | 32.0 / 40.0 | 20.0 / 20.0 |
| M36 | 39 | 32 | 36 | 2022-11-29 14:50:05.585000 | 2022-11-28 21:00:00.005000 | 40.0 / 40.0 | 20.0 / 20.0 |
| M37 | 123 | 110 | 116 | 2022-11-30 14:50:26.065000 | 2022-11-29 21:00:00.005000 | 40.0 / 60.0 | 20.0 / 21.0 |
| M38 | 44 | 25 | 37 | 2022-11-30 14:50:17.565000 | 2022-11-29 21:00:00.005000 | 29.0 / 40.0 | 20.0 / 20.0 |
| M39 | 51 | 43 | 51 | 2022-11-30 18:50:18.425000 | 2022-11-29 21:00:00.005000 | 40.0 / 60.0 | 20.0 / 20.0 |
| M40 | 92 | 71 | 85 | 2022-11-30 18:50:07.905000 | 2022-11-29 21:00:00.005000 | 46.0 / 200.0 | 19.0 / 20.0 |
| M41 | 60 | 50 | 54 | 2022-12-01 14:50:59.805000 | 2022-11-30 21:00:00.005000 | 36.0 / 40.0 | 0.0 / 20.0 |
| M42 | 57 | 49 | 49 | 2022-12-01 14:51:08.005000 | 2022-11-30 21:00:00.005000 | 40.0 / 40.0 | 20.0 / 20.0 |
| M43 | 48 | 44 | 47 | 2022-12-01 18:50:34.765000 | 2022-11-30 21:00:00.005000 | 20.0 / 80.0 | 20.9 / 21.0 |
| M44 | 56 | 48 | 51 | 2022-12-01 18:50:22.705000 | 2022-11-30 21:00:00.005000 | 20.0 / 40.0 | 16.2 / 20.0 |
| M45 | 60 | 47 | 56 | 2022-12-02 14:50:14.205000 | 2022-12-01 21:00:00.005000 | 20.0 / 20.0 | 20.0 / 20.0 |
| M46 | 60 | 53 | 58 | 2022-12-02 14:50:03.045000 | 2022-12-01 21:00:00.005000 | 20.0 / 20.0 | 12.0 / 21.0 |
| M47 | 70 | 50 | 60 | 2022-12-02 18:49:54.245000 | 2022-12-01 21:00:00.005000 | 20.0 / 20.0 | 20.0 / 20.0 |
| M48 | 56 | 43 | 52 | 2022-12-02 18:50:01.565000 | 2022-12-01 21:00:00.005000 | 40.0 / 40.0 | 20.0 / 20.0 |
| M49 | 75 | 61 | 71 | 2022-12-03 14:50:01.705000 | 2022-12-02 21:00:00.005000 | 20.5 / 40.0 | 20.0 / 20.0 |
| M50 | 54 | 41 | 50 | 2022-12-03 18:49:45.905000 | 2022-12-02 21:00:00.005000 | 24.0 / 100.0 | 16.0 / 20.0 |
| M51 | 57 | 46 | 48 | 2022-12-04 18:50:08.505000 | 2022-12-03 21:00:00.005000 | 20.0 / 21.0 | 20.0 / 20.0 |
| M52 | 52 | 44 | 50 | 2022-12-04 14:49:48.855000 | 2022-12-03 21:00:00.005000 | 49.0 / 50.0 | 16.0 / 20.0 |
| M53 | 114 | 97 | 108 | 2022-12-05 14:50:00.545000 | 2022-12-04 21:00:00.005000 | 33.0 / 40.0 | 20.0 / 21.0 |
| M54 | 42 | 35 | 38 | 2022-12-05 18:49:54.905000 | 2022-12-04 21:00:00.005000 | 84.0 / 260.0 | 20.0 / 20.0 |
| M55 | 70 | 56 | 63 | 2022-12-06 14:50:08.605000 | 2022-12-05 21:00:00.005000 | 33.0 / 60.0 | 20.0 / 20.0 |
| M56 | 52 | 43 | 50 | 2022-12-06 18:49:49.775000 | 2022-12-05 21:00:00.005000 | 50.0 / 50.0 | 20.0 / 20.0 |
| M57 | 78 | 64 | 74 | 2022-12-09 18:50:03.745000 | 2022-12-08 21:00:00.005000 | 20.0 / 40.0 | 20.0 / 20.0 |
| M58 | 64 | 53 | 62 | 2022-12-09 14:49:58.985000 | 2022-12-08 21:00:00.005000 | 40.0 / 41.0 | 20.0 / 20.0 |
| M59 | 71 | 61 | 65 | 2022-12-10 18:50:14.965000 | 2022-12-09 21:00:00.005000 | 20.0 / 40.0 | 20.0 / 20.0 |
| M60 | 66 | 50 | 59 | 2022-12-10 14:50:00.385000 | 2022-12-09 21:00:00.005000 | 20.0 / 20.0 | 20.0 / 20.0 |
| M61 | 47 | 38 | 42 | 2022-12-13 18:49:47.865000 | 2022-12-12 21:00:00.005000 | 22.0 / 40.0 | 20.0 / 20.0 |
| M62 | 53 | 42 | 50 | 2022-12-14 18:49:08.165000 | 2022-12-13 21:00:00.005000 | 240.0 / 440.0 | 20.0 / 21.0 |
| M63 | 52 | 40 | 47 | 2022-12-17 14:50:00.065000 | 2022-12-16 21:00:00.005000 | 44.0 / 120.0 | 18.0 / 20.0 |
| M64 | 92 | 71 | 87 | 2022-12-18 14:49:47.505000 | 2022-12-17 21:00:00.005000 | 40.0 / 60.0 | 20.0 / 20.0 |

<!-- HEADER-OFFSET-AUDIT:END -->

## Camera 1 video

Camera 1 and Program Feed are separate video inputs named `Camera 1` and `Program Feed`. For visually calibrated matches, Camera 1 UTC starts are estimated from matched live shots using the existing Program Feed UTC reference. Other matches retain the unverified same-start assumption. Source video properties are measured per file.

The current OpenSportsLib localization reader expects exactly one video input per sample and does not yet select by name; a reader update or a single-camera view of the manifest is required.

## Camera 1 visual synchronization

Camera 1 has an estimated single UTC start for 64 of 64 matches, calibrated against live Program Feed images. Calibrations use the existing Program Feed UTC clock; they do not independently verify absolute UTC. Camera start UTC is extrapolated from matched footage. A single start may leave residual timing errors or changes; see each game’s `camera1_synchronization.json` for match-specific evidence. Source video bytes are unchanged. Games without a validated estimate retain their previous explicitly unverified assumption.

Calibrated games: M01, M02, M03, M04, M05, M06, M07, M08, M09, M10, M11, M12, M13, M14, M15, M16, M17, M18, M19, M20, M21, M22, M23, M24, M25, M26, M27, M28, M29, M30, M31, M32, M33, M34, M35, M36, M37, M38, M39, M40, M41, M42, M43, M44, M45, M46, M47, M48, M49, M50, M51, M52, M53, M54, M55, M56, M57, M58, M59, M60, M61, M62, M63, M64.
