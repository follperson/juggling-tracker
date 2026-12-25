# Measuring accuracy

Measure detector quality and event-count quality separately. Three detections
in a frame can be three balls, three boxes on one ball, or background clutter.
Likewise, correct detections can still produce incorrect counts when live
analysis repeatedly reconstructs the same event.

## Event benchmark

Create a manifest alongside saved detection files and independently reviewed
labels. Paths are relative to the manifest, so the directory can move between
machines. Every `video` identity must be unique and match its label file.

```json
{
  "schema_version": "1",
  "split": "development",
  "clips": [
    {
      "video": "practice-01",
      "detections": "practice-01/detections.jsonl",
      "labels": "practice-01/labels.json",
      "label_source": "human_reviewed",
      "fps": 30,
      "frame_count": 1800,
      "detector": {"model": "juggletrack-v3", "imgsz": 640, "conf": 0.05}
    }
  ]
}
```

The label file uses the existing `VideoLabels` format:

```json
{
  "video": "practice-01",
  "runs": [{"start_t": 1.0, "end_t": 6.0, "catches": 12}],
  "drops": []
}
```

These are format examples, not reviewed footage or measured results. Inspect
the real video and count events before marking labels `human_reviewed`.
`oracle_events` derives events from Meschke trajectories using the same
downstream algorithm as predictions. It is useful diagnostically, but it is
not an independent event oracle. For a reference that does not use the
extractor, see the [flight reference check](#flight-reference-check). The
manifest's provenance flag records your
assertion of review; software cannot verify that a person reviewed a video.

```bash
uv run juggletrack benchmark data/benchmarks/development/manifest.json \
  --out outputs/benchmark-baseline.json
uv run juggletrack benchmark data/benchmarks/development/manifest.json \
  --realtime --out outputs/benchmark-live.json
```

Use `--config analysis-config.json` to supply any `AnalyzeConfig` fields;
unspecified fields retain shipped defaults. Reports include the complete
configuration, package version, source-code hash, manifest hash, and hashes of
each detection/label file. Record the detector model hash and inference
settings in the manifest's `detector` object when creating detections.
Report destinations must differ from every input, including symlink or hardlink
aliases. A report cannot replace its manifest, configuration, labels or detections.

Aggregate event scores use **all labeled runs** as the denominator. An
unmatched labeled run is a failure. Extra predicted runs and drop TP/FP/FN are
reported explicitly. Metrics with no applicable observations are `null` in the
aggregate, in each clip's offline scores and in the `juggletrack eval --out`
file, not a claimed perfect score. `eval` reports written by earlier versions
hold `1.0` there. In such a file, ignore the run fractions when `n_labeled_runs`
is 0, `drop_precision` when `drop_tp + drop_fp` is 0, and `drop_recall` when
`drop_tp + drop_fn` is 0.

### Timing catches against visible contact

A run can have the right total even when its predicted catches occur after the
balls have settled in the hands. To measure that error, add `catch_windows` to
the video label file for intervals you reviewed from start to finish. For each
successful reception, bracket the first contact on the source video clock.
Use the following frames to check that the hand retained the incoming ball.
A ball that brushes the fingers and falls supplies a negative example.

```json
{
  "video": "practice-01",
  "runs": [{"start_t": 1.0, "end_t": 6.0, "catches": 12}],
  "drops": [],
  "catch_windows": [
    {"start_t": 2.0, "end_t": 3.0, "catches": [
      {"earliest_t": 2.20, "latest_t": 2.24},
      {"earliest_t": 2.68, "latest_t": 2.72}
    ]},
    {"start_t": 4.0, "end_t": 4.5, "catches": []}
  ]
}
```

The second window records half a second of reviewed footage with zero catches.
Leave ambiguous or unreviewed footage outside the windows. A window includes
its start and excludes its end. Both endpoints of each contact bracket count.

`benchmark` reports each offline match with its arc ID and predicted time,
each extra prediction, and each missed bracket in `offline.catch_timing`.
Each prediction and bracket can match at most once. Simultaneous catches can
have overlapping brackets. The score compares timestamps directly on the source
clock. It cannot establish ball identity or measure live display latency.
The summary pools precision and recall over the reviewed windows. Use the
ordinary run and drop labels for the whole-recording scores above.

The offline benchmark and the video overlay read the same `catches[].t` from
`analysis.json`. Each row retains the counted `arc_id` and original
`crossing_t` and `crossing_x`. A `ball_motion` row gives the nearest observed
source `frame_idx` and `x`, and a `motion_interval_s` around the fitted
change in descent. A hand can receive a ball and move with it before that
change becomes visible. The interval describes support for the change in
ball motion. A `hand_line` row uses the original projection. Older files and
analyses run with `--no-estimate-contact-times` use the geometric clock when
the table is absent or null.

Use the same labels to measure contact timing on a saved analysis.

```bash
uv run juggletrack eval analysis.json labels.json --out contact-report.json \
  --catch-association-tolerance 0.14 --catch-diagnostic-tolerance 0.04
```

For a contact-only review, supply `catch_windows` and omit both `runs` and
`drops`. The result has `evaluation_scope: contact_only` and reports only
contact metrics. Explicit run or drop labels select the existing whole-video
evaluation. An explicit empty list declares that category empty throughout the
video. Within a catch window, an empty `catches` list declares that interval a
reviewed negative. Leave ambiguous intervals out of coverage.

Two measurements answer different questions.

- **Did the replay show a catch during first contact?** `catch_timing`
  matches reported times directly to reviewed brackets and counts strict
  matches, extra reports and missed references inside the reviewed windows.
- **Did a change in the reported time bring the same event closer to contact?**
  `catch_clock_comparison` pairs events to brackets once using their fitted
  landing times (`crossing_t`). For each pair it reports the signed distance of
  both the landing time and the replay time from the bracket. Negative values
  are early, positive values are late and zero falls inside the bracket.
  The diagnostic tolerance adds a second timing measure for the same pairs.

Choose both tolerances before comparing runs. Within each window, the
association tolerance sets the maximum distance from a landing time to a
bracket. The scorer pairs as many events as possible in time order, then
minimizes their summed distances. It keeps simultaneous contacts distinct,
using bracket midpoint, bounds and input index to order references, and
landing time and arc ID to order reports. Each overlapping set of admissible
time intervals is solved independently. Equal-cost paths within a set prefer
a match, then skipping a report, then skipping a reference. The report lists
unpaired events and missed references separately.

Review windows include the start and exclude the end. Each reference bracket
must fit entirely inside its window. Both timestamps carry their window index,
so a change in time can be followed across a boundary. The fixed comparison
uses the landing time for coverage and lists anchors outside coverage under
`outside_reviewed_windows`. The strict score uses the reported time for
coverage. Inspect source frames to decide whether two reports describe the
same ball or whether an unpaired report represents a false catch.

For the separate labeled-trajectory check, `scripts/flight_score.py --clock
reported` scores the actual replay timestamps against the flight references.
The default `--clock crossing` reproduces the earlier geometric comparison.
Pair by counted arc and labeled flight across both runs. For first-contact
accuracy use the original source-frame brackets and report the number of
visible receptions that had no corresponding counted event.

Scoring uses four constants from `src/juggletrack/eval/metrics.py`, and
`juggletrack eval` applies the same rules. A predicted run and a labeled run can
match only when their temporal IoU is above `RUN_MATCH_MIN_IOU` (0.1). Runs pair
greedily from the highest IoU down, each run at most once, and equal IoU goes to
the earlier start time. A matched run passes the boundary check at IoU of at least
`RUN_IOU_PASS` (0.9), and passes the catch check when its catch count is within
`CATCH_ERROR_PASS` (1) of the label. A predicted drop matches a labeled drop
within `DROP_TOL_S` (1.0 s). Drops pair one to one, with the most matches first
and the smallest total time error second. Reports do not record these constants,
so changing one changes what earlier reports mean.

Realtime mode feeds every frame, including empty frames, and flushes the tail.
It feeds the clock the detections were recorded with: a frame with detections
uses their `t`, an empty frame between two detected frames is interpolated
linearly, and empty frames before the first or after the last detected frame
step by `1 / fps`. On detected frames this is exactly the clock that
`live VIDEO --detections FILE` feeds for the same recording; on empty frames it
agrees with the decoder's timestamps to within rounding. The realtime analyzer
compares times against its clock with a 1 µs tolerance, so a clock that differs
by less than that does not change its output, as long as the detections keep
their own timestamps. On the 22 saved `meschke-val` sessions, `frame_idx / fps`
at each video's own rate gives the same state on every frame as the recorded
clock. A clock that differs by more can still change the emitted states. Two
examples are `frame_idx / 30` for 29.75 fps footage, and a Matroska remux, whose
timestamps are rounded to the millisecond. When a detector stamps its
detections with the clock, as `live` does without `--detections`, noise in that
clock reaches arc extraction, which this tolerance does not cover. This
decoder-free mode requires constant-rate
timestamps starting at zero; inconsistent timestamps, and detections in one
frame with different `t`, are rejected. For variable-rate footage, use the
existing `live VIDEO --detections FILE --no-display` path, which reads the
video's presentation timestamps. Realtime reports compare total catches to
labels and offline totals; they do not claim per-run IoU because the realtime
state does not expose completed run intervals.

Keep `development` and `holdout` manifests separate. Once a holdout influences
parameter selection it has become development data. Historical result JSONs
without source/configuration hashes should remain labeled historical.

## Event-core parity

A refactor or speedup of the event core should leave every result unchanged.
`scripts/event_core_parity.py` checks that on real footage. It runs
`analyze_detections` on every saved `detections.jsonl` under `outputs/` and
records a SHA-256 digest of each `SessionResult`. With `--realtime`, it also
replays the matching sessions frame by frame through `RealtimeAnalyzer` and
hashes every emitted state except the timing field. The replay feeds the clock
that live mode recorded: a frame with detections gets their timestamp, and an
empty frame gets the linear interpolation between its detected neighbours.
Frames before the first detection step back from it at the median frame
interval. `RealtimeAnalyzer` reacts to clock differences as small as one
floating-point step, so a replay on a reconstructed constant-rate clock can
report different counts. Take one snapshot before the change and one after it,
on the same machine:

```bash
uv run --no-sync python scripts/event_core_parity.py snapshot before.json \
  --realtime meschke-val/ --realtime-frames 900
# apply the change
uv run --no-sync python scripts/event_core_parity.py snapshot after.json \
  --realtime meschke-val/ --realtime-frames 900
uv run --no-sync python scripts/event_core_parity.py compare before.json after.json
```

`--realtime-frames 900` stops each replay after its first 900 frames, about
30 seconds of video, and finalizes the analyzer there. Over the sessions this
command selects, that replays about a quarter of the recorded frames, and the
`final` counts it records are the state at the cap, not the session totals. A
change that only shows up later in a session passes the capped check. Before
merging a change to `RealtimeAnalyzer`, take one pair of snapshots with
`--realtime-frames 0`, which replays every frame. `snapshot` exits with an
error and writes no file when it analyses no session, or when a `--realtime`
value ends up replaying no session, whether because it matches nothing under
`--root` or because `--max-detections` skipped every match or every match was
empty. It checks the match before the run starts, so a typo fails at once.

`compare` prints `PARITY OK` and the speed ratio, or names each session whose
digest or input changed and exits nonzero. When the two snapshots share no
session it compares nothing, says so and exits 2. Each snapshot records the source
hash of the package it imported and the git commit of the checkout that holds
it, so a baseline can come from an older checkout on `PYTHONPATH`. When both
snapshots record the same source hash, `compare` says so: matching digests then
show only that the run repeats. Digests depend on the platform's floating point and numpy
build. Never commit them as golden values or compare snapshots from different
machines. Realtime digests also depend on the harness version: snapshots taken
before the harness used the recorded clock do not match current ones, so take
both snapshots with the same copy of the script. The saved detections are
local, gitignored data, so CI does not run this check. A change that is meant
to alter results fails `compare` by design. In that case, review the
per-session run, catch and drop counts that each snapshot records instead.

## Flight reference check

`scripts/flight_score.py` compares the offline catch count with the flights
that the Meschke ball labels show. `juggletrack.eval.flight_reference` reads
those flights off each labelled ball's track. It fits no parabola and imports
nothing from the arc extractor or the event stages, so an extractor loss shows
up as a missed flight instead of cancelling out.

A flight is a labelled ball that rises from a low point to an apex and falls
back, where each swing is at least 10% of the clip's pattern height. The ball
lands when it comes back down to hand level, which is a quarter of the rise
above the low point. A flight counts when the labels show all of it and the
ball does not go on to the floor.

```bash
uv run --no-sync python scripts/flight_score.py flight-score.json
uv run --no-sync python scripts/flight_score.py controls.json \
  --only ss3_id_987 --controls
```

The first command scores every `<clip>/detections.jsonl` under
`outputs/meschke-val/post-hardening-2b` that has labels in
`data/raw/meschke/csv` and a video in `data/raw/meschke/videos`. Use `--root`,
`--csv-dir` and `--video-dir` for other locations. The video supplies fps and
frame size, and the report records its hash and frame count. The script prints one row per clip and writes a JSON report
with the hashes of the detections, labels and video, the source hash, and the
times of every missed flight and unmatched catch. It refuses a report path
that would replace an input, and two runs on the same inputs write identical
bytes.

Each row has these columns.

- `flights`: the reference flights that count.
- `catches`: the catches in the runs that `analyze_detections` kept.
- `matched`: the flights that got a catch. Matching is one to one. A catch can
  match a flight when it comes within 0.2 of that flight's own duration of the
  landing, and within 0.3 of the pattern width of the landing position. Both
  bounds follow the footage, so slow motion and real time are held to the same
  standard.
- `duplicates`: the catches on a flight that already has one. A flight that
  the labels do not show whole still lands once, so a second catch on it is a
  duplicate too.
- `unmatched`: the catches near no flight.
- `ignored`: the catches outside the labelled span, and the one catch on a
  flight that the labels do not show whole. These catches count neither for
  nor against.
- `missed`: the flights with no catch.
- `count_error`: `matched + duplicates + unmatched - flights`.
- `offset_s`: the median of catch time minus landing time over the matched
  pairs, in seconds. It is positive when the pipeline counts catches after the
  reference landings. A shift of the catch clock moves it long before it turns
  matched catches into unmatched ones. The totals leave it blank.
- `explained`: the flights with at least one extracted arc that is in flight
  at the apex time and passes within 0.1 of the pattern height of the apex.
  This column judges the extractor alone. `repeated` counts the flights with
  more than one such arc.

The flight count must not depend on the 10% threshold. The script repeats the
count at 5%, 15%, 20% and 30%. When the five counts differ by more than 3%, the
row says `FLAGGED` and stays out of the `TRUSTED` totals. Patterns that mix
high throws with low passes are flagged, and so are clips where a held ball
drifts in the hand.

With `--controls`, the scorer deletes every tenth catch, duplicates every
tenth catch, and shifts every catch two seconds later. For the shift, read
`clips.<clip>.controls.shift_2s.displacement`. Of the originally matched
catches, `same_reference` retained their flight, `different_reference` went
to another flight, and `lost` no longer matched a complete flight.
`newly_matched` counts previously uncounted catches that gained a match.

The `pairs` array follows the original catch order. It gives each catch's
time, verdict and selected reference-flight index before and after the shift.
Indices refer to the full flight list for that clip. Ignored, duplicate and
unmatched verdicts have a null index. Equally good one-to-one assignments
can exist, so interpret the indices as the solver's choices. The CLI prints
the counts per clip and across all clips, including flagged clips.

On 2026-11-22 the default root gave 1,485 flights and 1,041 catches over 22
clips, with 1,016 flights matched. Six clips were trusted, with 501 flights
and 344 matched. On `ss3_id_016` the labels show 177 flights, the extractor
explains 53 of them, and the pipeline counts 41 catches.

On 2026-12-21, with each flight seeded from its own apex, the same root gave
1,305 catches and 1,273 of 1,485 flights matched, with one duplicate and 13
unmatched catches. Without that change the counter matched 1,160, with two
duplicates and eight unmatched. The six trusted clips matched 498 of 501 with one
unmatched catch, up from 487 of 501 with one. On `ss3_id_016` the extractor
explains all 177 flights. No clip matched fewer flights than before. The
unmatched catches are all on flagged clips except one on `ss3_id_987`. Four of them
are on `ss531_id_989`, which had none before. See
[the tuning record](parameter-tuning.md#flight-seeding-the-witness-margin-and-drop-timing).

Limits:

- The check counts flights, not human-reviewed catches. Release-grade accuracy
  claims still need human-reviewed labels.
- A flagged clip has no dependable flight count. Sixteen of the 22 clips are
  flagged, most of them multi-height patterns.
- The Meschke clips were also used for tuning, so they are development data
  and not a holdout.
- The scorer sees only the time and x position of a catch. A catch that is
  late by about one landing interval of the same hand looks like a catch of
  the next flight. A 2 s shift is that close on `ss3_id_016` and on the `ss42`
  clips, so a shift can leave the matched count unchanged. Inspect the paired
  reference indices to see which catches were reassigned. Median offset
  describes only the pairs selected on each pass.
- The pipeline's hand line and the reference hand level are different heights,
  and the 0.2 time bound absorbs the difference. A change that moves catch
  times by less than that bound leaves the counts alone and shows only in
  `offset_s`.
- A one-frame label glitch can split a flight in two. On the flagged
  `ss423_id_088`, ball 2 is labelled at another ball's position for one frame
  at 1.40 s, and the reference counts one extra flight. A three-sample median
  over the heights removes such glitches, but it also removes real 1-zips on
  the `ss441` clips, so the reference does not use one.
- The saved detections must be on the `frame_idx / fps` clock that the labels
  use. The script stops when they are not.
- The check scores offline analysis only. It needs per-ball labels, which only
  the Meschke clips have.

## Within-flight detection continuity

See [the continuity diagnostic](tracking-continuity.md) for per-flight visible-center
recall, consecutive detection gaps, label-gap handling and recorded controls.

## Offline track identities

See [the opt-in ID exporter and diagnostic](offline-track-ids.md) for per-ball
identity changes, coverage, fragmentation and the explicit dead-gap policy.
These IDs are independent of the catch counter.

## Detector center benchmark

For Meschke footage with saved detections, run:

```bash
uv run juggletrack detection-eval data/raw/meschke/videos/ss3_id_110.MP4 \
  outputs/meschke-val/ss3_id_110/detections.jsonl \
  data/raw/meschke/csv/ss3_id_110.csv \
  --tolerance-px 10 --conf 0.05 --out outputs/centers-005.json
```

Repeat with `--conf 0.1` or `0.25` to filter the same saved predictions. This
cannot recover predictions below the confidence threshold used when saving
them. Match `--stride` to the detector's sampling stride. The scorer includes
empty labeled frames and uses maximum-cardinality one-to-one center matching,
then minimizes distance among valid matches. Coordinates are scaled separately
by video width and height before measuring pixel distance.

An unmatched prediction within the tolerance of a labeled ball is a duplicate
candidate; `background_fp` includes both background detections and detections
whose localization error exceeds the tolerance. These categories require visual
review before treating them as training labels. The report includes per-frame
errors and input hashes. Tolerance is explicit: these are center-localization
precision/recall metrics, not box mAP. A CSV/video frame-count difference of up
to two frames is truncated to the common span and reported; larger differences
are rejected. Prediction indices outside the actual video are rejected before
any permitted common-span trim. Report destinations cannot replace the video,
detections or center annotations.

The [September 7 diagnostic findings](detection-findings-2026-09-07.md) record
the first comparison on existing development footage.

## Reviewed frames from practice recordings

Use `reviewed-detection-eval` with a local source video, saved `Detection` rows in JSONL, and a sparse frame review. It works without model weights. Preselect the frames and match radius, then review the raw video with detection overlays hidden. Use the image as displayed after rotation. Coordinates run from zero to one across its width and height. Use zero-based decode indices and seconds on the source frame clock relative to the first frame. Record each visible ball in the frame. Use `visible` for a definite ball whose airborne or held state is unclear. Use `ambiguous` when even its identity as a ball is uncertain. When visibility prevents a complete inventory, mark the identifiable centers and set `exhaustive` to `false` on that frame. Omit frames you did not review.

```json
{
  "schema_version": 1,
  "review_method": "model_assisted",
  "source_sha256": "<replace with the SHA-256 of the source video>",
  "width": 1080,
  "height": 1920,
  "frames": [
    {"frame_idx": 0, "t": 0.0, "centers": [
      {"x": 0.40, "y": 0.30, "state": "airborne",
       "visible_box": {"left": 0.39, "top": 0.29, "right": 0.41, "bottom": 0.31}},
      {"x": 0.61, "y": 0.66, "state": "held"}
    ]},
    {"frame_idx": 8, "t": 0.267, "centers": []}
  ]
}
```

The optional `visible_box` records the visible outline in normalized source coordinates. Omit it where blur, cropping or a hand makes the boundary unreliable. A definite ball can still contribute a center in that case.

With measured extents the JSON report includes `box_localization`. Each annotated target carries its visible width and height in source pixels. The scorer reuses the one-to-one center assignment and compares the matched prediction's visible rectangle, clipped to the displayed image, against the reviewed box. `center_error_px` is null for a missed center. `iou` and `area_ratio` are also null when a matched prediction supplies only a point. `reviewed`, `center_matched` and `with_predicted_extent` give the three denominators. `at_least_double_area` counts predicted boxes covering at least twice the reference area. `iou_at_least_0_3` counts center-assigned pairs meeting that overlap. These counts let you trace a poorly sized box separately from a missing ball. A catch comparison requires replaying the detections through the event core.

Replace the dimensions, indices, timestamps and centers with your observations. Set `review_method` to `human` for human-reviewed positions, `model_assisted` for model-assisted visual judgments, or `synthetic` for a constructed fixture. The report preserves this declaration. Keep reviewer notes, contact brackets and unresolved alternatives alongside the input. Compute the source digest with `shasum -a 256 practice.mp4` or `sha256sum practice.mp4`.

```bash
uv run juggletrack reviewed-detection-eval practice.mp4 detections.jsonl centers.json \
  --tolerance-px 12 --out reports/practice-centers.json
uv run pytest -q tests/test_reviewed_detection_cli.py
```

The test builds its own synthetic recording and exercises the command. For a real comparison, set the pixel radius in advance from the displayed ball size and expected labeling uncertainty. Record detector weights, confidence, stride and inference settings with each saved prediction file. Include only frames the experiment intended to process. Frames default to exhaustive for compatibility with earlier reviews. An empty exhaustive frame can incur false positives. A reviewed ball without a prediction incurs a miss. Unlisted frames contribute nothing to the scores.

Partial frames contribute matches and misses for marked centers. Residual
predictions on those frames are recorded in `n_unjudged_predictions` after
matching ambiguous centers. When a review includes any partial frames, the
overall `fp` and `precision` are null. Use `exhaustive_frames` for the
number of complete frames and their own matched, extra and precision totals.
Recall across all frames describes coverage of the marked targets.

`confirmed_empty_frames` counts exhaustive frames with an empty `centers`
list. It reports how many such frames were reviewed (`n_frames`), how many
had at least one prediction (`frames_with_predictions`), and the total
number of false detections (`false_positives`) at the selected confidence.
`false_positives_per_frame` divides that total by the number of confirmed
empty frames. A `null` rate means the review supplied no eligible frames.
Partial inventories and frames containing an ambiguous center cannot
establish that a frame was empty.

The command checks the source file digest, displayed dimensions and reviewed timestamps against the decoder, including frames containing zero predictions. Detections on a reviewed frame must match its timestamp within one millisecond. It records hashes of the source, the label and detection bytes scored, and the scoring implementation.

Keep the detector's sibling `analysis.json` with the saved stream. A matching
sidecar binds the exact prediction bytes to the source video. The scorer
rejects a bound stream for a different video. The report records
`verified_detector_source` for a verified binding and `unbound` for legacy
streams or unrelated sidecars. When a detection falls beyond the reported
container length, the scorer decodes the video to check whether the frame
exists. This lets a recording with an understated header be scored through
its final displayed frame.

Matching first maximizes the number of definite ball matches within the radius, then minimizes their total distance. A remaining prediction can match an ambiguous center once and be excluded from judged counts. Both definite airborne and held centers contribute to generic ball precision and recall. The separate airborne recall answers how often the detector located an airborne ball. It does not measure whether the detector can classify flight state. Missing denominators appear as `null`. Each reviewed frame includes counts for inspecting errors back on the recording. [Experiment and decision](research-plan.md#experiments-and-decisions)

## Detector improvement sequence

1. **Create an independent frame benchmark.** Start with roughly 200–300
   manually checked frames from several recordings, including empty frames,
   small/distant balls, apexes, hand regions, motion blur, crossings, and
   difficult lighting. Split by recording/person/location, never adjacent
   frames. This is an initial diagnostic sample, not a claimed sufficient
   dataset size for generalization.
2. **Count individual errors.** Match predictions to labeled balls one-to-one.
   Report precision, recall, duplicate boxes, background false positives,
   localization error, and latency. Break out small-ball/occlusion/lighting
   slices. Meschke's trusted centers can support center-based localization
   metrics without its algorithm-derived event labels; box-IoU metrics need
   independently checked boxes.
3. **Run a resolution/crop comparison before training.** Compare the same v3
   weights at 640 versus 960/1280 and a crop covering the complete person and
   flight region. Preserve coordinate mapping to the original frame. A crop
   can give small balls more pixels at lower cost than scaling the full frame,
   but must not cut off high throws. These are hypotheses to measure, not
   automatic default changes.
4. **Review targeted training examples.** Add positives from the largest miss
   categories and negatives from actual background false positives. Review
   auto-labels, especially around hands, occlusions and out-of-frame throws;
   absence of a fitted arc does not mean absence of a ball.
5. **Tune one candidate at a time.** Compare confidence/NMS settings and then
   fine-tuned weights on the development split. Increasing confidence can
   reduce false positives while losing real balls. More aggressive NMS can
   suppress duplicates while merging real crossing balls. Judge both sides.
6. **Accept only independently measured gains.** Keep a fixed latency budget
   and report regressions as well as improvements on untouched recordings.
   Run the event benchmark too; better detector recall previously increased
   catch over-count on `ss3_id_016` rather than fixing it.

This sequence follows Ultralytics' emphasis on representative, consistently
annotated data and controlled testing. See their
[data collection guidance](https://docs.ultralytics.com/guides/data-collection-and-annotation/),
[model testing guidance](https://docs.ultralytics.com/guides/model-testing/), and
[inference settings](https://docs.ultralytics.com/modes/predict/) for the
current `imgsz`, `conf`, and `iou` controls. No detector improvement is claimed
until the above comparisons are measured.

### Review individual live catch confirmations

`juggletrack live practice.mp4 --catch-events --no-display --out practice-live`
adds a `catch_events` section to `practice-live/live_session.json`. To replay
recorded detections, add `--detections PATH/TO/detections.jsonl`. Each row
contains the fitted catch time and horizontal position, the local flight fit,
the estimated hand height, and the frame and source time when the live counter
accepted it. An event with phase `finalize` entered the final total when the
session closed. Local arc IDs can recur across analysis windows. The rows
record engine decisions, and a source frame is needed to establish retention.

For a file, `state_t` measures the backend's session time from the first frame.
`clock_mode` records whether playback fell back to frame rate. A separate
probe supplies the original media timestamp in `source_pts_s` when available.
The report records the source hash for a local file and the digest of the
detections actually loaded on a replay. [Inspect a confirmation on the original frames](live-catch-review.md)

Add `--catch-matching persistent` to try experimental live catch counting.
It compares the shape and position of flights across windows. Once six
confirmed catches have established a regular alternating rhythm, a catch seen
on two analysis frames may survive until the normal confirmation delay,
provided its fitted flight, arrival time and landing side agree with the next
beat. If later observations extend the same flight below the hand, the
engine can discard that pending catch. A pause or change of rhythm interrupts
recovery. The default is
[flight matching](practice-results.md#repeated-catches-when-the-same-flight-is-fitted-again).

## Compare frame rates on the same recording

Use a lossless frame subset to test how a lower sampling rate affects a counter. These two commands retain the even and odd source frames in separate recordings.

```sh
uv run python -m juggletrack.data.sample_video practice.mp4 --stride 2 --phase 0 --out private/even
uv run python -m juggletrack.data.sample_video practice.mp4 --stride 2 --phase 1 --out private/odd
uv run juggletrack live private/odd/video.mp4 --catch-events --no-display --out private/odd-result
```

Each output directory must be new. The sampler uses FFmpeg and FFprobe, keeps the first video stream and verifies the displayed pixels of every retained frame through the project's decoder. It checks each timestamp against the source to within one microsecond, including variable-rate phone footage. Lossless output can be considerably larger than the source. Input formats the encoder changes are rejected if the decoded verification fails.

Use `frames.json` to map each sample index to its original frame and native timestamp. Add `source_session_offset_s` to sample-relative event times before comparing them with labels on the source clock. The two subsets share the same performance and test sensitivity to which images the camera retained. Recordings actually captured at a lower rate can also differ in exposure and motion blur.

## Compare saved live catch ledgers

To find an exchanged catch when two totals agree, compare two live reports
from the same source video and processed time span.

```bash
uv run python scripts/compare_catch_ledgers.py old/live_session.json new/live_session.json > comparison.json
```

The JSON lists one-based confirmation indices, which fits match, when each was
issued and which rows need video review. A match requires the same five fitted
coefficients and both observed time bounds. Window-local IDs can differ. A
refit of the same physical throw can therefore appear as two unmatched entries.

When multiple confirmations share a fit, the report gives both groups of
indices and counts their common occurrences. Any excess stays unattributed
within that group. Rows with missing fits or unclear color evidence are listed
separately. Registered-color matches also require compatible saved profiles
or enrollment records.

Open `timing_review.pairs` to see whether a correction moved the estimated
catch or changed when the live count appeared. Both deltas are in seconds,
new minus old. Positive values mean later. For example, `estimate_delta_s`
of 0.048 and `issue_delta_s` of −0.252 mean the estimate moved 48 ms later
while the count appeared 252 ms earlier. The issue delta uses native
presentation timestamps. It is null if either confirmation occurred only
at finalization.

An `exact_geometry` pair has a unique matching fit. A `same_interval`
pair has different fitted geometry but identical observed start and end
times. The latter requires a single eligible confirmation with that interval
and evidence context in each complete ledger. These pairs remain unmatched
in the geometry counts. Confirm physical identity on video before drawing
conclusions. Use `unpaired_old` and `unpaired_new` to locate the other
estimates and their confirmation frames, including ambiguous duplicates.

If a fit appears more than once, check `timing_review.repeated_feed_issues`.
Each entry compares two estimates shown at the same live counter update.
Within the same fit and evidence group, the frame index, processing time
(`state_t`) and native presentation timestamp must match exactly and occur
once per ledger during feed. Ties, moved updates and finalizations are
omitted. Use `old_index` and `new_index` to find the rows and
`estimate_delta_s` to see how much the estimate moved, in seconds.

The rows remain in the unpaired lists. Matching a counter update cannot
establish which physical catch it represents or whether it was counted twice.

The script checks the recorded source hashes, final timestamps and native issue
clocks. Review the indexed frames on the original video to judge whether an
unmatched catch was real.
