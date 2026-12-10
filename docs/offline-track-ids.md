# Export local ball-track identities for review

The opt-in exporter assigns IDs to observed detections for trajectory inspection
and pattern research. It is separate from the catch counter: no throws, catches,
runs or drops consume these IDs. IDs are local to one export and are provisional,
particularly through hand contact, crossings and duplicate detector boxes.

```bash
uv run juggletrack tracks /path/to/detections.jsonl --out /tmp/tracks.json
uv run juggletrack tracks /path/to/detections.jsonl --out /tmp/nearest.json \
  --method nearest
```

The same implementation remains available for existing script callers:
`uv run python scripts/export_tracks.py detections.jsonl tracks.json`.

The JSON preserves every input detection exactly once, including its original
`source_row`, source frame, timestamp, confidence and extent, and adds `track_id`.
Group `points` by `track_id` to plot a trajectory. Input rows remain in their
original order. Metadata records the source and implementation hashes and the
association settings. Existing outputs are refused, including input aliases.
No positions are interpolated. A missing detection stays missing.

Each source frame receives a global one-to-one assignment. Both methods maximize
the number of pairs within the same gate, then minimize distance. `nearest`
predicts the last observed position. `motion` estimates x/y velocity from up to
six recent observations, and uses a bounded positive-curvature y fit when at
least four observations support it. Fitting uses elapsed source time rather
than frame number, so short misses and irregular sampling change the prediction
by their actual duration. These are association proposals, never event evidence.

Both methods use a 0.08 Euclidean radius in normalized image x/y units. This is
not a pixel radius and changes its physical meaning with framing. `--max-distance`
sets it explicitly. An unmatched detection immediately starts a new ID; a track
stays available until 0.2 seconds after its last observed point. `--max-gap-s`
sets that dead-gap limit. Retired IDs are never reused. The exporter validates
finite coordinates and strictly increasing, consistent timestamps by source
frame. It does not infer or repair a missing source clock.

## Independent identity diagnostic

```bash
uv run python scripts/track_identity_score.py /tmp/identity-score.json
uv run pytest -q tests/test_track_identity.py
```

The scorer independently matches exported observations to the Meschke per-ball
labels, one-to-one per frame within ten source pixels. Matching scales image
axes separately. The association never sees labels. Both arms retain every
prediction, so both arms have the same visible-center and prediction
denominators. Matching first maximizes the number of pairs within the radius,
then minimizes their total pixel distance.

Sometimes two balls have equally good assignments, including when their
labelled centers coincide. Each such match still counts toward localization
coverage. A pair supplies identity evidence only if removing it would reduce
the number of matches or increase the minimum total distance. Use
`ambiguous_frames` to find the frame numbers and the number of unresolved
matches there. `identity_resolved_matches` and `identity_ambiguous_matches`
sum to `matched_targets`. When one prediction could match either of two
labels, it counts as one ambiguous match.

The report also records the following measures.

- `gt_id_changes`: a labelled ball changes predicted ID between resolved samples
  no more than the declared dead gap apart. `gt_id_comparisons` counts eligible
  comparisons. If the same ball has a different ID on either side of an
  ambiguous frame, those two resolved observations can still establish a switch.
- `track_ball_switches`: one predicted ID changes which labelled ball it follows
  within that same gap. `track_ball_comparisons` gives its denominator. A pure
  fragmentation can increase the first measure while leaving this one at zero.
- `matched_segments`: contiguous frames with the same resolved predicted ID.
  A miss, a changed ID, an ambiguous assignment or an unlabelled interval
  breaks the segment. A break in the scored evidence can occur even when
  the underlying tracker follows the ball continuously. `segments_per_ball`
  gives the count for each ball.
- `reacquisitions_after_dead_gap`: matched label reappearances beyond the gap;
  these are excluded from the local switch counts, explicitly reported instead.
- `idf1`: matched identity samples under a global one-to-one mapping between
  exported IDs and labelled balls, divided by the mean of all visible label and
  output prediction counts. When spatial ambiguity affects a recording, the
  scalar `id_true_positive` and `idf1` fields are null. The report gives
  `id_true_positive_bounds` and `idf1_bounds`. The lower numerator counts
  only resolved pairs under their best global ID mapping. The upper numerator
  allows one more correct identity for each ambiguous match. These conservative
  limits can be wider than the attainable scores. Both use the full denominator.
  With zero targets and zero predictions, IDF1 and its bounds are undefined.

The scorer uses frames on the source clock, rejects predictions outside the
video, and records hashes. A CSV/video difference of at most two frames trims
the inputs to their common span; larger differences are explicitly rejected
and recorded. `--only`, `--root`, `--csv-dir` and `--video-dir` select other input
locations. Gates, match radius and dead-gap policy are in the report metadata.

### Scoring a recording with reviewed empty frames

Pass `--exhaustive-labels` when every visible ball in each selected recording
has been labeled, including during setup and after the last throw. The scorer
then counts predictions across the full interval shared by the CSV and the
video. Without the flag it uses the interval from the first visible label to
the last. The JSON report gives the half-open frame interval and how it was
chosen. Library callers can pass `reviewed_frame_span=(start, stop)` to
`score_track_identity` for a fully labeled excerpt. All supplied labels must
belong to the excerpt.

On a five-frame control, a ball appeared only on the middle frame and the
tracker reported one ball on every frame. Scoring all five frames counted four
extra predictions and lowered IDF1 from 1 to 1/3. A completely empty recording
with five predictions scored zero. With zero predictions, IDF1 was undefined
and the report recorded `null`.

Check the original footage before treating an empty CSV row as proof of an
empty scene. In four historical Meschke recordings, all coordinates on frame
zero were `(0,0)`, yet balls were visible in each original image. Across the
four frames there were 60 detector observations whose correctness cannot be
judged from those rows. The scorer rejects blank, uneven or nonnumeric rows
that could otherwise shift the frame index or lose a ball column. The dataset
author describes the per-frame CSVs and tracking methods.
[Data format](https://sites.google.com/view/jugglingdataset/data) ·
[Tracking methods](https://sites.google.com/view/jugglingdataset/tracking)

## Development result, 2026-11-26

Twenty-one aligned recordings have 187,885 visible labelled centers. Both arms
match 185,609 and emit 239,756 judged predictions. The remaining recording,
ss90501_id_145, is rejected: 1,654 CSV frames versus 1,784 video frames.
The association settings above were fixed for this comparison, without a sweep.

| Diagnostic | Nearest | Motion |
|---|---:|---:|
| Visible center coverage | 185,609 / 187,885 | 185,609 / 187,885 |
| GT-ID changes | 8,836 | 8,041 |
| Track-ball switches | 550 | 529 |
| Matched visible segments | 9,367 | 8,557 |
| Output tracks | 5,459 | 5,206 |
| Reacquisitions beyond dead gap | 77 | 77 |
| Globally mapped identity samples | 58,139 | 78,674 |
| Pooled IDF1 | 0.272 | 0.368 |

On the long cascade ss3_id_016, IDF1 rises from 0.715 to 0.888 and matched segments
fall from 33 to 27. This offers practical review continuity at the same detector
coverage. Performance is uneven: ss42_id_010 loses global IDF1 despite fewer
local changes, and ss8040_id_070 gains eight track-ball switches. Raw duplicate
storms still cause severe fragmentation; the exporter does not remove them.

All cells below are nearest → motion. See the coverage denominators above;
no clip changes detection coverage between methods.

| Clip | GT-ID changes | Track-ball switches | Matched segments | IDF1 |
|---|---:|---:|---:|---:|
| ss3_id_016 | 30 → 24 | 0 → 0 | 33 → 27 | 0.715 → 0.888 |
| ss3_id_079 | 21 → 15 | 2 → 0 | 27 → 21 | 0.467 → 0.577 |
| ss3_id_086 | 794 → 794 | 0 → 0 | 802 → 800 | 0.012 → 0.012 |
| ss3_id_110 | 172 → 158 | 4 → 3 | 204 → 194 | 0.074 → 0.078 |
| ss3_id_987 | 24 → 18 | 0 → 0 | 121 → 119 | 0.189 → 0.265 |
| ss423_id_007 | 38 → 32 | 0 → 0 | 41 → 35 | 0.368 → 0.551 |
| ss423_id_017 | 75 → 78 | 0 → 0 | 82 → 84 | 0.181 → 0.286 |
| ss423_id_088 | 723 → 711 | 2 → 2 | 753 → 730 | 0.013 → 0.014 |
| ss42_id_010 | 59 → 25 | 0 → 0 | 62 → 28 | 0.505 → 0.495 |
| ss42_id_011 | 24 → 22 | 0 → 0 | 27 → 25 | 0.642 → 0.742 |
| ss441_id_013 | 400 → 388 | 0 → 0 | 446 → 430 | 0.070 → 0.123 |
| ss441_id_089 | 576 → 538 | 0 → 0 | 601 → 560 | 0.011 → 0.012 |
| ss50505_id_012 | 42 → 22 | 0 → 0 | 46 → 26 | 0.267 → 0.587 |
| ss50505_id_093 | 3613 → 3065 | 121 → 118 | 3641 → 3090 | 0.009 → 0.016 |
| ss51_id_163 | 510 → 542 | 58 → 57 | 538 → 568 | 0.070 → 0.082 |
| ss531_id_005 | 230 → 221 | 1 → 0 | 258 → 248 | 0.101 → 0.139 |
| ss531_id_014 | 213 → 173 | 7 → 1 | 227 → 191 | 0.185 → 0.226 |
| ss531_id_988 | 159 → 126 | 17 → 15 | 183 → 146 | 0.150 → 0.256 |
| ss531_id_989 | 245 → 191 | 21 → 19 | 268 → 211 | 0.112 → 0.198 |
| ss60_id_151 | 469 → 470 | 176 → 165 | 494 → 499 | 0.181 → 0.233 |
| ss8040_id_070 | 419 → 428 | 141 → 149 | 513 → 525 | 0.144 → 0.156 |
Synthetic crossing controls produce two nearest-method ball switches and zero
motion-method switches at identical full coverage. A short occlusion preserves
the motion track ID while explicitly exposing the missing target observations
and extra visible segment. A longer gap forces a new ID in both arms. Additional
scorer controls inject swapped IDs and one fresh ID per observation; they keep
coverage fixed while worsening the appropriate switch, segmentation and IDF1
fields. Stationary jitter, irregular timestamps, one-to-one assignment, source
validation and export/benchmark commands also have synthetic tests.

Keep the motion exporter opt-in for data review. These recordings were previously
used for tuning and some detector training; they do not establish identity
transfer to new performers or cameras. Whole-ball identity through collection,
rethrow or long occlusion remains unverified. No catch-counter improvement is
claimed. The local complete report is `/tmp/tracking-identities-final.json` and
the long-cascade example export is `/tmp/tracking-ids-final-ss3_id016.json`.

## Follow a reviewed ball through contact

Use a [source-review gallery](center-review.md#follow-one-ball-across-contact)
to mark the same ball across a reception or a fall. Save the exported JSON.
Review the original images before inspecting predictions. Choose a radius in
displayed source pixels and record it before comparing trackers.

```bash
uv run juggletrack tracks detections.jsonl --video practice.mp4 --out motion-tracks.json
uv run juggletrack focal-track-eval gallery/manifest.json focal-flight-review.json \
  motion-tracks.json --radius-px 15 --out focal-score.json
```

Check `seed_sensitivity` when two tracks pass near the ball on the starting
frame. It lists each ID inside the chosen pixel radius and scores that same
ID across the later frames where the ball has a definite marked center.
The minimum and maximum show how much the result depends on the starting
identity. For example, two plausible IDs on a six-pixel mark can yield one
and thirteen matches over the same fourteen later frames. The nearest-ID
score is still available as `fixed_id_coverage`. An exact tie leaves that
primary score undefined. The range gives neither ID a preference.

When a ball is visible again after hand contact, look up its frame in the
report. `within_radius_track_ids` lists every track inside the chosen radius,
nearest first. An empty list means the tracker supplied no center close
enough to the mark. Multiple IDs mean the position alone cannot establish
which track followed the ball. Compare those IDs with the seed and inspect
the original frames. The CLI counts visible frames after the seed with zero,
one or multiple nearby tracks. Occluded, uncertain and unreviewed frames are
excluded from those counts.

With `--video`, the track export records the supplied recording's digest and
upright dimensions and checks each detection's frame index and session time
against the decoded source. The evaluator checks that identity against the
gallery. Earlier track files still work. Their `source_binding` is `unbound_source`,
and only the timing on overlapping frames can be checked. Selecting a file alongside a recording does not establish which
model or source originally generated the detections.

Raw detector `analyze --save-intermediates` runs now record the source file
SHA-256, canonical stream filename and exact saved detection stream SHA-256 in
`analysis.json`, including strided runs. Keep that report beside `detections.jsonl`
when moving it. A differently named file remains unbound even if its bytes are
identical (including an empty stream). The stream digest is computed during
serialization into a temporary file before atomic replacement, and the report
is also atomically replaced. Concurrent writers can leave a detectable mismatched
pair; a writer never hashes another writer's replacement as its own stream. A replay
or `tracks --video` checks this pair before writing output: an exact stream whose
recorded source digest differs from the supplied video is rejected, even when
both videos have identical dimensions and timestamps. This is local provenance
evidence, not authentication of metadata from an untrusted author.

Track exports report `meta.detector_source_binding` as `verified_detector_source`
only when both hashes match, `unbound` when the report is missing, unrelated or
stale, and `not_checked` without `--video`. Legacy streams remain usable with the
existing clock checks. Replays, including resaved or strided replays, do not
create raw detector provenance. Replacing the stream invalidates its old binding;
replacing the video while keeping the exact bound stream causes rejection. A
content-preserving copy of the source remains compatible.

The first definitely visible reviewed center seeds the comparison. To use a
particular observed frame, set `--seed-frame` before inspecting the outputs.
The nearest prediction inside the radius sets the track ID. If the nearest
distance ties or the seed is missing, the report records that outcome and
returns `null` for fixed-ID coverage. With a matched seed, the scorer holds
that ID across missed frames and occlusions. The seed itself is excluded from
the subsequent visible-frame denominator. A matched seed with no subsequent
visible centers also has undefined coverage.

Each frame reports the reviewed center and fixed-ID position when available.
Each subsequent definitely visible frame shows whether the same ID was
inside the radius, outside it or missing. The report also counts how often
*any* predicted center was close to the selected ball. For example, a new ID
can match its position after the original ID switches onto a hand. Measures
of center distance cannot establish physical identity during occlusion.
Uncertain, occluded and unreviewed frames have no scored location. State
breakdowns group by the reviewer's annotations. This comparison has no
denominator for other balls, false detections or catch/drop classification.


### Check raw proposals around a missed reception

Use the original phone/video recording, a `source-review` gallery's
`manifest.json`, its downloaded ball-only (v1) or paired ball/palm (v2) review,
and the saved raw detector JSONL. No track export is needed:

```bash
uv run juggletrack source-review /path/to/practice.mp4 --at 3.25 \
  --before .25 --after .3 --out /tmp/reception-gallery
# Open index.html, mark the focal ball states/centers, and download the review.
uv run juggletrack focal-proposal-eval /path/to/practice.mp4 \
  /tmp/reception-gallery/manifest.json /path/to/focal-flight-review.json \
  /path/to/raw-640/detections.jsonl --radius-px 20 --conf .1 --nearest 3 \
  --out /tmp/reception-640-coverage.json
# Repeat with raw-1280/detections.jsonl and a separate output file.
```

The radius and signed offsets are in upright **source pixels**, independent of
640/1280 detector inference size. Offsets are proposal minus reviewed ball,
with x right and y down. The report retains the nearest eligible proposals
(including their confidence and zero-based nonempty JSONL row index), exact
floating-point distances, the radius and confidence threshold, matched/scored
fractions overall and for airborne, held and falling states, and explicit
unmatched/unscored frame lists. Uncertain, occluded and unreviewed marks remain
unscored even when they have a tentative center. Palm marks are not detector
targets. This measures availability near one ball; other balls are **not**
false positives, and proximity alone does not establish ball identity or a catch.

Source digest, dimensions, gallery selection and decoded source timestamps are
checked, including every saved detector row and reviewed frames without rows.
Keep a new stream's matching `analysis.json` beside the JSONL to verify its
content binding. Legacy or stale/unrelated reports remain explicitly `unbound`;
matching clocks and dimensions cannot establish detector provenance. No rows
on a frame means `no_saved_proposals`: JSONL alone cannot distinguish no detected
ball from a skipped inference frame. `below_confidence` separates saved rows
removed by the requested threshold. Coverage includes those unmatched frames;
it is not conditional on a detector row existing. A 640/1280 comparison needs
the same reviewed frames and thresholds and remains a diagnostic on that review.

The `coverage_intervals` list groups consecutive scored frames that all have
a proposal inside the radius or all lack one. Each interval records its first
and last source frame and timestamp. Unreviewed, occluded and uncertain
frames interrupt an interval. A string of nearby proposals may come from
different objects during a crossing.

### Experimental enrolled-profile motion recovery

`analyze --recovery-profile <profile.json> --profile-motion-recovery` also tries
short-window pixel differences after the enrolled-color pass. It keeps the
registered centers where the two streams overlap, then fits the combined
observations only in gaps outside accepted runs. Existing arcs and event clocks
stay fixed. This option requires explicit enrollment and remains off by default.
It follows the existing enrolled-profile entry condition: ordinary analysis and
automatic recovery must first return no runs.

The extra pass decodes the complete source to retain context at gap boundaries.
It intersects registered appearance with changes against both source frames two
positions away, then requires the existing three-frame motion witness and all
existing flight/group/catch checks. It abstains across decoded-index gaps and
brackets wider than 250 ms. Static frames provide no motion observations. Moving
same-color backgrounds can still produce observations; proposal confidence is
not a calibrated probability. The option is experimental and needs source review
before interpreting additional reports as correct catches.

Within a run found by the combined motion and color observations, a fit to
motion alone can supply a missed trajectory. An interior landing needs two
surrounding flights that also appear in a fit made after resolving persistent
duplicate observations. A leading landing needs two fits of the incoming
flight itself and must fall inside the existing run span. This step never
appends a catch after the last accepted landing. It retains the IDs, fitted
positions and published times of the existing catches. [Development results](practice-results.md)
