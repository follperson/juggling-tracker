# Review one recorded drop against native source

`drop-audit` adds raw detector proposals and one selected fitted arc to the
existing exact `source-review --frames` exporter. It decodes sequentially from
source frame zero. It does not seek by an FPS estimate or reuse a video seek's
claimed frame number.

```sh
juggletrack drop-audit source.mp4 analysis.json detections.jsonl \
  --drop-index 0 --frames 520 550 --out /new/private/drop-review
```

For a source-bound live timeline, select a provisional-only or retracted
episode by its timeline ID. The gallery uses the fitted arc captured on its
first `start` transition and verifies that transition's file-clock issue frame
against native PTS. The issue frame is included as an extra card when it falls
outside the requested slice.

```sh
juggletrack drop-audit source.mp4 live-drop-timeline.json detections.jsonl \
  --provisional-episode 3 \
  --frames 560 570 --out /new/private/provisional-review
```

Timeline source and detection hashes must match the supplied source and raw
stream. The selected episode must be active (`start` or `update`) or have a
terminal lifecycle (`retract`, `confirm`, or `expire`) and a file-clock `start`
transition. Its closure action and time are shown as timeline events only.
They do not establish that an object was retained or lost. The first-issued fit
is drawn only over its observed support span. The extra issue frame counts
toward `--max-frames`.

`--drop-index` is the zero-based index in the saved analysis's `drops` array.
`--frames FIRST LAST` is inclusive and must contain at most 120 frames by
default; increase `--max-frames` explicitly for a larger review. The output
must be a new directory. Inputs and existing outputs are protected.

Open `index.html`. Green rectangles show every saved raw proposal on that
native frame, including low confidence proposals; confidence appears beside
each box. A red circle shows the selected arc's fitted center only inside its
original observed fit span. No center is extrapolated outside that span.
Raw proposals are not an exact fitted-member lineage trace.
Every card shows native frame index, original PTS, session time, raw proposal
count and fit-span status. Frames without saved proposal rows explicitly say
`NO RAW BOXES`; this does not mean the source image contains no balls.

Uncheck **Show proposals and fit** to inspect source pixels, open any original
PNG, or follow **Review originals without predictions** for the existing
source-only review and labeling viewer. The PNGs are unmodified native frames;
overlays are separate SVG elements, never painted into the saved pixels.
A recorded drop is an inference, not a reviewed source outcome. Source review
must establish ball identity and what happened through hand contact separately.

`manifest.json` binds the source SHA256, exact analysis and raw JSONL SHA256,
native dimensions, source PTS offset, every frame's exact PTS, PNG hash and
native RGB pixel hash. It contains the recorded drop, selected arc, every raw
proposal and whether the fit is in span. Export requires the analysis's
existing content binding to the supplied raw stream and source video; legacy
unbound streams are rejected. Selected raw rows must match native session PTS,
and analysis dimensions must match the decoded source. The command rejects
changed inputs during export and removes incomplete new outputs on failure.

The integration tests cover irregular PTS with nonzero source offset, native
pixel equality, low-confidence proposals, no-box frames, fit-span boundaries,
CLI export, collisions, provisional issue frame inclusion outside the selected
slice, and hash/clock/dimension mismatches.

## Review an interval with no emitted drop

Use `--interval` when you can locate a missed reception or a retained ball
in the original recording. Supply the files from `analyze --save-intermediates`
and the inclusive native frame numbers you inspected.

```sh
juggletrack drop-audit source.mp4 analysis.json detections.jsonl \
  --interval --frames 520 550 --out /new/private/interval-review
```

The gallery shows the original frames, every saved detector box, and how many
frames had no proposals. Turn off the overlay to follow the same ball through
contact. The offline event list selects recorded drops whose estimated time
falls between the first and last selected frame timestamps. Each event keeps
its original analysis index. Empty event, arc and detection lists are supported.
Physical loss and retention judgments come from reviewing the original video.

## Add recorded live evidence to the interval

For the same video and detector stream, save a live timeline. Include the
experimental provisional trace to see what the engine considered at each
analysis step.

```sh
juggletrack live source.mp4 --detections detections.jsonl --no-display \
  --drop-timeline live-drop-timeline.json --provisional-drops
juggletrack drop-audit source.mp4 analysis.json detections.jsonl \
  --interval --frames 520 550 --live-timeline live-drop-timeline.json \
  --out /new/private/interval-with-timeline
```

Read the sample count first. For example, six saved samples with zero
candidates means the engine evaluated the scene six times and proposed no
drop at those times. An interval with no saved samples has unknown candidate
coverage. The gallery also shows whether replay reached the last selected
frame and whether provisional tracing was recorded.

The live event table includes an entry when either its **estimated event time**
or its **issue frame** falls in the selected interval. This lets you locate a
late confirmation from the physical event and see the frame at which the
counter changed. Provisional candidate starts belong to the diagnostic trace.
The live HUD uses confirmed drops. End-of-replay confirmations appear separately.

The source and detector hashes in the timeline must match the analysis and
raw stream. Interval timing requires native file presentation timestamps
throughout the replay. The manifest records the supplied hashes, checked
positions, sampled frames, lifecycle transitions and the reason each live
event was selected. The exported images cover the requested frame range.

## Measure when a signal reached the live tracker

Use `drop-warning-eval` to compare what a reviewer saw with the time the live
tracker first had a signal. It measures both the experimental candidate trace
and the confirmed drop counter. The candidate trace is available for research;
the counter is what a juggler could see in the live display.

Before looking at the tracker output, review original frames and select
disjoint trials. Each loss trial should contain one visible loss by the
person being evaluated. Allow enough time before and after the loss to
observe a possible early or late signal. Record the earliest plausible and
latest definite frame of the loss. Mark quiet trials only where you can
assess whether a loss occurred. Leave uncertain or unobserved intervals
out of both groups.

Open a consecutive window of the original recording in the offline review page.
For example, to inspect frames 100 through 200, run

```sh
juggletrack warning-review practice.mp4 --frames 100 200 --out review/first-window
```

Open `review/first-window/index.html`. Select the first and last frames of
each trial. For a loss, mark its earliest and latest plausible onset. To
identify the ball, click its center on multiple frames and set a radius in
source pixels to record uncertainty. Save each trial and download the review
JSON. The page fills in the source digest and records points at the decoded
image resolution. It shows the original frames without tracker output.

To add a second window to the same review, supply the downloaded JSON and
a fresh output directory. Earlier trials outside the new window stay in
the download.

```sh
juggletrack warning-review practice.mp4 --frames 260 320 \
  --resume trials.json --out review/second-window
```

The default limit is 120 consecutive frames per export. Raise
`--max-frames` explicitly for a longer window. Use
`--review-method model_assisted` when model assistance informs the review.

The scorer also accepts a hand-authored file. Frame indices are zero-based
and inclusive. Replace the digest and frame bounds with values from the
original recording.

```json
{
  "schema_version": 1,
  "source_sha256": "<SHA-256 of practice.mp4>",
  "review_method": "human",
  "trials": [
    {"id": "loss-1", "kind": "loss", "first_frame": 100, "last_frame": 200,
     "onset_first_frame": 128, "onset_last_frame": 131},
    {"id": "collection", "kind": "no_loss", "first_frame": 260, "last_frame": 320}
  ]
}
```

To compare a provisional signal with a visible loss or a deliberate collection,
add `source_marks` to the reviewed trial. Follow the **same ball** in multiple original
frames before opening the replay. Enter the zero-based native frame index,
the center in the displayed image at original resolution (after rotation),
and the uncertainty radius in pixels. For example, a reviewer could add
the following field to the loss trial above. A `no_loss` trial accepts the same
field for a retained ball. Skip frames where you cannot follow that ball.

```json
"source_marks": [
  {"frame_idx": 118, "x_px": 238, "y_px": 96, "radius_px": 6},
  {"frame_idx": 121, "x_px": 245, "y_px": 108, "radius_px": 6}
]
```

Generate a timeline from the same source and saved detector stream, then
score it against the review. The score requires a new output file.

```sh
juggletrack analyze practice.mp4 --save-intermediates --no-overlay --out review/detector
juggletrack live practice.mp4 --detections review/detector/detections.jsonl \
  --no-display --drop-timeline review/timeline.json --provisional-drops
juggletrack drop-warning-eval practice.mp4 review/timeline.json \
  review/detector/detections.jsonl trials.json --out review/warning-score.json --show-issues
```

Use `--show-issues` to find the native frame where each diagnostic episode
started or the live counter changed. The output lists issue time and fitted
event time separately. It also lists the source frames outside the review.
Missing diagnostic telemetry appears as unscorable. A reviewed interval with
telemetry can have zero recorded issues. The JSON contains the same issue
records under each signal and inclusive bounds in `unreviewed_frame_ranges`.

For each issue in a reviewed loss, `--show-issues` prints the signed range
of possible delays. A negative range means the signal arrived early. A
positive range means it arrived late. An issue within the onset bracket,
including either endpoint, cannot establish advance notice. Check the episode
ID against the marked-ball evidence before attributing an early signal to
the loss. A later episode can have a different fit and delay.

Each loss entry in `issues` includes `timing_category` and
`issue_minus_onset_interval_s`. The trial summary still describes the first
issue. No-loss trials have no onset to compare against.

If the scorer reports a duplicate key, check the named review or timeline.
For a conflicting trial label, revisit the original frames and save one
`kind` for the trial. Regenerate a conflicting timeline from the same video
and detection stream. Every number must be finite, including optional
metadata. The scorer writes a report only after both inputs pass validation.

For example, an onset bracket from 10.0 to 10.1 seconds and a first signal
issued at 10.3 seconds gives a delay of 0.2–0.3 seconds. A wholly negative
delay is early. The estimate of when the fitted trajectory crossed the
hand line is recorded separately. A confirmation generated at end of replay
never appeared in the live display and contributes zero issues.

The report gives each loss trial's first issue and counts additional
issues. An issue inside a loss trial establishes temporal coincidence;
identifying the same ball requires a look at the source. For no-loss trials,
the denominator is the sum, in minutes, of the time between the first and
last included frames of each scorable trial. It also shows how many issues
during quiet time estimated an event outside that trial. A delayed counter
update can have this signature. If the replay ends early or candidate
sampling is missing, the affected signal and exposure are unscorable.

For each recorded provisional start in a marked trial, the JSON report
gives the distance from its **first issued fit** to each mark. The fit can
contribute evidence only over its observed time span and up to its issue
frame. At least two supported marks inside their radii, with every supported
mark inside, yield `compatible`. Any supported mark outside its radius yields
`contradictory`. One matching mark or missing fit evidence yields
`inconclusive`. Later updates to the same episode cannot improve its first
fit. Nearby objects can share a position, so compatibility alone cannot
identify the lost ball. The live counter has a separate timing report.

For files with a nonzero first presentation timestamp, a newly recorded
timeline retains the original frame timestamp alongside elapsed session time.
If an older timeline fails the clock check, replay the same source and saved
detections to regenerate it. Verified native timestamps are required for a
file-timing score.

[Field evidence on three recordings](practice-results.md#drop-signal-timing-on-reviewed-losses)

## Score a replay after correcting detections

Keep the original detector JSONL beside its matching `analysis.json`.
Save your corrected detections in a separate file. Use the original video
and the same source-only trial labels for both runs. For example, after
scoring the original stream above, run

```sh
juggletrack live practice.mp4 --detections review/edited.jsonl --no-display \
  --drop-timeline review/edited-timeline.json --provisional-drops
juggletrack drop-warning-eval practice.mp4 review/edited-timeline.json \
  review/edited.jsonl trials.json --parent-detections review/detector/detections.jsonl \
  --out review/assisted-score.json --show-issues
```

The default scorer still requires a verified detector stream. Use
`--parent-detections` only for a reviewer-assisted comparison. The option
checks the selected raw stream against the recording and checks the edited
file against its live timeline. Each row needs a zero-based source frame
and a timestamp within 1 ms of that frame's presentation time relative to
the start. Replay through the last change. A copy with no changed frames
does not qualify.

Read `assisted_comparison.changed_frames` to see the ordered detections
before and after each change. An empty list on one side means that frame
gained its first detection or lost its last. When `order_only` is true,
the same detections appeared in a different order. The report records the
hashes of both streams, the source, the timeline and the trial labels.
The reviewer selects the reference stream. The comparison cannot verify
who made the edits or how they were produced. Keep assisted results out
of automatic warning accuracy figures.
