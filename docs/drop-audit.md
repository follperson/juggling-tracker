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
