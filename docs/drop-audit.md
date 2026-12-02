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

A source-reviewed loss can have no corresponding engine event or fitted arc.
Select an interval independently of the event arrays, including negative controls:

```sh
juggletrack drop-audit source.mp4 analysis.json detections.jsonl \
  --interval --frames 520 550 --out /new/private/missed-drop-review
```

`--interval`, `--drop-index`, and `--provisional-episode` are mutually exclusive.
Interval mode requires the content-bound **offline analysis** JSON, not a live
timeline. It works with empty `drops` and `arcs` arrays and an empty, correctly
bound raw stream. Every selected native frame is exported, including frames
with no saved proposals. The gallery retains the original unmodified images,
proposal toggle, source-only review link, and exact source/analysis/stream/image
hashes. No fitted arc is selected.

The gallery and manifest summarize proposal counts and frames with and without
saved proposals. `interval_recorded_drops` retains the original analysis array
indices for events whose estimated `drop.t` lies within the inclusive session
PTS bracket of the exported first and last frames (1 ns floating-point boundary
tolerance). This is not the time a live warning or confirmation became available.
`interval_summary.evidence_scope` explicitly records that no live trace was
supplied. Zero recorded drops cannot establish zero physical losses, and zero
saved proposals cannot establish no balls in the images. This export assigns no
physical outcome or drop label; the reviewer must establish that from source.

The same binding checks, raw-clock checks, new-output-directory protection and
failure cleanup apply. Regression cases include zero drops, no fitted arcs,
empty proposals, an event-free control interval, inclusive event boundaries,
unmodified source pixels, conflicting selectors, output collisions, nonfinite
events, and source/hash/clock/dimension mismatches.
