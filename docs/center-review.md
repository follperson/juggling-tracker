# Collect reviewed ball centers

`review-centers` opens raw video frames in an OpenCV window. It shows no
predictions. Select frames before reviewing detector output, inspect the
whole displayed image, and press Enter after marking every visible ball.
If you can identify some balls but cannot account for the whole frame, press
P to save the centers you can mark. Start with a small sparse set or a short consecutive window.

```bash
# Sparse: source frames 30, 90, 150, 210, 270, 330.
uv run juggletrack review-centers /path/to/recording.mp4 \
  --out /tmp/practice-review/sparse.json \
  --start-frame 30 --stride 60 --max-frames 6

# Dense: source frames 150 through 209 (stop is exclusive).
uv run juggletrack review-centers /path/to/recording.mp4 \
  --out /tmp/practice-review/consecutive.json \
  --start-frame 150 --stop-frame 210 --stride 1 --max-frames 60
```

Frame indices refer to decoded upright source frames. Selection uses no
detector results. The maximum caps the selected list, not the number of newly
reviewed frames on a retry. Stop must fit within the source frame count.
The saved `.selection.json` sidecar freezes the exact indices and selection
options before the first frame is displayed.

Use these controls in the image window:

| Key or mouse action | Effect |
|---|---|
| A / H / V / B | Choose airborne / held / visible with uncertain state / ambiguous ball |
| Left click | Add a provisional center with the selected state |
| Z | Magnify the area under the pointer four times, or return to the full frame |
| Right click or U | Undo the last provisional center |
| Enter | Confirm a complete frame containing the marked points |
| P | Save the marked points as a partial review; requires at least one point |
| E | Explicitly confirm a reviewed empty frame; requires zero provisional points |
| S | Skip an incomplete frame; its points are discarded and it remains unreviewed |
| Q, Escape or close window | Quit; confirmed frames remain saved |

Choose `visible` when the object is definitely a ball but airborne versus held
cannot be established from this frame. Choose `ambiguous` when the ball itself
is uncertain. This distinction follows the existing scorer: definite visible
centers contribute judged matches, while ambiguous centers can absorb residual
predictions without becoming judged targets. The editor collects points;
optional visible bounding boxes and persistent flight identities require a
separate annotation workflow. Images fit within 1280 by 760 display pixels. Hover over a small ball and
press Z for a closer view before clicking. All points use original source
coordinates at either magnification.

After zooming in, press Z again to see the whole frame before pressing E or
Enter. Both keys leave the crop open until you zoom out. Your marks stay
in place so you can check the edges for other balls, including held ones.
You can still save a partial review with P while zoomed in.

The command defaults to `--method human`. Use `--method model_assisted` for
model-assisted visual review and `--method synthetic` for scripted fixtures.
A scripted callback or simulated click is not a human annotation.

Each confirmation atomically checkpoints a valid `ReviewedCenters` file with
the source SHA-256, displayed dimensions and timestamps from the same
`VideoReader` used by evaluation. That reader prefers decoded presentation
times and has a documented fallback for unusable backend PTS. Confirmed empty
frames have `centers: []`; skipped and abandoned frames are absent.

Run the exact same command to resume. Completed frames are checked against
decoded timestamps. The reviewer resumes at frames without a saved decision.
Both complete and partial confirmations persist. The
source, review method and selection must match. Use a new output for a changed
selection or a separate reader's independent annotations. Keep the selection
sidecar with the original review for resuming collection.
A small `.lock` sidecar serializes collection on macOS/Linux; an interrupted
process releases the advisory lock automatically. Failed writes preserve the
previous review and temporary files are cleaned up.

Score the result with the existing command:

```bash
uv run juggletrack reviewed-detection-eval /path/to/recording.mp4 \
  /path/to/detections.jsonl /tmp/practice-review/sparse.json \
  --tolerance-px 10 --out /tmp/practice-review/report.json
```

Freeze the matching radius before reading predictions. Source hashes,
dimensions and reviewed-frame timestamps must agree. Unlisted frames are
unreviewed. Partial frames count toward recall of marked centers. Only complete
frames supply a false-positive count or a precision estimate. These labels support frame-level detection
diagnostics; they do not establish catch counts. Keep recordings, review JSON,
selection sidecars and reports outside git and outside shared asset links.
Follow the [research plan](research-plan.md#collect-and-label) for independent
session splits, human sign-off and event labels.

## Correct a confirmed empty frame

Use `correct-centers` when a frame was confirmed empty and you now see
balls in the original image. Supply the original video and review, the
decoded source frame index, and a new output filename.

```bash
uv run juggletrack correct-centers /path/to/recording.mp4 \
  /tmp/practice-review/sparse.json --frame 90 \
  --out /tmp/practice-review/sparse-corrected.json
```

Use the same point controls to mark the frame. Press Enter if you can account
for every visible ball or P to save a partial review of the balls you can mark.
E, S, Q, Escape and closing the window leave the requested output absent.
The command checks the source digest, dimensions and decoded review timestamps
before displaying the frame. The correction method must match the original
review. For a model-assisted or scripted review, pass
`--method model_assisted` or `--method synthetic` explicitly.

Use the derived JSON with `reviewed-detection-eval`. It contains the corrected
frame and all the other labels from the input review. Resume collection using
the original JSON and its selection sidecar. The correction command publishes
one JSON file and requires an unused output path free of collection sidecars.
Choose a destination on a filesystem that supports hard links so the command
can publish the file atomically without replacing another writer's output.
After an abandoned or failed correction, retry with an unused output path.
To correct another empty frame in the same review, pass the latest corrected
JSON as input and choose a new output.

## Inspect a suspected catch or drop without an event

`source-review` exports consecutive upright frames around a time in the original
video. Install FFmpeg so the `ffprobe` executable is on your PATH. Choose a new
output directory.

```bash
uv run juggletrack source-review recording.mp4 --at 5 --before .15 --after .3 \
    --out review/reception
```

Open `index.html` and select **Jump to nearest frame**. Inspect the incoming
ball and the next few frames to see which hand retains it or where it falls.
Select an image to see its native resolution. The gallery and its images stay
local.

`--at` uses seconds since the first displayed video frame. Each caption
includes the decoded frame index, original stream presentation timestamp
(PTS), session time and distance from the target. For example, a video that
starts at stream PTS 5.000 s shows session time 0.240 s at stream PTS 5.240 s.
The exporter reads timestamp ticks and the stream time base from `ffprobe`,
then checks the decoder session clock within 2 ms. Unavailable timestamps or
disagreement produce an error.

The export takes every decoded frame inside the inclusive time window, up to
`--max-frames` (120 by default). At the start or end of a video the window
can be shorter. A target beyond the final frame, an empty window or a window
above the cap produces an error. The output contains native PNGs and a
`manifest.json` with the source SHA-256, frame dimensions, session and source
times, filenames, and `nearest_frame_idx`.

To inspect exact decoded frame numbers, use an inclusive range:

```bash
uv run juggletrack source-review recording.mp4 --frames 115 122 \
    --out review/frames
```

This decodes sequentially from the beginning and saves exactly frames 115
through 122, without seeking by OpenCV frame number or estimating timestamps
from FPS. Captions use the original per-frame ffprobe PTS and the session clock
relative to the first source frame. In this mode, “nearest frame” points to
the center frame of the requested range. `--before` and `--after` apply only
to `--at` time mode; `--max-frames` applies to both modes.

### Follow one ball across contact

The offline page also provides a focused reviewer. Use Previous / Next or the
arrow keys to step exactly one source frame; the selector shows decoded source
indices. Click the selected ball's center, then choose its state: airborne,
held, falling, occluded or uncertain. A/H/F/O/U select those states. Native
pixels toggles a scrollable full-resolution view; Fit frame restores the
whole image. A second click corrects the center. Clear frame or Delete removes
that frame's mark. Clicking before choosing a state creates a visibly pending
center; choose a state to complete it. Export refuses pending marks. Choosing
a visible state first also requires a center. Each frame starts unreviewed;
nothing carries forward.

Use **Pin selected source frame** before stepping through an overlap. The raw
source stays beside the selected frame as a read-only reference; each image has
its own native frame index, source PTS and session time. For example, pin the
last frame where two props are separate, then step through their overlap and
separation. Only the selected frame accepts ball or palm marks. **Replace pin
with selected frame** updates the reference; **Clear pin** closes it. On narrow
screens the reference stacks below the selected frame. The pin contains no
marks, trace or model overlays and creates no annotations or exported evidence.
It lasts only for the current page session.

Keep one physical ball identity across the window and give it a focal ID.
Airborne, held and falling require visible centers. Held means visibly retained
by a hand. Falling describes a ball visibly traveling past the expected
receiving hand after a suspected miss. Ordinary descent remains airborne. Occluded
means the selected ball is hidden and has no center. Uncertain records an
explicit unresolved state or identity, with an optional center. A state mark
alone does not establish a catch or drop. An unreviewed frame is never evidence
of absence. This focal workflow differs from `review-centers`, which labels
all balls in each reviewed frame for detection evaluation.

Export review JSON saves a portable file; edits otherwise live only in memory.
Import a prior export to resume or correct it, then export again. Imports
replace marks only after validating the exact source and frame selection.
Choose the review method honestly: scripted browser clicks are synthetic and
model-assisted judgments are model_assisted, even when a person runs the tool.
No external service, server or network connection is needed.

A ball-only export has `kind: "focal_flight_review"`, `schema_version: 1`, `focal_id`,
`review_method`, source SHA-256, dimensions, clock, timestamp mode, source PTS
offset and target session time. Every manifest frame retains its original
`frame_idx`, `source_pts_s`, `t`, `offset_s` and `image`, plus `state` and
`center`. `center` is null or `{x, y}` normalized to source width and height,
with each coordinate in `[0, 1)`. Unreviewed rows have both fields null;
occluded rows have a null center. All frames, including unreviewed ones, remain
in the export. This format is separate from the all-ball `ReviewedCenters`
format used by `reviewed-detection-eval`.

### Inspect the tracker from a selected ball

When the ball is visible, you can start a track directly from the video. For
example, open a short gallery around the start of the flight.

```bash
juggletrack source-review "$VIDEO" --frames 90 109 --out review/source
```

In `review/source/index.html`, select the starting frame. Open **Track a
selected region**, choose **Draw region**, drag a rectangle around the visible
ball and select **Save region JSON**. Draw at least 8 × 8 native pixels. The
download records the rectangle, the original frame and its timestamp, and the
video's SHA-256. Use the same video to track forward and inspect the result.

```bash
juggletrack inspect-seed-track "$VIDEO" --seed-region "$HOME/Downloads/track-seed-region-90.json" \
  --max-frames 20 --out review/ball-track.json
juggletrack source-review "$VIDEO" --frames 90 109 \
  --seed-track review/ball-track.json --out review/tracked
```

Use the downloaded filename for the frame you selected. This works even when
the detector missed the ball or returned overlapping boxes. The rectangle
initializes the tracker. Scoring starts on subsequent frames.

You can also select a raw detector box using detections saved by
`analyze --save-intermediates`. The sibling `analysis.json` binds that file
to the recording. Substitute the frame and native pixel for your ball.

```bash
juggletrack inspect-seed-track "$VIDEO" --detections "$ANALYSIS/detections.jsonl" \
  --at-pixel 90 200 300 --max-frames 20 --out review/green-track.json
juggletrack source-review "$VIDEO" --at 3 --before .2 --after .2 \
  --seed-track review/green-track.json --out review/green-frames
```

Open the gallery and select **Show optional model track overlay**. It starts
hidden. A marker indicates an observed position. When the tracker stops, the
gallery gives the reason and leaves the position blank. A pixel covered by
multiple raw boxes needs a specific `--seed-row`; a pixel outside every box
has no detector seed. Viewing the overlay records model assistance in the
export, including after it is hidden again. Choose the state yourself, then
place the center on the image or confirm the observed center for this frame.

When a new track report stops because no color region passed the checks,
turn on the model overlay and go to the stopping frame. White dots outline the
searched area. Orange dashes outline a rejected region. The selector opens on
the largest example and shows its area in native pixels. Choose another example
to see why it failed. The report retains up to three examples from the nearest
and largest regions, plus the total number rejected. If no regions survived
color filtering, the gallery shows the searched area alone. An off-image
search has no box. The review keeps the ball center empty until you mark it.

If a blurred starting rectangle makes the tracker stop as the ball gets
smaller, rerun `inspect-seed-track` with **`--adapt-area`** and save a second
report. You can use this option with either kind of seed.

```bash
juggletrack inspect-seed-track "$VIDEO" --seed-region "$HOME/Downloads/track-seed-region-90.json" \
  --adapt-area --max-frames 20 --out review/ball-track-adaptive.json
juggletrack source-review "$VIDEO" --frames 90 109 \
  --seed-track review/ball-track-adaptive.json --out review/tracked-adaptive
```

After three ordinary observations, the option can accept a smaller color
component using the median of the last three measured areas. It can do this
twice per track and stops on an ambiguous choice. The gallery identifies
the first frame that used the smaller size, including when you open a window
farther along the track. Check the ball across that frame. A similar-colored
prop can occupy the search area after the original ball disappears.

### Choose the ball when the first step follows another object

Draw a box around the same ball on two consecutive frames in a source gallery.
Save both regions. If the ball is obscured on the earlier frame, use a
single visible starting box. With two clear views, run the following command.

```bash
juggletrack review-seed-motion "$VIDEO" previous-region.json seed-region.json --out review/first-step
```

Open `review/first-step/index.html`. Compare the two marked images with the
next original frame. The pink point projects the displacement between box
centers using the recording's frame times. The list shows the color regions
from the tracker's usual search, ordered by distance to that point. Each
entry also gives its rank under the ordinary tracker. A turn, a release,
or a second similar ball can make either ranking wrong.

Select the region that matches the ball on the third image, then choose
**Download selected source region**. If the ball has no suitable candidate,
open the linked source gallery to draw a box or leave the frame unmarked.
A saved candidate needs at least eight native pixels in each dimension.
To follow a selection forward, use its downloaded filename.

```bash
juggletrack inspect-seed-track "$VIDEO" --seed-region selected-region.json --out review/restarted.json
```

The new track records the original frame, the chosen box, the digest of
`review.json` and the component's ordinary rank. Keep the gallery with the
download to audit the choice. A confirmed candidate is a model-assisted
starting box. Place independent reference centers on the original footage
before using them to measure tracking accuracy.

### Compare a choice against the following source frame

If the first tracked position lands on foliage, a face or another ball, draw
one seed rectangle on the last frame where you can identify the ball. Export
that rectangle from the source gallery and run

```bash
juggletrack review-seed-branches "$VIDEO" seed-region.json --out review/branches
```

Open `review/branches/index.html`. The three images show the seed and the two
following native frames. Select a first-frame candidate and turn on **Show
comparison overlays**. The last image shows which color regions the tracker
could reach *if that first choice were correct*. Compare another candidate
to see how the search changes. **Native pixel scale** is useful for a small
ball. Turning the overlays off reveals the original pixels.

The tracker keeps the seed's color and estimates velocity from the
displacement to each first candidate using the recorded frame times. The
gallery retains competing matches, stops and the ordinary tracker's original
choice. `review.json` stores each branch, its eligible boxes and the delay
before the last image became available. A branch can continue on another
prop. Treat a judgement based on these boxes as model-assisted.

If the first frame has no eligible region because the ball and background
share a color, the [foreground preview](#inspect-an-unconfirmed-path-after-a-merged-first-step)
can sometimes expose the ball. [Results on original recordings](practice-results.md#december-3-comparing-first-step-candidates-on-the-following-frame)

### Measure what a restarted track actually followed

Keep the original gallery, a focal-ball review with independently placed
centers, and the JSON from each inspection. Supply the initial inspection
first, followed by the restarts in increasing order of their seed frame.

```bash
juggletrack seed-chain-eval gallery/manifest.json focal-ball.json \
  initial-track.json restarted-track.json \
  --motion-review first-step/review.json --radius-px 20 --out chain-score.json
```

For a candidate selected on the image, supply its motion gallery's
`review.json`. Repeat `--motion-review` for additional selections. A
source-drawn restart needs only its inspection report. If you compared the
suggestions and chose none, add `--declined-review other-gallery/review.json`
to record that attempt and its guide boxes. The scorer checks the source,
native times, gallery pixels and the selected candidate's box and rank.
A declined gallery must share an input region with the inspected sequence.
`distinct_region_artifacts` counts each distinct region file digest once.
Reusing the same box file in the next gallery adds no new input.

The comparison covers the initial inspection's requested frame budget inside
the source gallery. Use `--through-frame N` to end earlier. Each restart takes
effect on its own frame. After an inspection stops, a visible mark stays
missing until another track supplies an observation.

* `totals` compares the initial track with the restarted track on identical
  visible frames. Both totals exclude every supplied seed frame.
* `all_visible_before_correction` also scores the ordinary tracker output
  **before** each restart. A wrong position corrected by the reviewer still
  counts as an error here. `before_correction_by_state` groups these counts
  by airborne, held and falling marks.
* Each frame records the old position displaced by a restart, whether it
  contributed a guide, and any reason it was excluded. Observations during
  occlusion or on unreviewed frames remain visible in the report. Copied
  tracker centers are excluded from both accuracy calculations.

### Confirm a tracked center and compare starting boxes

Open a source gallery with a seed track, show the overlay, and follow the same
physical ball. For an observed center that lands on the ball, choose
**Airborne**, **Held**, or **Falling**, then **Confirm tracker center for this
frame**. A source-image click places a replacement when the center is off.
The saved review tags each copied position with
`center_origin: "confirmed_tracker"` and includes the inspected track's digest. Choosing a
different visible state keeps that tag. A manual replacement removes it.

To compare a detector seed with a box drawn around the visible ball, run
`inspect-seed-track` twice on the same starting frame using `--seed-row` and
`--seed-region` respectively. Use a separate source gallery covering the seed
and subsequent frames. Mark the same ball there before viewing the two
tracks and export its focal review. Choose the native-pixel tolerance before
scoring. The following example uses 15 pixels.

```bash
juggletrack seed-track-eval review/source/manifest.json review/focal-flight-review.json \
  review/detector-seed.json --compare review/drawn-seed.json \
  --radius-px 15 --out review/seed-comparison.json
```

Each output row shows the original frame, the reference and track centers,
and the error in native pixels. The paired result counts transitions among
within-radius, outside-radius and missing positions over the common requested
window. Initialization, uncertain, occluded, unreviewed and tracker-confirmed
positions are excluded. The report records whether either tested overlay was
present in the reference review. A nearby center on a different ball can
still pass a distance check, so inspect changed positions in the original frames.

### Stop when the predicted pixel and the selected color region disagree

A small detector box can cover just the middle of a larger ball. If the ball
then exceeds the tracker's size limit, a separate, smaller patch of similar
color can become its only candidate. To stop for review in this situation,
add `--stop-on-color-conflict` to `inspect-seed-track`.

```bash
juggletrack inspect-seed-track "$VIDEO" --detections "$DETECTIONS" --seed-row "$ROW" \
  --stop-on-color-conflict --out review/ball-track-conservative.json
```

Use the row number from your detection file, or pass a drawn `--seed-region`.
The inspector checks the actual color region under the predicted native
pixel. If that region passes the distance check but fails a size or search-edge
check, the tracker stops before taking a disconnected candidate. The
gallery outlines that region in orange and identifies the pixel and the
failed checks. Leave the option off when you want to inspect the original
association too. A real ball can move to that separate region while a hand
or similar-colored object occupies the predicted position.

### Review foreground proposals at a stopped frame

When the color tracker stops, you can inspect up to three regions selected by
comparing the seed color with the surrounding background. Add
`--preview-foreground` to either the fixed-size or `--adapt-area` inspection.

```bash
juggletrack inspect-seed-track "$VIDEO" --seed-region "$HOME/Downloads/track-seed-region-90.json" \
  --preview-foreground --max-frames 20 --out review/foreground-preview.json
juggletrack source-review "$VIDEO" --frames 90 109 \
  --seed-track review/foreground-preview.json --out review/foreground-frames
```

Open the gallery on the stopping frame and show the model overlay. The
**Model region** selector shows foreground proposals in cyan and rejected
regions in orange. Compare a proposal with the original pixels, choose
**Ball isolated**, **Ball mixed with background**, **Different object or no
target**, or **Uncertain**, then select **Save region judgement JSON**. Moving
to another frame or region clears the selection. Each download describes one
proposal. The tracker stops even when the reviewer can see the ball.

Keep the exact inspection JSON used to build the gallery. To summarize the
downloads, substitute the filenames for the proposals you reviewed.

```bash
juggletrack summarize-foreground-reviews review/foreground-preview.json \
  "$HOME/Downloads/foreground-proposal-review-98-0.json" \
  "$HOME/Downloads/foreground-proposal-review-98-1.json" \
  --out review/foreground-summary.json
```

The command checks the inspection and source hashes, frame time and proposal
geometry. It counts each displayed proposal once per review method, reports
disagreements and shows how many proposals still need review. Viewing the
overlay makes a source judgement model-assisted. Use **Synthetic** for scripted
checks so their verdicts can be counted separately.

### Inspect an unconfirmed path after a merged first step

If the tracker stops on its first successor because the ball's color joins a
larger background region, request a separate provisional path. Use the same
starting rectangle and a new output file.

```bash
juggletrack inspect-seed-track "$VIDEO" --seed-region "$HOME/Downloads/track-seed-region-90.json" \
  --preview-merged-seed --max-frames 20 --out review/merged-seed-preview.json
juggletrack source-review "$VIDEO" --frames 90 109 \
  --seed-track review/merged-seed-preview.json --out review/merged-seed-frames
```

Open the gallery and check **Show unconfirmed foreground positions**. This
control starts off and is separate from the ordinary model-track overlay.
Cyan dashed marks show proposed positions with the original source frame and
PTS. A provisional stop has no position. Turn the control off to inspect the
same unmodified source image. Viewing it keeps the exported review tagged as
model-assisted, including after hiding it again.

The primary tracker retains its original stop and empty center. **Confirm
tracker center for this frame** cannot copy a provisional point. Inspect the
original pixels and mark the selected ball yourself. The inspection JSON
stores the proposals separately in `merged_seed_preview`, outside the primary
`frames` array. Exported reviews retain that separate model evidence.

The option applies only to a first-step no-component stop. It compares the
fixed seed color with colors sampled around the seed, requires exactly one
separated region to pass the ordinary gates, and checks that its center lies
in an original region rejected for excessive area or side length. It keeps
the usual border, size, distance and ambiguity checks. It cannot repair an
already accepted ceiling match or restart after a later loss.

A same-color replacement can fool this preview. The tested replacement
produced three false provisional positions after the original prop was
removed. Treat every proposed path as unconfirmed source-review assistance.
It supplies no automatic catch, drop or physical-identity evidence.
[Measured results and controls](practice-results.md#december-3-previewing-a-ball-merged-with-the-background)

### Review a collection of foreground proposals

When the model overlay is visible on a stopped frame, the gallery can also
show the seed crop beside it. Use the crop to identify the original ball
when several props or a hand share its color. The comparison works even if
you exported only the stopping frame. The caption identifies the source
frame and whether the seed came from a drawn region or a detector box. Older
reports with incomplete seed evidence still open without the comparison.

To combine results across recordings, list your inspection JSONs and their
downloaded judgements in a manifest. Paths are relative to the manifest.
Include inspections where the tracker found no proposal, and use an empty
reviews list for any inspection with no judgements.

```json
{
  "schema_version": 1,
  "inspections": [
    {"report": "run-1/track.json", "reviews": ["run-1/foreground-proposal-review-98-0.json"]},
    {"report": "run-2/track.json", "reviews": []}
  ]
}
```

```bash
juggletrack summarize-foreground-cohort review/manifest.json --out review/cohort.json
```

Each source entry lists inspections, their final outcomes and the regions
available for review. A region's references identify the report, proposal
index and any review files. Check `unreviewed` regions to collect a first
judgement, and `conflicting` regions to resolve disagreement. Model-assisted
and synthetic judgements have separate counts.

The summary counts each distinct inspection report once. When two inspections
show the same source frame, seed and complete proposal geometry, their
judgements apply to one region. Different seeds can identify different balls
in the same frame. A stop without a proposal and an inspection that ended
while still following the ball both remain visible in the source's outcomes.

### Export native crops with their reviewed judgements

To inspect reviewed examples together or use them in an appearance experiment,
supply the original videos for the recordings that have a reviewed region.

```bash
juggletrack export-foreground-crops review/manifest.json \
  --video "$INDOOR_VIDEO" --video "$OUTDOOR_VIDEO" \
  --review-method model_assisted --out review/model-assisted-crops
```

Each entry in the output `manifest.json` links two lossless PNGs. One shows
the seed that identifies the intended ball. The other shows the entire reviewed
rectangle on the stopped frame, including any hand or background inside it.
The entry records the judgement, source, native frame indices, timestamps,
rectangles and pixel hashes. Coordinates are in the original display image.
The right and bottom box edges are exclusive.

Choose `synthetic` for a separate export of scripted judgements. The chosen
review method determines eligibility. An agreed **Uncertain** judgement stays
labelled uncertain. The manifest gives separate counts for unreviewed regions
and disagreements. These selected rectangles support region and appearance
experiments. Training a full-frame detector also requires annotations for
other visible props and the full extent of each ball.

### Optional three-anchor trace guide

For a clearly visible airborne interval, mark the same ball at its first,
middle and last frames. Add those three observations as anchors, confirm they
belong to one uninterrupted flight, then freeze the guide. A separate dashed
purple marker shows linear horizontal / quadratic vertical interpolation using
original source PTS, including irregular frame intervals. The guide appears
only between the selected anchors. Click the visible source ball independently;
the guide never creates marks or enters the exported centers.

A held, falling, uncertain or occluded mark anywhere in the range suspends the
guide. Changing an anchor requires confirming and freezing it again. Changing
the focal ID, importing marks or clearing the guide removes the frozen curve.
A badly spaced middle anchor, insufficient rise and fall, an apex outside the
observed interval or an offscreen curve is refused. Use a wider visible span
or continue without the guide; never bridge a contact or hidden apex.

Once a ghost is displayed, this page retains `model_assisted` provenance for
manual reviews, including after clearing the guide or importing a human review
in the same session. Scripted clicks remain `synthetic`. A generated trace is
visual assistance, not a source annotation, detector output or catch event.
Guide settings and predicted coordinates are not exported.

### Mark the receiving palm

Open the palm controls, choose the hand by its screen side at reception, and
select the palm as the click target. Follow that same hand as it moves. Click
the middle of the palm on each visible frame. Use the occluded or uncertain
state when the center cannot be located. The blue square and the ball marker
can be corrected independently. If the side is unclear, select the unknown
side and retain the observations you can make.

The paired export uses review version 2. It adds a `receiving_hand` and a
`palm` object on every frame. A visible palm has a normalized center.
Occluded, uncertain and unreviewed palms have a null center. A ball-only
version 1 review can be imported and extended with palm marks.

```bash
uv run juggletrack reception-motion gallery/manifest.json focal-flight-review.json --out motion.json
```

The report measures ball center minus palm center in upright source pixels.
Positive x means right and positive y means down. Distance uses both axes.
Relative velocity needs two consecutive frames with both centers visible
and a definite ball state. A missing or uncertain observation breaks the
velocity series. Each measurement retains its original frame and time.

## Match a reviewed flight to saved fitted arcs

`focal-arc-eval` checks whether a saved analysis contains the ball marked in a
checked focal gallery/review. It is an evaluation tool; it does not add catches,
change counts, or infer physical retention from a fitted trajectory.

```sh
juggletrack focal-arc-eval gallery/manifest.json gallery/independent-review.json \
  saved/analysis.json --min-frames 6 --max-median-error-px 21.6 \
  --contact-frames 130 132 --out private/focal-arc.json
```

Choose the minimum overlapping frames and median native-pixel error before
comparing candidates. Only marks explicitly labeled `airborne` contribute.
Held, falling, uncertain, occluded and unreviewed marks cannot establish a fit
match. Positions are evaluated at the gallery's measured presentation times,
only inside each arc's saved time span, and scaled by the full displayed source
width and height. There is no position extrapolation or frame/FPS arithmetic.
Median error is a fit-agreement diagnostic, not proof of ball identity or an
accuracy estimate on unseen footage.

The report says `absent`, `single` or `multiple` and lists every qualifying
arc ID, including uncounted fits. Multiple candidates remain ambiguous. Every
saved arc also has its overlap frames, measured errors and candidate flag so a
rejected fit can be inspected. `counted` means that the arc has a validated
geometric catch in the saved run ledger; `run_member` separately records whether
its ID appears in a run. An uncounted fit has no counted catch time. A catch near
the requested time cannot match the focal ball without spatial flight evidence.

For counted arcs, geometric and reported catch clocks are kept separate. The
optional two inclusive decoded contact frame indices must both occur in the
checked gallery, in order. Their stored times define the interval; signed error
is negative before it, zero inside it including endpoints, and positive after
it. This compares a user-supplied source bracket with an existing event; it does
not infer contact. Omit `--contact-frames` if the gallery lacks either bound.
The saved counter's geometric clock can include its existing projection margin;
the prohibition on extrapolation applies to spatial arc matching.

The checked loader rejects review/gallery source, dimension, clock and frame
selection mismatches. Available saved analysis dimensions and source digest
metadata must agree too. An analysis without source digest metadata is explicitly
`unbound`; a matching declaration is `metadata_source_match`. The latter is
metadata attribution and does **not** verify the source bytes or how the saved
analysis was derived. Paths and plausible timestamps alone never establish
source binding. The report hashes all three inputs, protects them from output
overwrite including filesystem aliases, and replaces a report atomically only
after successful validation.

## Locate a familiar moving ball from reviewed appearances

For props with several colors or a blurred outline, `balls propose-templates`
can search a recording using source examples of the whole ball. Choose short
galleries of individual flights, including both directions where possible.
Mark at least three definite airborne centers per flight. Measure the apparent
radius of the ball in native enrollment pixels. The example uses 49 pixels.

```sh
juggletrack balls propose-templates phone.mp4 \
  --gallery right/manifest.json --review right/flight.json \
  --gallery left/manifest.json --review left/flight.json \
  --radius-px 49 --out results/template-centers.jsonl
juggletrack focal-proposal-eval phone.mp4 held-out/manifest.json held-out/flight.json \
  results/template-centers.jsonl --radius-px 21.6 --out results/localization.json
```

Pass the second stream with `--compare` to score both against the same review.

```sh
juggletrack focal-proposal-eval phone.mp4 held-out/manifest.json held-out/flight.json \
  first/detections.jsonl --compare second/detections.jsonl \
  --radius-px 21.6 --out results/comparison.json
```

The report groups reviewed frames into matches from both streams, only the
primary, only the comparison stream, neither, and unscored review states. The
union count is the number of definite reviewed centers covered by either
stream. Both use the same reviewed frames, radius and confidence threshold.
The report records each stream's source binding separately. Keeping each
`detections.jsonl` beside its own `analysis.json` preserves that verification.
The review labels one ball, so assessing false detections elsewhere in the
frame requires additional labels.

The command takes the first, middle and last airborne mark in each review.
It decodes their source frames and checks the video digest, native dimensions
and original timestamps. On the target it compares local contrast and color
at three scales, then checks that the patch moves relative to both neighboring
frames. It exports up to six peaks per interior frame at the center frame's
recorded time. This is an offline detector. Keep enrollment and evaluation
flights separate.

Use `--enrollment-video earlier.mp4` to try the same prop in a second
recording. The radius scales with the short image dimension. Clothing,
hands, and similar props can match. A matching peak alone establishes
neither flight identity nor a completed catch. Inspect trajectories and
receiving hands before treating additional reports as practice results.

### Review additional receptions outside an existing run

Use `balls review-receptions` to produce a shortlist for a separate review.
Give it the accepted target analysis, registered color profiles for the target
and one or more flight reviews for template enrollment.

```sh
juggletrack balls review-receptions phone.mp4 --accepted-analysis results/analysis.json \
  --profile green.json --profile yellow.json --radius-px 49 \
  --gallery flight-a/manifest.json --review flight-a/flight.json \
  --gallery flight-b/manifest.json --review flight-b/flight.json \
  --out results/receptions-for-review.json
```

For each candidate, the JSON contains a fitted arc, a proposed catch time and
the source frame indices and positions supporting ascent and descent. The
template and enrolled color/motion streams must each follow the fit within
2% of the shorter image dimension on three distinct frames in each direction.
Each stream must see a vertical excursion of at least one enrolled radius on
each side of the apex. The report includes the existing count separately.
Candidates intersecting an accepted run or its observed flight span are excluded.

Use a candidate's `event.t` with `source-review --at` to inspect the actual
ball and receiving hand. This review can find isolated receptions among
missed throws. The candidate list by itself cannot establish a continuous
streak. Both streams observe the same camera frames, and their agreement can
still follow the wrong object.

### Review catches found at a second detector resolution

Save both detector runs for the same original video. The primary directory
is the result you already use. The alternate directory supplies incoming
flights that might account for omissions in that result.

```sh
juggletrack analyze "$VIDEO" --model "$WEIGHTS" --imgsz 640 \
  --no-overlay --save-intermediates --out review/640
juggletrack analyze "$VIDEO" --model "$WEIGHTS" --imgsz 1280 \
  --no-overlay --save-intermediates --out review/1280
juggletrack review-catch-differences "$VIDEO" --primary review/1280 \
  --alternate review/640 --out review/extra-catches.json
```

The JSON includes the alternate flight, its reported catch time and the
original frame times of supporting detections in **both** streams. The
command verifies the video and stream digests and checks observations against
the source frame clock. Each stream must see at least three ascending and
three descending frames, with a vertical extent of at least 2% of the short
image dimension in each phase. The fitted flight must travel twice that
distance horizontally. At least three frames must differ in coverage or
nearest observed center by more than one native pixel across the streams.

The comparison sets aside a candidate within 150 ms of an existing catch or
overlapping an existing counted flight that moves in the same horizontal
direction. It also sets aside conflicting pairs of candidates. These choices
can exclude real simultaneous or tightly spaced catches. Swapping the input
directories reviews the opposite set of omissions.

Inspect each candidate against its incoming ball and the hand that retains
it. Use `source-review --at` with a window before and after `event.t`. Both
inferences see the same frames, and either clock can be early or late.
Candidate files are for visual review. The original catch totals and streaks
stay in the two input analyses.

### Review a suggested catch and save its contact interval

When a saved fit follows an observed ascent and descent but has no automatic
catch, queue it directly for source review:

```sh
juggletrack balls review-fitted-receptions "$VIDEO" --analysis review/640 \
  --out review/uncounted-flights.json
juggletrack catch-review-page "$VIDEO" review/uncounted-flights.json \
  --primary-analysis review/640/analysis.json --out review/uncounted-page
```

If you also ran `live --catch-events` on the same video, add
`--live-session review/live/live_session.json` to `balls review-fitted-receptions`.
The review page brings forward uncounted flights with the same fitted path and
observed time span as a live confirmation. It lists the confirmation number
and the source frame where the counter issued it. Entries added when the
session closed appear separately. A refit can describe the same physical
throw and still have different coefficients.

Step the video through contact before accepting a suggestion. A live
confirmation can follow a ball that slipped past the hand. Repeated
confirmations for a single fit appear together for review. Expand the replay
details to inspect the recording and detector provenance, the processed time
span, and confirmations that could not be linked to a candidate.

Choose **Open saved review** to import decisions from the exact original
report. The page checks the recording, analysis, report digest, candidate
identities and marked source frames before restoring decisions in the new
order. Downloading again saves the decisions against the replay-linked report.

You can move the recording, saved analysis and live ledger together and rerun
the two export commands in the new location. Open the downloaded review in the
new page to restore decisions, unfinished marks and the viewing position. The
page verifies the contents of the replay-linked report, including the ledger
digest. A change to the ledger's folder alone is safe.

For decisions downloaded with an older version, keep the original fitted
report JSON. Use the current `catch-review-page` command with that exact report,
open the old decisions there, and download them again. That download can be
opened on a page regenerated after the move.

This requires the original source-bound detector stream and at least three
distinct observations on each side of a witnessed apex, with 2% of the shorter
image dimension of vertical excursion per side. It preserves fitted coefficients
and all automatic counts. Conflicting uncounted fits are excluded together:
separate fitted IDs do not establish separate physical receptions. This
conservative check can also exclude real tightly spaced catches.
The review anchor is the last observed flight time,
not an estimated catch. Follow the same incoming ball into visible hand retention
before accepting it; a good ballistic fit alone can also end at a miss.
Other candidates remain pending until separately reviewed. Reloading the saved
decisions replaces their state against the same input hashes and baseline count;
it does not add accepted decisions a second time.

`catch-review-page` opens the gap between a proposed landing time and what
actually happened in the recording. Supply the original video, a report from
`review-catch-differences`, `balls review-receptions` or `inspect-profile-flights`,
and the primary analysis that supplied the starting count.

```sh
juggletrack catch-review-page "$VIDEO" review/extra-catches.json \
  --primary-analysis review/1280/analysis.json --out review/contact-page
```

Open `review/contact-page/index.html`. Select a flight and step through the
native-size source previews. The green ring shows the fitted position during
the observed flight. Turn it off to inspect the ball and receiving hand.
Mark the last frame where the ball is definitely free and the first where the
hand visibly retains it. **Accept additional catch** adds one to the starting
count. Use **Already counted** for the same physical reception, **No catch**
for a miss or carry, and **Uncertain** when identity or retention is unclear.
A contact interval can span several frames when blur hides first contact.

Choose the review method and **Download review** before closing the page.
Use **Open saved review** to return to the same suggested catch and source
frame, with the guide as you left it. The file also restores the review
method, decisions and unfinished contact marks. You can step through frames
and save your place before marking contact. **Next pending** takes you to
the next undecided catch and wraps to the start of the list.

Older files open at the first pending catch, or at the first catch when all
have decisions. If you rebuild the gallery with a narrower frame range and
only the saved viewing position falls outside it, the page shows the nearest
available frame and tells you it moved. If a saved contact mark falls outside
the gallery, reopen with the original frame range so the page can verify it.
Accepted additions contribute to the reviewed total. The primary count can
still contain errors. Keep the HTML and its `frames` directory together.
A new export requires a new directory.

### Look for flights missed by both detector runs

Use the experimental `inspect-profile-flights` command when both runs omit
the same flight. It searches the original video for a moving color patch,
fits each detector stream with those additional observations, and keeps
trajectories supported by both sets of raw detections and the color track.
The suggested arrival can occur after retention or along the path of a
missed ball. Check each flight on the review page.

```sh
juggletrack balls register "$VIDEO" --frame "$SAMPLE_FRAME" --pick \
  --sample-hue-width --out review/prop.json
juggletrack inspect-profile-flights "$VIDEO" --primary review/640 --alternate review/1280 \
  --profile review/prop.json --out review/unresolved.json
juggletrack catch-review-page "$VIDEO" review/unresolved.json \
  --primary-analysis review/640/analysis.json --out review/unresolved-page
```

Choose a clear airborne prop outside the part of the clip being evaluated.
The optional flag uses color variation inside the selected circle to set its
hue tolerance. A ball that rotates, blurs or changes illumination can leave
that range. The search reads the supplied profile as saved.

## Inspect observed descent after a counted flight

This optional inspection links saved raw detector observations to counted incoming
fits. It nominates source-review cases when a sequence continues downward below
the receiving height. It produces unresolved proposals and preserves all counts.

```sh
juggletrack inspect-catch-followthrough "$VIDEO" \
  --analysis "$RUN/analysis.json" --detections "$RUN/detections.jsonl" \
  --out review/catch-followthrough.json
```

Use an original-video analysis with source-bound raw detections from
`analyze --save-intermediates`. The output must be a new file. Each proposal
records the counted arc, actual observed detector rows, supporting source PTS,
and the later source time at which its evidence becomes available. The accepted
fit is an offline input, so this is not a measured live-counter delay.

For each proposal, the inspector traces detector observations backward from
the last box that triggered the flag. It then measures their median distance
in native pixels from the nominated incoming flight. The report identifies
competing nearby flights and cases with too few overlapping positions to judge.
Use the suggested inclusive frame range with `source-review --frames FIRST LAST`
to check whether the ball stayed in the hand, left it, or crossed another ball.
The exported JSON preserves the alternative paths and original detector rows.

Coverage reports distinguish a missing seed, insufficient observations and an
assessed path with no flag. Sparse detections can leave every flight unassessed.
A missing flag does not verify retention. Links can switch balls or follow a
carried prop. A real nearby loss can involve a different physical flight from
the nominated arc. Inspect the incoming path and physical identity in the
original source before deciding what happened; a proposal does not establish
that its nominated catch was false. This command neither removes a counted
catch nor labels a drop.

## Review automatic drops against the original recording

Use an analysis from `analyze --save-intermediates` on the original video.
The review command checks the source digest and reads recorded frame timestamps.
Run it with no decisions to list the zero-based drop indices, times and nearest
source frames. Inspect the incoming ball, the hands and what happens afterward.
The existing source viewer displays consecutive full-resolution frames.

```sh
juggletrack review-drops "$VIDEO" "$RUN/analysis.json" --out review/drop-list.json
juggletrack source-review "$VIDEO" --at 4 --before .35 --after .90 --out review/drop-0
juggletrack review-drops "$VIDEO" "$RUN/analysis.json" \
  --retained 0:116:150 --reviewer human --out review/reviewed-drops.json
```

Each mark specifies the drop index and the first and last source frames
inspected. The interval must include the reported time and may extend to
earlier or later physical contact. Use `--retained` when the ball was controlled
or all the props are accounted for, and `--confirmed` when the ball was lost.
Repeat the options to review multiple reports in one command. Omit uncertain
events. They stay in the reviewed drop total and are labeled unreviewed.

Dismissing the drop that ended a run moves its estimated end to the next
remaining drop in that group, or to the group's last fitted landing once
all its drops have been dismissed. That landing can be extrapolated.
The report also records the last counted geometric catch. Other balls can
continue after a real miss. A new launch or catch on its own cannot establish
that the original pattern survived. Reviewing drops preserves every catch
count and produces a separate file from the automatic analysis.

For a loss visually witnessed in the source that has **no matching automatic
report**, add `--observed-loss FIRST_FRAME:LAST_FRAME` (repeat for distinct
losses). These are inclusive, zero-based native source frame indices with
`first < last`; the bracket records the physical loss interval you inspected.
It is not a precise loss timestamp or an interval inferred from a nearby arc.
For example:

```sh
juggletrack review-drops "$VIDEO" "$RUN/analysis.json" \
  --observed-loss 1013:1016 --reviewer model_assisted \
  --assert-no-matching-drop --out review/observed-losses.json
```

First inspect **all** existing alarms, including unresolved and retained ones.
`--assert-no-matching-drop` explicitly asserts that every added loss is distinct
from every existing event, even when their reported times fall outside your
bracket. Disjoint brackets alone do not prove distinct physical losses. Use
`--confirmed` for an existing matching alarm. Additions overlapping any automatic
time, any retained/confirmed review bracket, or another addition are rejected
(inclusive endpoints). Dismissing and replacing an overlapping alarm is rejected;
resolve the original alarm instead. The command cannot discover identity matches
outside these intervals; the reviewer must establish their absence in the source.

Additions require `--reviewer human` or `--reviewer model_assisted`. Schema 2
records them separately in `source_only_losses`, with native frame bounds,
physical source PTS, relative-time bounds and review method. Source and analysis
SHA-256 hashes bind the report inputs. Exact `t`, `arc_id` and `run_index` are
null: no run membership or run end is inferred from proximity. They increase
`drops_after_review` and `confirmed_drops`; `confirmed_automatic_drops` separates
confirmed existing alarms, and `observed_losses` counts source-only additions.
Unresolved alarms remain in both the unreviewed count and the reviewed total.
Every automatic event, catch count and automatic run attribution is preserved.
Existing retained/confirmed decisions keep their run-end behavior above; additions
never change those estimates. The report is a complete review of the supplied
analysis, not an incremental update: repeat previous decisions when regenerating.

## Correct a counted catch after observing the same ball fall

In a source gallery, follow a single incoming ball across the receiving hand.
Mark at least three definite airborne centers on descent and two definite
falling centers after the failed reception. Leave uncertain contact frames
uncertain. A caught ball that the performer later drops is a separate event.

```sh
juggletrack review-failed-receptions "$VIDEO" analysis/analysis.json \
  first/manifest.json first/review.json later/manifest.json later/review.json \
  --radius-px 25 --out reviewed-catches.json
```

Each manifest/review pair declares one failed reception that you identified
in the source. Set the radius in native source pixels. The command checks
the original video, frame timestamps, and the incoming ball's positions
against the saved fits. Removing a reported catch requires one matching fit
and at least three descending observations inside the radius. A loss near a
different ball's reported catch leaves that count alone. Repeated decisions
for the same arc debit it once. The separate ledger lists every retained and
removed catch, the input hashes, the source brackets and the decision for each
window. It gives the count after the supplied corrections. Other catches still
require their own source review.

### Measure a reviewed carry and subsequent release

A ball can descend with the receiving hand after a successful catch. After
marking the individual ball and receiving palm in a version 2 focal review,
export consecutive state intervals:

```bash
juggletrack reception-intervals gallery/manifest.json paired-review.json \
  --reported-catch-t 5 --out /tmp/reception-intervals.json
```

The report lists the observed state spans, native-pixel ball and palm
movement, relative-offset scatter, and the lowest visible ball frame. A
reviewed `held` to `airborne` transition records the last held and first
released frame times. The delay column compares source evidence availability
with the supplied report time; a negative value means the source observation
precedes that report. It does not measure live counter latency.

The reviewer supplies the states. Similar motion, appearance or an upward
turn does not assign `held`: a slipping ball can briefly move with the hand,
and a dropped ball can bounce. Missing individual centers remain uncertain;
missing palm marks split the motion measurements. A one-frame segment has
no measured motion duration. These measurements support source inspection
and leave event counts unchanged.


To measure an unreported loss, omit `--reported-catch-t` from
`reception-intervals`. The report keeps the source times and leaves its
report-relative delays empty.

The same paired review can show how far the ball moved away from the palm
after accounting for uncertainty in both marks. Supply the radial error
bound in native pixels for each object. The example bounds are illustrative; choose them from the particular review.

```sh
juggletrack reception-separation paired-review.json --manifest gallery/manifest.json \
  --ball-error-px 20 --palm-error-px 30 --out review/separation.json
```

Only the observed coordinates enter the calculation. Missing centers interrupt
the measurement; with an unknown error bound the result is unmeasured.
A deliberate release can also increase separation.

Use `--from-closest-approach` to compare each frame to the closest earlier
ball–palm pair observed 40–250 ms before it. This can preserve the point of
contact long enough to measure a subsequent slip. The JSON identifies the
anchor frame and measurement time for each result.

### Compare falling balls with balls carried downward

Use `reception-benchmark` to check how often a motion rule flags a ball seen
falling and how often it flags one still in the hand. A target is one reviewed
ball in one original video frame. A single dropped ball can contribute several
falling frames. Read the case rows to see which motion produced the flags.

Create a study file with one case per version 2 focal review. Use the same
session name for recordings from the same practice session and put the whole
session in one split. File paths are relative to the study file. The example
bounds are estimates of the radial position error in native display pixels.
Choose bounds for your marks or omit an unknown bound.

```json
{
  "schema_version": 1,
  "cases": [
    {
      "video": "practice.mp4",
      "manifest": "terminal/manifest.json",
      "review": "terminal/falling-ball.json",
      "session": "Saturday practice",
      "split": "holdout",
      "ball_error_px": 30,
      "palm_error_px": 40
    }
  ]
}
```

```sh
juggletrack reception-benchmark study.json --out reviewed-motion.json
```

The command checks the source video digest, native frame times and display
dimensions against each review. Overlapping context is allowed. Two targets
in one source frame must have distinct focal IDs, opposite identified hands
and disjoint ball-position error bounds. An alias of the same review cannot
add observations.

Each split and recording has three sets of totals. `downward_separating`
requires the ball to move farther from the palm and farther down relative to
it. `baseline_ball_down` measures the ball's descent on the same observed
ball-and-palm history. `ball_only_down` can also use frames where the palm is
hidden. Each rule compares to the oldest eligible position 40–120 ms earlier
and requires displacement beyond the stated errors and 2% of the frame height.
Missing positions interrupt the corresponding history. Only definite reviewed
centers contribute positions.

For each rule read `flagged`, `assessed` and `targets` together. A missing
palm can leave a falling frame unassessed by the paired rules even when the
ball is visible. The JSON includes the source times, anchor frames, coordinates,
bounds and input hashes needed to check an individual result.

### Record live drop confirmation times

Use the real live loop to measure when its existing confirmation ledger changes:

```bash
juggletrack live path/to/video.mp4 --detections analyzed/detections.jsonl \
  --no-display --drop-timeline /tmp/drop-timeline.json --out /tmp/live-replay
```

`confirmations` records each newly confirmed engine drop, its fitted
`estimated_event_t`, the zero-based source `frame_idx`, and `state_t` when it
surfaced. The report observes the engine's existing ledger; it does not derive
another set of events. `hud_drop_changes` records the drop total returned during
frame processing. A confirmation added by `finalize()` has
`phase: "finalize"`, `finalized_only: true`, and `hud_updated: false`; it uses the
last processed frame and was never shown in the HUD. `stop_reason` distinguishes
end of source, an apparent short read, `--max-frames`, `q`, and Ctrl-C. Early
termination still flushes pending events, so read the phase before interpreting
a final counter increase.

File `state_t` uses OpenCV frame PTS relative to the first successful frame.
`clock_segments` records where that changes to the existing rebased FPS fallback;
`source_pts_s` is null under fallback. The backend's PTS is recorded without
claiming it has been independently checked against the source container. A
webcam uses relative monotonic time from its first successful frame, and never
claims file PTS. File replay includes source/detection hashes and the available
saved detector-source binding. An `unbound` legacy stream is identified as such.
The report cannot overwrite the source, saved detections, their analysis sidecar,
or `live_session.json`, including symlink and hardlink aliases.

An estimated crossing can precede both visible loss and confirmation by seconds.
It is not an advance warning. Confirmation is an engine decision and still needs
same-ball source review to establish a physical drop. Video processing FPS is
not camera capture latency. This option does not change event settings or counts.


For an experimental expert trace, add `--provisional-drops` to the command above.
It requires `--drop-timeline` and adds `provisional.snapshots`, `transitions`, and
`episodes`; it does not change the HUD or counters. Every analysis cadence saves
its actual current nontruncated two-signal drop candidates, including empty sets.
A candidate starts at the observed frame, updates only under unique matching
within 0.15 seconds and 0.10 normalized x, and retracts on its first absence or
ambiguous match. Persistence means at least two consecutive observations spanning
0.20 source seconds. Confirmation follows the unchanged engine ledger, with its
weaker time-only alignment marked explicitly. Session close can confirm or expire
an active candidate but cannot create a new provisional warning.

The window's arc IDs are local fit labels, not physical ball identities.
Snapshots include fitted coefficients and support bounds; the exact contributing
box membership is unavailable. `sparse_support` means fewer than ten fitted
points, a review annotation rather than a rejection rule. Every transition uses
the observed source frame/PTS, never a backdated fitted crossing. Repeated starts
can refer to the same physical ball after a retraction. Development panels included retained balls and unresolved outcomes; this
experimental trace is not a general drop warning.

## Annotate visible blur support separately from centers

`juggletrack streak-review VIDEO --frames FIRST LAST --out PRIVATE_NEW_DIR`
exports a source-only offline HTML reviewer and lossless PNGs at the native
post-rotation decoded dimensions. Frame indices are inclusive and zero based;
no detector predictions are loaded. Open `index.html` locally, drag a visible
extent rectangle, optionally click two support ends, choose state and boundary
uncertainty in native pixels, enter a note, and save the object. Zoom changes
display size only; scrolling retains all original pixels. A reviewer identity
is required before downloading `streak-observations.json`. The original PNG
link allows a separate source check. Work checkpoints in browser storage when
available; download JSON before leaving. A new output directory is required.

These labels have `annotation_kind: visible_streak_support`. Coordinates are
native pixel `extent_xyxy` and optional **unordered visible-support endpoints**.
They do not represent exposure trajectory endpoints, direction, hidden ball
extent or an exact center. Round/held/occluded objects may have no endpoints.
Each observation records confidence, boundary uncertainty, state and a note.
Unlisted objects and frames are unreviewed, never automatic negatives. The
format is deliberately separate from reviewed point centers and is not
silently consumed by the detector training loader.

The downloaded package carries source SHA-256, each native PNG SHA-256, decoded
frame times, review method (`human`, `ai_source_review` or `synthetic`), reviewer
and review timestamp. `--use holdout` marks evaluation material; keep these
packages out of training. Validate a downloaded document with
`StreakLabels.model_validate_json(path.read_text())` from
`juggletrack.data.streak_review` before consuming it. Native bounds and support
ends outside an extent are rejected. Provenance fields record a claim of
review, not independent proof that a human inspected a frame.

Use the original video and the downloaded observations to extract each marked region at its native resolution.

```sh
juggletrack streak-samples practice.mp4 streak-observations.json --out reviewed-regions
```

The command checks the source digest, frame times and original PNG hashes. Each exported patch carries its source rectangle, frame time, state, reviewer, uncertainty and dataset split in `manifest.json`. Airborne and held balls remain distinct. A distractor patch is labeled only within the reviewed rectangle. Holdout marks keep their holdout designation. Frames without marks produce no patches.

## Offline temporal silhouettes

For unseeded dark moving silhouettes, export a separate source-bound review bank:

```bash
juggletrack balls propose-temporal phone.mp4 --out /private/review/temporal.json
```

The output must be a new file. This command uses full source frames with no
profile, seed, ROI, pose or label input. It does not change detector settings or
automatic counts. Its JSON is a review report, not `analyze --detections` JSONL.
Candidates can be props, hair, clothing or background; a center near a prop does
not establish isolated localization or physical identity. Review original pixels.

The fixed recipe resizes the shorter dimension to 540 pixels. It compares current
grayscale with the per-pixel median at source-frame offsets -5, -3, +3 and +5.
Pixels must darken by at least 18 gray levels and have current gray at most 110.
A 3x3 elliptical opening and closing precede connected components. Components
must occupy 0.00008–0.003 of the working image, have width/height 0.4–2.5 and fill
at least 0.3. There is no proposal count cap. Native coordinates use the actual
horizontal and vertical resize ratios, including integer dimension rounding.

`temporal-source-candidates-v1` records source SHA-256, decoded span, recipe and
implementation hashes, library versions and one row per original decoded frame.
Each candidate has finite native-pixel `x_px`, `y_px`, `bbox_px` (left, top, width,
height), component area, fill and mean signed darkening. The last quantity is a
pixel measurement, not calibrated confidence. No detector receipt is advertised.

A row's `observed_t` is its epoch-normalized `VideoReader` source clock, including
the reader's documented PTS fallback. `available_t` is the observed clock five
source frames later: the algorithm is offline and requires future pixels.
`lookahead_delay_s` is their difference, not total live latency. The first five
frames abstain for missing past context; the last five abstain for missing future
context and have null availability and delay. A short clip may consist entirely
of abstentions. These edge rows have empty candidates. Processing retains only a
bounded window of reduced grayscale frames, and the JSON contains geometry and
measurements without image arrays or duplicate detector streams.

### Find a starting box from moving fragments

When the detector misses a ball, two parts of its silhouette can still
move together. To list nearby parts with compatible motion, run

```bash
juggletrack balls propose-temporal practice.mp4 --pair-fragments --out review/motion-bank.json
```

Each frame keeps the original temporal components in `candidates`. The new
`fragment_pairs` and `moving_singles` lists carry one-based ranks and
zero-based indices into the current and previous frames' components. Pair
centers weight the two centroids by their areas. Their boxes enclose both
components. Pair rank favors similar displacements, close regions and
similar areas. Single rank favors stronger darkening among components with
a plausible previous position. Rank expresses geometric preference, not a
probability that the box contains a ball.

To inspect a rank on the original pixels, use that frame number and rank.
For example, if frame 91 has a first-ranked pair, run

```bash
juggletrack balls inspect-motion-seed practice.mp4 --frame 91 --kind pair --rank 1 \
  --max-frames 8 --preview-merged-seed --out review/pair-91
```

Open `review/pair-91/index.html`. Turn on the overlays to see the two
predecessor regions, their current boxes, and the enclosing box that starts
the tracker. Use `--kind single` to inspect an individual component. The
command recomputes the candidates from the video and needs no drawn region.
The output directory must be new. `report.json` records the original image
digests, selected components, native times and conditional results. The
optional foreground preview can suggest unconfirmed positions when the
ordinary track stops on its first step.

Check the **availability frame** before interpreting any motion. A proposal
on frame 91 requires pixels through frame 96. Positions recovered on frames
92–95 are already in the past when the seed first becomes available. Similar
motion can join two separate balls or pieces of clothing. Use the raw images
to judge what the regions belong to.
[Measured seed accuracy and false joins](practice-results.md#starting-a-track-from-two-motion-fragments)

### Inspect a changed region against its background

A ball leaving a location can produce as much brightness change as a ball
entering it. To see which location currently contains the stronger contrast,
generate a bank of both lightening and darkening regions.

```bash
juggletrack balls propose-temporal practice.mp4 --occupancy-context --out review/contrast-bank.json
juggletrack balls inspect-motion-seed practice.mp4 --kind occupancy --frame 198 --rank 1 --out review/contrast-198
```

Choose a frame from the bank and an `evidence_rank` on that frame. Ranks
start at one. The inspection recomputes the selected region from the video.
In `index.html`, four grayscale crops show the same rectangle on the previous,
observed and next frames and in the temporal median. The score subtracts the
median image’s local contrast from the observed image’s local contrast. Each
contrast is the mean absolute difference between the pixels inside the box
and the median of its own surrounding three-pixel ring at working resolution.
A positive score means the region stands out more in the observed image.
The previous and next crops help a reviewer see motion. The numerical score
uses the unrounded median. The displayed PNG rounds it to an 8-bit gray level.

The source menu includes the original color frames used for the median,
at offsets −5, −3, +3 and +5. The earliest possible decision is five frames
after the observation. The full candidate bank preserves low and negative
scores. A smooth prop can hide textured background, and a face can have
stronger local contrast than the ball. Inspect a lower rank to compare.
Boxes too small for the tracker still open in the gallery.

[Results on phones and on newly exposed background](practice-results.md#distinguishing-a-ball-from-the-background-it-uncovers)

### Compare five-frame motion paths

To compare the same possible flight across five successive frames, give the
first native frame number. Each frame contributes its original occupancy
components. The report shows their indices and the source pixels around them.

```bash
juggletrack balls inspect-motion-paths practice.mp4 --first-frame 197 --out review/paths-197
```

Open `review/paths-197/index.html`. Use the rank selector to compare five
source crops. Select a crop to open its full frame in color. The camera
selector compares a search that estimates camera translation with one that
assumes a fixed camera. When translation cannot be estimated reliably, the
first search abstains. A moving ball can dominate the estimate on a plain
background, so inspect the fixed-camera result too. For a fixed-camera
export alone, pass `--fixed-camera`.

If the observed ball is missing from the retained paths, click its box in
the original frame or look up its component index. The gallery gives a
`--through FRAME INDEX` argument. For example, if the box is component 27
on frame 197, run

```bash
juggletrack balls inspect-motion-paths practice.mp4 --first-frame 197 --through 197 27 --out review/paths-197-picked
```

This rerun uses a reviewer’s selection. The selected component bypasses
the per-frame cutoff and the other four frames are searched near it. Indices
are zero-based positions in the original component lists. Five observed
components can still belong to different props. The ordinary search keeps
up to 32 components per frame, up to 256 partial paths per extension and
up to 100 ranked paths. The source evidence panel records the pruning.

A path starting on frame 197 uses observations through frame 201 and
temporal background pixels through frame 206. The receipt gives the native
PTS, elapsed time from the first and last observations, source hashes and
underlying frames. Each output directory must be new.
[Phone and synthetic results](practice-results.md#following-a-ball-across-five-frames)

## Label visible prop and hand pixels

Use this review when a component follows a plausible center but may also
include a hand, a different ball or the background. Export frames from the
original video and open the source gallery locally.

```bash
juggletrack source-review practice.mp4 --frames 59 63 --out contact-gallery
```

Follow the pixel-labeling link in the gallery. Select the frame, give the
ball a focal ID, choose the review method and mark its visibility. Use native
pixels for close work. Click around each region whose label you can resolve
and finish its polygon. Multiple regions can share a label. Leave motion blur
and ambiguous edges unmarked. Different labels must have disjoint pixels,
including their edges. Save a review JSON for each frame before closing the
page. The file identifies the original video, native PNG bytes, decoded frame
index and original presentation timestamp.

Freeze the reviews independently of the masks to be compared. For each method,
export the selected component as a native-size, single-channel 8-bit PNG.
Use 255 for selected pixels, 0 everywhere else, and an all-zero image when
the method emitted no component. At prediction time, bind the producer's
mask to the frame and focal ID it used. Record any initialization or manual
correction in `--inputs`. The producer supplies that correspondence.

```bash
juggletrack bind-prop-mask contact-gallery/manifest.json ordinary.png \
  --frame 60 --focal-id bag-A --method ordinary --inputs 'box on frame 59' \
  --out ordinary-60.json
juggletrack bind-prop-mask contact-gallery/manifest.json candidate.png \
  --frame 60 --focal-id bag-A --method candidate --inputs 'box and starting velocity' \
  --out candidate-60.json
juggletrack prop-mask-eval contact-gallery/manifest.json prop-pixels-frame-60.json \
  ordinary-60.json --compare candidate-60.json --out comparison-60.json
```

Read `marked_px` for the size of each labeled region and `covered_px` for
its intersection with a prediction. Higher target coverage and lower hand,
background or other-prop coverage are desirable. `unmarked_predicted_px`
retains the portion with no assigned label. A zero denominator yields a null
fraction. A reviewed **absent** frame counts every selected pixel as false
for that ball. Use **uncertain** when occlusion or blur prevents a decision.
These partial labels support marked-pixel agreement. Full-object precision
and intersection over union require exhaustive masks.

## Check where ball and hand features move

In a source gallery, mark the same focal ball and the same part of the hand or
wrist on two consecutive frames. Draw the second review from the source image
before looking at suggested tracks. Use **Absent** if the focal ball has
verifiably left the camera view. Another ball or the hand can remain visible.

```bash
juggletrack prop-flow-eval contact-gallery/manifest.json frame-59-review.json \
  frame-60-review.json --video practice.mp4 --out flow.html
```

The HTML contains both original frames. Toggle the ball or hand features and
switch to native pixel scale to inspect their destinations. Use a JSON output
filename for individual feature coordinates, statuses, presentation times and
counts. The same `--video` option is available on `prop-mask-eval`. It checks
the original video hash and timestamps, then decodes from frame zero to
verify the exact reviewed pixels. A review and a gallery can agree with one
another while both assign an image to the wrong frame on variable-rate video.
Omitting the video confines validation to the gallery and the bound artifacts.

The evaluator samples up to 64 texture features per marked class on the first
frame. It tracks each feature forward and back. A point must stay in view and
return within 1.5 native pixels of its start. The stationary comparison leaves
the same starting points in place. Both are scored against the second review.
An endpoint on unmarked pixels has unknown agreement. Every accepted target
endpoint after a reviewed disappearance counts as a false continuation.

Relative movement is the difference between the two median displacement
vectors for points that land on their original class. It is reported only
when at least three features per class meet that condition. These counts
describe the sampled features and depend on the extent of the reviewed
regions. A dropped track alone says nothing about whether the ball was caught.
