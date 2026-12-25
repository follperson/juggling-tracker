# Generate a synthetic juggling dataset

This command creates labeled images for training and four video types for testing the tracker. Choose a new output directory.

```sh
uv run python -m juggletrack.data.synthetic --out /tmp/juggle-sim \
  --seed 17 --scenes 8 --frames 165 --fps 24 --width 320 --height 240 \
  --radius 4 --modes cascade drop held negative --video
uv run juggletrack analyze /tmp/juggle-sim/sources/scene_0001/scene.mp4 \
  --detections /tmp/juggle-sim/sources/scene_0001/detections.jsonl --out /tmp/drop-replay
```

A cascade alternates hands. A drop follows the same throw physics through a missed catch, floor impact and bounce. A held-ball scene has three balls moving together. A negative scene contains only background and clutter. Modes repeat in the order supplied. The default set contains cascade, held and negative scenes. For drop scenes, allow enough frames for the ball to reach the floor.

The seed controls each scene's background, throw spacing, flight height, hand spacing and position in the frame. Balls keep the same color and instance ID through a scene. A ball first appears at its first release. The display uses simple shaded discs, a fixed camera and a static background. Held balls have no visible human hands. Use `--clutter` and `--noise` for background variation and `--occluder .48 .35 .53 .72` for a foreground rectangle in normalized left, top, right, bottom coordinates. An unobstructed disc spans `2 * radius + 1` source pixels.

To make a static patch in the first ball's hue for a controlled appearance comparison, add `--ball-color-backdrop X0 Y0 X1 Y1` with normalized xyxy coordinates, for example `--ball-color-backdrop .20 .25 .80 .75`. The darker patch is painted behind the balls; it does not alter the instance masks, boxes, events, or random background generation. The patch follows the overridden first-ball shade when `--ball-rgb` is set. Omit `--ball-color-backdrop` when comparing color pairs that require identical backgrounds.

Use `--ball-rgb R G B` to give every ball the same base color, with three integer
channels from 0 through 255. For example, `--ball-rgb 0 0 0` renders black balls
and `--ball-rgb 240 240 240` renders bright balls. Repeat the same seed and all
other settings for paired scenes: geometry, masks, labels and events remain identical.
The selected RGB is recorded in each scene manifest; omitting it preserves the defaults.

Use `--two-tone` to add a rotating white half to each colored ball. During a crossing flight the
panel turns at 1.5 revolutions per second, reversing direction for the return throw.
Carried and stationary balls retain their orientation. Use `--motion-blur` to expose each frame
over the preceding frame period. The renderer averages four equally spaced samples of the
simulated trajectory. Frame zero uses its instantaneous image. Use both flags together, or
run all four combinations with the same seed to measure their separate effects.

For blurred frames, the instance mask covers the pixels occupied during any exposure sample.
Where two balls contribute to the same pixel, the ball visible in more samples owns it.
Ties go to the higher ID. A ball can contribute color without winning a mask pixel. The
box encloses the winning pixels, while `projected_center` records the physical center at
exposure end and can be null if the ball has already left. The visible box midpoint can
trail the ball during a throw. Scripted events stay on the physical clock.

Add `--exposure-tracks` to export `exposure_tracks.json` for supervised streak
experiments. Each image records exposure start/end times and persistent instance
IDs. Each instance has visible raster area, centroid and bounding box at both
exposure boundaries and at each contributing midpoint sample. Hidden boundary
observations have zero area and null centroid/bbox; first/last visible sample
observations are separate and never substituted for hidden endpoints. These
centroids describe visible pixels, not the physical center of a partially hidden
ball. The first frame and sharp frames have zero-duration exposure.

`sample_union_visible_area` counts the union of the instance's visible midpoint
pixels before overlap arbitration; `assigned_mask_area` counts its final mask
pixels. Both are pixel counts, not a fraction of the exposure duration. A moving
instance can contribute color yet lose every final mask pixel. The finite
sample union is not a continuous ground-truth trail. Completely hidden instances
can appear in this auxiliary export with no visible observations, while COCO
and replay boxes continue to omit them. Enabling this export changes no images,
masks, annotations, scripted events, or detector behavior.

## Outputs

| File under each scene | Contents |
|---|---|
| `images/*.jpg` and `annotations.json` | COCO images, empty frames and visible boxes. Each annotation also carries the projected center, instance ID and visible area in pixels. |
| `masks/*.png` | Lossless 16-bit instance IDs. ID zero is background. Occluders and foreground balls remove covered pixels from the ball behind them. A fully hidden ball produces no box. |
| `detections.jsonl` | Replay proposals centered on the visible bounding boxes. An occluded box center can differ from the physical center. |
| `manifest.json` | Seed, camera dimensions, source clock, sampled physics, render settings, and scripted throw, catch, missed-catch and floor-impact times within the clip. |
| `scene.mp4` | Optional video of the image sequence at the specified frame rate. Masks and boxes describe the raster before compression. |
| `exposure_tracks.json` | Optional visible per-sample and boundary observations with source times and persistent IDs. No hidden center or trail is inferred. |

The top-level manifest records whole-scene train and validation assignments. A small split may cover only one mode. The usual training command consumes `dataset/data.yaml`.

```sh
uv run juggletrack train /tmp/juggle-sim/dataset/data.yaml \
  --model yolo11n.yaml --epochs 1 --imgsz 64 --device cpu --project /tmp/juggle-train \
  --skip-data-check
```

The [training data check](training-data.md) refuses generated scenes, because nobody audited their labels. A smoke test skips it.

Use fixed seeds and library versions to reproduce the same labeled frames. Generated masks, footage and weights belong outside Git. A training smoke test establishes that the model loader accepts the data. Measure localization, false detections and timed catches on real recordings to evaluate whether the data improves a detector. [Research plan](research-plan.md#synthetic-data-for-detector-research)

## Follow a ball at the image boundary

Generate two 30-frame lossless clips with the same starting pixels. A ball
approaches the selected edge and remains partly visible on frame 5. In
`reversal` it turns back while still visible. In `reentry` it leaves the
image on frames 6–10 and reappears on frame 11. A second ball of the same
color stays near the edge. On the way back, the focal ball passes behind a
screen inside the image.

```sh
juggletrack synthetic-edge-pair --edge top --seed 0 --out edge-pair
juggletrack inspect-seed-track edge-pair/reentry/scene.avi \
  --seed-region edge-pair/reentry/seed.json --out reentry-track.json
juggletrack synthetic-edge-eval edge-pair/reentry reentry-track.json --out reentry-score.json
```

Repeat the last two commands with the `reversal` directory and new output
filenames to compare outcomes. Choose `left`, `right`, `top` or `bottom`
to change the approach. The background varies by seed. Keep both members
of a pair together when splitting data because they share a background
and six identical initial frames.

Each scene contains a seed rectangle bound to the video, a `truth.json`
row per frame with the source timestamp, and a lossless 16-bit instance
mask. ID 1 is the focal ball, ID 2 the other ball and ID 0 the remaining
pixels. A clipped ball can still have visible pixels when its projected
center lies outside the image. Its visible centroid is null during a
complete exit or occlusion. The generator checks every decoded frame and
container timestamp against the rendered input.

The score records which visible instance occupies the pixel nearest each
reported center. The breakdown by visibility and the first visible
re-entry distinguish a tracker that follows a reversal from one that stops
and misses the returning ball. The seed is excluded. Set `--max-frames` on
`inspect-seed-track` to score a shorter interval.

### Test a same-color replacement at the boundary

```sh
juggletrack synthetic-edge-pair --scenario disappearance --edge left --seed 71 --out edge-removal
juggletrack inspect-seed-track edge-removal/replacement/scene.avi \
  --seed-region edge-removal/replacement/seed.json --out replacement-track.json
juggletrack synthetic-edge-eval edge-removal/replacement replacement-track.json --out replacement-score.json
```

Both eight-frame clips show the same approaching target through frame 3.
The target disappears from both scenes on frame 4. In `removed` the border
stays empty. In `replacement` the second prop appears at the expected
position with the same radius and color. Any center on ID 2 there is a
false continuation of the first prop. The `removed` visibility state has
zero focal pixels and no projected focal center. Replay both scenes with
the same tracker settings to measure the effect of the distractor.

### A control for advance warnings

Generate a cascade and a drop with the same seed and settings in separate directories. A missed reception follows the same ballistic trajectory as a successful one up to hand contact. In three such pairs (seeds 17–19, 160×120, 30 fps, 195 frames), all 328 frame pairs before the missed catch were byte-identical. The first image differences occurred after the missed catch and before floor impact. A warning system can use these examples to test for accidental access to future frames. Evidence for a *pre-catch* warning needs a real cue before reception, such as a ball outside the juggler's reach, and real successful catches under comparable conditions.

### Score catches and drops by physical flight

```sh
juggletrack synthetic-catch-eval /tmp/juggle-sim/sources/scene_0001/manifest.json \
  /tmp/drop-replay/analysis.json --tolerance-px 4.8 --out /tmp/drop-catch-score.json
```

Use one scene manifest and choose a center tolerance in native pixels. The example
uses 2% of the shorter side of a 320×240 image. The evaluator samples the
reported arc and every time-overlapping scripted flight on the original frame
clock. A match requires at least six sample times by default, more than half of
the arc's in-clip frames, and a median center distance within tolerance.

The report lists each expected reception, missed throw, and flight still
airborne at the end. Every reported catch has one status. A uniquely associated
completed reception earns one match. Further reports on that flight are
duplicates. A reported catch on a scripted miss or an unfinished flight has
its own status. An ambiguous report has several candidate flights. An
unsupported report has insufficient agreement with any flight. The two signed
time errors compare the reported contact and geometric landing with the
scripted arrival at the hand plane. A negative value is early.

The simulator supplies the physical trajectory even behind an occluder, so
this score measures the identity of a fitted flight. The per-frame masks are
still needed to measure detector visibility. New video manifests include a
digest of the rendered MP4. For older scenes, a saved analysis can match the
digest of the sibling video. A replay analysis without source digest metadata
is marked unbound.


The `drops` section checks each reported drop against the same scripted flights.
For a missed ball with a recorded floor impact, its incoming trajectory extends
through the fall to the floor. A report on a retained ball can therefore be
identified even if its time agrees with the miss of a different ball. Each
scripted miss can be matched once. The report gives separate signed errors
relative to the missed reception and the floor impact, and counts scripted
receptions of surviving balls after the miss. These are event timestamps.
Measuring warning lead time requires the time when a live warning was issued.

### Keep the surviving balls in play after a drop

Use the `drop-continue` mode to generate a three-ball cascade in which one
ball misses the hand, falls and bounces. The other two balls stay on their
original cadence and alternate hands. The dropped ball's subsequent turns
are empty. The scorer reports each surviving prop's identity and the number
of actual launches after the miss. A stop-on-drop scene with the same seed
has identical early images and lets you isolate the effect of continued throws.

```sh
python -m juggletrack.data.synthetic --out /tmp/juggle-continued --scenes 2 \
  --modes drop-continue --seed 31 --fps 30 --frames 195 --radius 10 --video
```

### Test identity across rendered occlusion

This probe asks whether the ID on the last definite visible disc returns on the
same physical ball after a rendered rectangle hides it. It uses paired cascade
scenes with identical seeds, physics and camera settings. The foreground rectangle
is a controlled geometric occluder; it does not depict a hand.

```sh
PYTHONPATH=src uv run python scripts/synthetic_occlusion_probe.py \
  --out /tmp/juggle-occlusion-probe --seeds 17 18 19
```

Choose a new output directory. The runner renders clean and occluded scenes,
executes the public `juggletrack tracks` command on the renderer's visible-box
proposals for motion and nearest association at 0.2 and 0.6 second retention,
and writes per-interval reports and `summary.json`. It also scores persistent
instance IDs as a positive control and exchanges two IDs on one post-gap frame
as an identity-switch control. Other prop proposals remain present. These are
association tests with oracle visible boxes, not learned-detector results.

To score a different **source-bound** track export against an existing pair:

```sh
uv run juggletrack tracks /tmp/juggle-occlusion-probe/seed17/occluded/detections.jsonl \
  --video /tmp/juggle-occlusion-probe/seed17/occluded/scene.mp4 \
  --method motion --out /tmp/occlusion-tracks.json
uv run python -m juggletrack.eval.synthetic_occlusion \
  /tmp/juggle-occlusion-probe/seed17/clean \
  /tmp/juggle-occlusion-probe/seed17/occluded \
  /tmp/occlusion-tracks.json --radius-px 3 --out /tmp/occlusion-score.json
```

The scorer verifies video digests, original ffprobe frame PTS without fallback,
paired scene settings, persistent physical centers, and every mask's instance
areas. The occluded mask must equal the clean mask with the foreground rectangle
removed. A detection outage alone cannot create an eligible rendered interval.

An interval must include a fully hidden target frame. Its partially visible
frames are withheld from identity scoring. Adjacent overlap with another prop
can extend the withheld region by up to 0.2 seconds to find full-disc anchors.
Clip boundaries, partial-only losses, any complete target disappearance in the
clean reference, and boundary physical centers within twice the scoring radius
are excluded and retained in the report. All surviving props compete at the
anchors. The pre-gap ID is frozen once; a perfectly localized new post-gap ID is
`missing_fixed_id`, and the frozen ID on another physical ball is
`identity_switch`. Reports include pre/post source PTS, hidden and withheld frame
indices, competing post-gap identities, and input hashes. Only the two anchors
are scored; this does not prove correct identity throughout the hidden interval
or after the first reacquisition.

In the November 30, 2026 local run (seeds 17–19, NumPy 2.5.1, OpenCV 5.0.0),
14 intervals were eligible and 19 excluded. Pre/post elapsed times ranged from
0.467 to 0.767 seconds. Persistent-ID controls passed all 14, and all three
injected exchanges were classified as switches. Motion association with 0.2
second retention resumed the same ID in 2/14, switched in 3/14 and lost the fixed
ID in 9/14. With 0.6 second retention it resumed 8/14, switched 3/14 and lost
3/14. Nearest association at either setting resumed 0/14, switched 13/14 and
lost 1/14. Longer retention helped these synthetic motion examples but did not
resolve identity switches; no production parameter was changed. These chosen
scenes and settings establish a reproducible failure probe, not an unbiased
accuracy estimate or evidence of recovery through real hands.

## Opt-in moving reception pair

```bash
uv run python -m juggletrack.data.reception_pair --out /tmp/reception-pair
```

This separate fixture leaves historical scene modes and defaults unchanged.
It writes two three-second, 640×480, 30 fps videos with identical ingress and
identical lowered-palm motion. A schematic support digit closes under ball 1
at frame 30 in `capture`: the ball follows a smooth downward carry, turns,
and releases at frame 60 into ballistic flight. In `miss` the digit stays open;
the ball passes just outside the palm edge, falls under the same gravity, and
bounces at the floor with restitution 0.45. The two stationary props remain
visible and keep physical IDs 2 and 3. Ball 1 keeps its ID during possession,
release, loss and bounce.

`truth.json` contains per-frame physical centers, palm proxy, support and phase;
`manifest.json` gives exact continuous event times and first observed frames.
Encoded video PTS are read back with ffprobe and checked against the sampled
physics clock. Visible instance masks, annotations and replay boxes use the
existing renderer contract. This is an idealized contact impulse and schematic
hand, with no modeled hand occlusion or biomechanical claim. It is controlled
known truth, not evidence of real-video retention accuracy. The existing
cascade catch scorer assumes a full cascade schedule and does not apply to
these isolated actions; zero reported events cannot establish discrimination.

The same `synthetic-catch-eval` command accepts a file replay's
`live_session.json` when the replay used `--catch-events`. Keep the rendered
`scene.mp4` beside the scene manifest so the evaluator can check the ledger's
source hash and the original frame timestamps. Each live report keeps its
confirmation order and local fit, even if other windows reused the fit ID.
The report distinguishes the estimated reception time from the frame where
the counter issued it and identifies confirmations made during finalization.
The denominator covers the full scripted scene, including any portion after
an early stop. Drop-identity scoring uses an offline analysis with drop fits.

### Paired ball color measurement

A December 1 diagnostic used seeds 31, 32 and 33 at 480×360, 24 fps, 72
frames and a six-pixel ball radius. Each seed supplied cascade and held scenes
in three appearances plus a ball-free scene. The default, charcoal
(`--ball-rgb 42 42 42`) and light gray (`--ball-rgb 180 180 180`) versions
had identical masks, COCO annotations, replay labels, events and physics.
The backdrop and lighting settings were fixed across the three appearances.

Both methods received the same decoded JPEG frames. The temporal method
uses frames three and five steps before and after the current frame, so
both were scored on frames 5–66 inclusive. Each visible-mask centroid could match one returned center
within six native pixels. The v3 run used 640 pixels and confidence 0.05.

| Cascade appearance | Visible centers | v3 matches | Temporal matches | v3 unmatched boxes | Temporal unmatched boxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default palette | 394 | 159 | 379 | 45 | 1 |
| Charcoal | 394 | 249 | 369 | 56 | 5 |
| Light gray | 394 | 190 | 354 | 39 | 5 |

Both methods also found carried charcoal props (263/558 for v3 and 442/558
for temporal regions). Both returned zero boxes in the 186 ball-free frames.
The dark-prop failure on the real indoor phone recording did not recur here.
The procedural backgrounds include static clutter and omit the moving hair
and clothing that complicated the phone test.
