# Research plan for counting a practice session

> The [December 1 improvement evaluation](practice-results.md#december-1-evaluation)
> covers catch counts, timing, dark-prop tracking and pattern recognition.
> The observations below document the earlier research plan and its baselines.

Can a juggler trust the reported streak, tell where it ended, and correct a mistake by replaying the recording? Start with normal-speed phone video of a solo three-ball cascade. Preserve separate evidence for other ball counts, patterns and camera setups as they enter the study. The unit of generalization is a new practice session.

## Sampling a practice video

A scripted 60-throw cascade at 30 fps yielded 60, 60, 60, 7, 6 and 0
catches at strides 1 through 6. The CLI warns when skipping frames exceeds
the static filter or linking interval. It also suggests a full-rate retry
when strided analysis reports zero catches. These warnings leave the
counts unchanged. Even below the warning thresholds a short flight can
have too few samples. [Issue #42](https://github.com/follperson/juggling-tracker/issues/42)
tracks recovering those flights without adding spurious catches.

The [experimental sparse retry](practice-results.md#following-a-cascade-with-skipped-frames)
now follows distinct balls in that stride-four simulation. The seven
original reports matched no scripted trajectory. The retry matched 57
of 60. The saved recordings showed no gain. Next, test interruptions
and missing launch observations before relaxing the requirement for
continuous tracks.

A full-rate retry can now skip detector batches outside a selected attempt
when the user omits `--save-intermediates`. A 90-second simulated recording
put the 60 throws in the middle 30 seconds. With scripted detections and
the same time limits, both versions counted all 60 at stride one. The
detector processed 900 instead of 2,700 frames in single-frame mode and
928 instead of 2,700 with batches of 16, including the first batch for
GPU startup. All batches kept their original alignment. The program
still decoded all 2,700 frames. At stride four both versions reported
seven. Even at full rate the tracker can count a missed reception when
a spare ball replaces the original.

## What led to this plan

| Observation | Decision | Evidence |
|---|---|---|
| The extraction candidate matched 498 of 501 trusted reference flights. Across the full reference set it still produced 14 duplicate or unmatched catches against a ceiling of 10. | Retain the recall and overcount gates together. Use the reference corpus to detect regressions while gathering independent practice-session labels. | [Extraction candidate](https://github.com/follperson/juggling-tracker/pull/47), [flight reference](https://github.com/follperson/juggling-tracker/pull/46) |
| Two independent model-assisted visual reads found 14 definite catches and one boundary catch in a five-second indoor window. The saved input yielded zero counted catches. A held ball and an airborne ball both look like successful detections in a raw box total. | Measure airborne visibility before changing event thresholds. Keep the exposed recording in the diagnostic set and preserve its uncertainty. | [Indoor detection issue](https://github.com/follperson/juggling-tracker/issues/51), [reviewed-frame protocol](benchmarking.md#reviewed-frames-from-practice-recordings) |
| A moving held ball can produce a phantom catch, and a low final catch can trigger a drop. | Include deliberate collections, pickups and motion with no juggling as controls in every end-to-end comparison. | [Held-ball case](https://github.com/follperson/juggling-tracker/issues/48), [drop evidence](https://github.com/follperson/juggling-tracker/issues/40) |

### First controlled experiment

On that indoor recording, a model-assisted reviewer inspected six preselected, evenly spaced raw frames before opening their predictions. It marked ten definite airborne balls, six held balls and two ambiguous centers. The count came from separate temporal reviews. All current annotations await human sign-off. The reviewer froze the centers and a 60-display-pixel radius before scoring. Two full-video passes used identical local v3 weights, confidence 0.05, NMS IoU 0.7, stride one and one CPU thread. The historical saved detections have incomplete model provenance and are scored separately.

| Detector input size | Boxes on full recording | Airborne centers matched | Held centers matched | Judged positives / judged predictions | Counted catches in window | Decode + inference |
|---|---:|---:|---:|---:|---:|---:|
| 640 | 878 | 0/10 | 3/6 | 3/4 | 0 | 22.8 s |
| 1280 | 2,090 | 0/10 | 0/6 | 0/6 | 0 | 51.6 s |

Both passes processed all 1,102 frames. At 1280 the extraction candidate found two arcs over the recording and formed zero runs. At 640 it found zero arcs. The saved historical detections also matched zero of ten airborne centers at the declared radius. A 90-pixel radius credited one historical box on the neck near an airborne ball. Keep a visual error check alongside the scalar score. Each timing is a single pass, including decode, on the same machine. The six frames come from one camera and one short interval.

**Decision.** Keep the default input size. Doubling it cost time and failed to recover a catch in the reviewed window. The next diagnostic is a densely hand-labeled development sequence passed through the same event pipeline. It can distinguish inadequate detection continuity from extraction failure even with good centers. The source recording, per-frame labels, model digest and outputs are in the owner's private experiment record. The command and a synthetic end-to-end test are available in the repository. [Reproduction protocol](benchmarking.md#reviewed-frames-from-practice-recordings)

### Check against a complete practice recording

Choose the shortest of the other available normal-speed recordings by duration before reading its frames. Two model-assisted reviews agreed on 14 catches in the regular cascade, including the final collection. All 14 contact brackets overlapped between readers. The first reviewer had seen an earlier whole-clip tracker summary. The second counted independently from raw video. A later behind-the-back movement obscured possible receptions, leaving the whole-clip count at 14–17 pending human adjudication.

On the same 876 saved detections, main at `c772c28` counted four catches in one run and the extraction candidate at `5d08359` counted seven in one run. Both reported zero drops. Their run boundaries overlapped the reviewers' representative interval by 0.924 and 0.923 temporal IoU respectively. The candidate found the run and understated its count by half. This is why the recorded-review milestone tests both streak length and boundaries, and asks the juggler to settle ambiguous endings. [Candidate change](https://github.com/follperson/juggling-tracker/pull/47)

## Package a contributed recording

For a volunteer session, ask what the contributor permits and keep their grant
with your private study records. Use a stable creator alias across that person's
sessions. Use the same session alias for different views or edits of one take.
For example, if the contributor permits private source review, run

```sh
juggletrack practice-intake practice.mov --out private/session-a \
  --creator-group person-01 --session-group morning-session \
  --source-kind camera-original --continuity continuous \
  --allowed-use private-review
```

The new directory contains a byte-for-byte copy named `original.mov` and a
`manifest.json`. The manifest records the SHA-256 digest, displayed dimensions,
decoded frame count and first-to-last native playback timestamp span. The span
excludes the last frame's display duration. A missing or inconsistent native
clock is recorded as unavailable. Use capture timestamps when an experiment
requires confirmation that playback matches real-world elapsed time.

Choose `published-copy` for a publisher's encode, or `unknown` when the source
is unclear. Continuity can be `continuous`, `edited` or `unknown`. Repeat
`--allowed-use` for each expressly permitted use among `private-review`,
`private-evaluation` and `training`. An optional `--permission-note`
can reference the grant. These fields record the collector's declarations.
They confer no additional rights. The private copy retains embedded metadata.
Identify duplicates and group related takes before assigning a study split.

Open a window of the packaged recording for source-only review, for example

```sh
juggletrack warning-review private/session-a/original.mov \
  --frames 30 90 --out private/session-a-review
```

A December 6 workflow check used two previously reviewed phone files from
one owner. After moving each package to a new directory, source review
opened the same native frames with the same digest. The recordings contained
506 and 1,102 frames with first-to-last playback spans of 16.80 and 36.63
seconds. They remain two historical sessions from one creator. Neither
package added a new permission or an independent evaluation participant.

## Collect and label

1. **Start with recordings already available.** Register source hash, acquisition session, performer alias, setup, device/orientation, displayed dimensions, source clock, ball count, pattern, framing, lighting and permission for research, training and publication separately. Leave unknowns explicit. Group crops, re-encodes, near duplicates and clips from one take together. Existing clips whose results influenced an experiment remain diagnostics. [Previously observed split leakage](https://github.com/follperson/juggling-tracker/issues/38)
2. **Collect a development pilot.** Proposed initial quota is twelve independent sessions from at least four performers. Include head-to-toe and tight framing, bright and dim light, portrait and landscape, with variation across people within those conditions. In each setup record an uninterrupted run, deliberate collection, a miss and pickup, and a short period of handling balls without juggling. Keep complete takes and record natural mistakes separately from staged misses. Review consent before adding any footage to a training or public set.
3. **Freeze a separate evaluation cohort.** Recruit fresh performances and new performers before selecting a detector or thresholds. Assign whole sessions and performers to training, development or final evaluation. Publish a dated, versioned split manifest containing opaque IDs. Keep the source-to-ID key private. Once a final cohort drives a design change, record the exposure and collect a replacement for the next release claim.
4. **Label what the person did.** On raw video, independent readers mark a launch, an airborne reception, a deliberate collection, an uncontrolled miss and a pickup. Count one catch for each airborne ball visibly brought under control, including the final collection. A hand-to-hand transfer without flight contributes zero. Start a run at its first launch and bracket its last catch or first uncontrolled miss. Record individual source-frame and presentation-time brackets for contacts, including uncertain or off-camera events. Reconcile readers after both have submitted. Export established runs and drops to the existing event label format. Keep unresolved alternatives in the evidence and report them as intervals until adjudicated. [Event label contract](../src/juggletrack/eval/labels.py)
5. **Label where the balls were.** Select frame indices or timed windows before inspecting predictions. Review the entire displayed image and record all visible centers, including held centers and ambiguous contacts. Explicitly mark reviewed empty frames. Separately label short *consecutive* windows with identities through flight, contact and release to test continuity. Record blur, cropping and interventions at the frame or session level. Fit neither model nor matching radius on the evaluation split.

## Ball registration

A recorded-video pilot tested whether an explicit sample of ball color and apparent
size could recover missed flights. Two setup clips supplied one green and one red
sample. The detector used the same profiles on separate recordings from that
capture group. A proposed region needed local color contrast, a compatible size
and coherent motion across three consecutive source frames. Each input stream
went through the same event analyzer. These are development measurements with
model-assisted review and pending human sign-off.

| Recorded check | Saved detector | Registered candidates |
|---|---:|---:|
| Close-up, visible airborne centers matched across six reviewed frames (60 px) | 0/10 | 10/10 |
| Same close-up, timed catches matched in five seconds | 0/14 | 10/14 |
| Additional active window reviewed before scoring, timed catches matched in six seconds | 8/17 | 5/17 |
| Additional dense sequence, visible airborne centers matched across 240 frames (40 px) | 225/363 | 135/363 |

The close-up replay produced one extra catch in its scored window. In a separate
one-second control the juggler walked with the balls in hand. Both inputs yielded
zero catches and zero drops there. That control measures brief exposure to held
props. It gives no estimate of sensitivity to genuine drops.

We also simulated registration from the first two seconds of six Meschke clips.
We scored the next ten seconds, or through the end of shorter clips, using
one-to-one matches within 15 source pixels. Across 5,097 labeled centers the
saved detector matched 5,027 and emitted 4,761 unmatched boxes. The registered
stream matched 2,411 and emitted 791 unmatched boxes. It missed more centers on every
clip, including a low-saturation ball for which enrollment failed. Keep color
proposals available for separate visual review. Combining their detections with
the default counter needs prospective evidence on new performers, camera
distances, clothing motion and genuine drops.

### Synthetic data for detector research

In a paired test on 72 scenes, pasting a real prop texture into the same circular
mask as a rendered sphere increased box matches at intersection-over-union of 0.3
from 10 to 15. At 12 pixels diameter, each arm localized 17 of 18 centers but
matched zero boxes at that threshold. Box extent and center localization answer
different questions for a counter that fits trajectories to centers.

Before investing in synthetic training, collect real center and box labels across
ball sizes and several capture groups. Freeze a test group, then compare real-only
training with real-plus-synthetic training at the same update budget. Score center
localization, false positives and resulting catch times on those real recordings.

### Small-ball localization on real recordings

Six Meschke recordings were replayed with the same event core and source clock.
Changing only the widths and heights of saved detections gave identical session
outputs on all six. On one trusted 21-flight reference, the shipped counter
matched 14 catches. Moving existing matched centers to their annotated positions
raised that to 20. Adding annotated centers with no prediction within 15 source
pixels raised it to 16. These substitutions use reference information to
diagnose the loss. A deployed detector would have to infer the positions from
the video.

Box size can affect which detections survive the detector's overlap filter.
A separate experiment halved the extents *only during suppression* and exported
the original coordinates and sizes. On the 21-flight reference, matches rose
from 14 to 16. On another clip, all eight sampled predictions covered at least
twice the visible ball area. Halving suppression extents raised 5-pixel center
matches from 6,034 to 6,373 there, while reported catches still matched 42
reference flights. This second reference is sensitive to the thresholds used
to derive its flight times.

Two additional natural-speed recordings tested transfer. On 15 gym frames with
43 reviewed centers, lowering the confidence threshold raised 5-pixel matches
from 33 to 42 and unmatched predictions from 50 to 608. The default counter
reported three catches in the four-second window and the lower threshold
reported none. Contacts in these recordings await human adjudication.

A small learned center corrector trained on eleven separate recordings also
lost 26 matched catches in aggregate on nine evaluation recordings with the
shipped event core. The recordings share a dataset and some sources were
previously used to build the detector. This is a development comparison.
The detector settings and checkpoint stay at the existing defaults. Use
[reviewed centers and visible extents](benchmarking.md#reviewed-frames-from-practice-recordings)
to measure the next candidate, then check the resulting timed catches on each
recording. Prioritize the gaps along real flights and the final hand contact.

## Experiments and decisions

| Order | Comparison on development data | Decision it enables |
|---|---|---|
| 1. Locate the lost catches | Replay saved detections and dense human centers on the same continuously labeled windows with identical clock, surrounding context and analysis configuration. Compare visible airborne recall, longest gaps in a flight, recovered arcs and catch timestamps. Evaluate the interior so clipped boundary flights cannot masquerade as misses. | If human centers recover flights, direct effort to detection or continuity. If they also fail, inspect extraction, hand height and run formation before buying more labels. |
| 2. Fix the evidenced stage | For a detector limitation, compare a fixed baseline to one crop or training-data intervention at a time on separate recordings. Include full-image coordinates, held balls, clutter and true negatives. For extraction failures, replay exactly the same detections and compare changes per session against the existing controls. | Keep a candidate only if it improves the intended failure across independent sessions and retains the existing overcount, false-drop and reference-recall gates. Report regressions individually. |
| 3. Test the actual practice workflow | Have a juggler import an ordinary recording, find the longest run, replay a disputed ending and correct it without editing JSON. Record task completion, correction time and whether the corrected summary survives re-opening. | Advance the recorded review when a participant can locate and fix a known error. Use observed correction effort to choose the next interface change. |
| 4. Verify live and broaden scope | Run complete recorded-clock streams, then device-camera sessions with the same event definitions. Evaluate four-ball fountain and a mixed-height three-ball pattern as distinct cohorts before claiming either. Include cross-performer and cross-camera tests within each. | Name supported cases only after that cohort meets the product gates. A simulator run can qualify a regression test. A release claim needs recorded human performance. |

## Reporting and release evidence

Report the number of performers, sessions, labeled runs, true drops and minutes of non-juggling exposure. Use all labeled runs in the catch-within-one and boundary-overlap denominators, including unmatched runs. Report extra runs, drop TP/FP/FN, false catches per non-juggling minute, and catch errors per run. Compute both pooled and session-level results. Show condition-level denominators. For cross-performer uncertainty, resample performers first and sessions within each sampled performer when there are enough independent performers. For pilot data, publish raw fractions and individual failures. For live use include frame throughput, event confirmation delay and duplicate counts on full sessions.

Before a candidate sees the final dataset, freeze its commit, weights, decoder, settings, label version, split and release criteria. The [product roadmap](product-roadmap.md) gives the proposed gates. For every experiment preserve the question, preselected comparison, exact command, input and implementation digests, result, decision and reason to revisit. Archive predictions separately from user corrections. A future reviewer should be able to explain a changed count at its time in the source video.

## Webcam framing pilot (#136)

The optional `live 0 --check-framing` preview looks for a single ball moving
outward and disappearing near an edge on repeated throws. The practice
clock starts after Space. In a scripted camera loop, guidance appeared
in 24 of 24 clipped sequences and zero of 36 controls. Default live mode
showed no framing prompts. These are four exit directions and six controls
at 15, 30 and 60 fps on two canvas sizes with the same normalized paths.
They exercise the UI with simulated detections and cannot establish
detector reliability or time saved on real devices.

Setup instructions used to cover part of the throw. The live warm-up
and replay now put them below the picture. Both use the same uncropped
preview, capped at 640 pixels on the longer side. A distant ball may
look smaller. In [scripted webcam tests](../tests/test_framing.py) at
640×360, 360×640, 1920×1080 and 1080×1920, switching to replay preserved
every preview pixel and kept the window size fixed. The detector received
the original frames. Check the time to first usable take and the number
of camera adjustments on physical devices.

The preview now discards old throws when several background patches
move together on both sides. With scripted detections at 30 fps, a stale
hint previously stayed up for all 30 frames after a shift began. It now
remains for zero frames on four abrupt translations and three frames on
four gradual translations. Each set covers horizontal and vertical moves
in portrait and landscape. A four-degree rotation went undetected. On two
familiar phone recordings, the hint cleared within a second on 5/9 and
6/9 digitally shifted excerpts. It stayed up on all ten unshifted excerpts and six
stationary synthetic controls. These are development checks with repeated
backgrounds. They do not measure setup time or real camera motion. Keep
the manual reset for small moves, large jumps and low-texture scenes.

A proposed automatic top-edge hint also fired in 19 of 32 new negative
controls involving camera motion or shadows. We dropped that change.
Instead, press `p` after catching the ball to review the last toss with
both image edges clear. In a scripted 30 fps webcam loop on one familiar
single-ball drill, the juggler could bring back 8 of 8 marked apex frames
with one keypress, up from 0 of 8. One apex was cut off at the top. Replay
showed the clipping. It could not recover missing pixels. The same check
passed on 11 digital crops of those throws. These are repeated views of
one recording. We have yet to measure whether people need fewer retries.

After a camera adjustment, replay used to start with the older view even
when the setup hint had cleared. It now starts at the detected change
and looks back for earlier pictures from the same view. Pressing `j`
can still bring back frames from before the move.

In 24 simulated warm-ups a juggler adjusted the camera after two high
tosses, made a third throw and pressed `p` after the catch. The third
apex appeared 1.08–1.47 seconds into playback, down from 3.33 seconds.
No picture from before the adjustment played automatically. These were
horizontal and vertical shifts, abrupt and gradual, in both orientations
at 24, 30 and 60 fps. A four-degree rotation and a shift against a faint
background still replayed the earlier view in both orientations.

On the familiar phone excerpts above, replay started in the new view on
the same 5/9 and 6/9 simulated adjustments where the hint cleared.
All ten unshifted excerpts kept their original playback. The camera
moves and detection sequences were scripted. The times measure playback,
not how quickly a person can set up a physical camera.

Next, counterbalance setup with and without hints on portrait and landscape
cameras. Time from preview to the first fully visible run, count retries,
and review missed clipping and unnecessary prompts against original video.
Include a single high save, poor contrast, hand occlusion and camera moves.

## Check training labels at the crop boundary

A square crop used to discard a whole box if part fell outside. On a
rendered example with four visible balls, clipping kept all four boxes,
up from three. A fifth ball entirely outside the crop stayed excluded.

For [#37](https://github.com/follperson/juggling-tracker/issues/37), a
scripted frame with an airborne ball and an unverified held ball used to
enter training with one box. Assembly now stops for review. Correcting
that frame restored all 15 boxes across the sequence. A background
distractor also triggered review and needed no extra box. When the
detector missed the held ball entirely, both builds kept only 14 of 15.

Review whole frames for both missing balls and false labels. Measure recall
and false detections on independent recordings after matched retraining.
These controls exercise data preparation only.

## Keep unreviewed motion labels out of training

For [#36](https://github.com/follperson/juggling-tracker/issues/36), a
rendered rectangular patch followed a parabola for 66 frames. It produced
66 false boxes and no review flags. With a ball alongside the patch, the
export contained 66 correct and 66 false boxes. Both sources previously
entered a default dataset build, including after cropping.

Motion exports now require review of every proposed image. Assembly
stopped before writing in both cases. Removing the patch boxes and
clearing the reviewed frames in the mixed example kept all 66 balls.
A clean flight also needed 66 frames reviewed. The detector still makes
the same proposals.

Before reusing motion labels, check center precision and missed balls
across independent cameras. Compare matched training runs with and
without the historical motion sources before drawing conclusions about
detection or catch counts.

## When the tracker counts hand lifts

In [#52](https://github.com/follperson/juggling-tracker/issues/52), a ball
lifted in the hand traces a short curve. Enough of these curves can shift
the estimated gravity so far that the tracker discards every throw across
the body.

The experimental `analyze --recover-noisy-flights` option checks the fits
just before the first gravity check. It can use the gravity of throws that
cross a common midline in both directions and account for most of the
observed flight time. The replacement must give a single stable run with
more catches. The check follows each credited ball from its incoming path
into a lift at the hand. A gap before another ball arrives can otherwise
turn a miss into a catch.

We used the clamped cubic spline in
[`_raised_carries`](../tests/test_crossing_recovery.py) with seeds 0 through
5. These are six simulations of 30 throws at 30 fps played five times
slower. The reconstruction and scoring differ from the original issue.
We replayed the same detections with the option on in both versions.
Each match needed a unique landing within 100 ms of the original catch
and a matching incoming path. We sampled the fit at 20%, 40%, 60% and
80% of the true flight. The root mean square distance had to be below
0.04 in normalized coordinates. A lift can end on the beat of another
catch.

| Seed | Matched before | Matched after | Extra reports before | Extra reports after |
|---|---:|---:|---:|---:|
| 0 | 0 | 0 | 2 | 2 |
| 1 | 0 | 21 | 4 | 0 |
| 2 | 20 | 20 | 0 | 0 |
| 3 | 0 | 20 | 16 | 0 |
| 4 | 25 | 25 | 0 | 0 |
| 5 | 22 | 22 | 0 | 0 |

The 41 new matches were a median 31 ms late in original time. All 67
previously matched throws kept their paths and times. Seed 0 still had
two false catches and a false drop. In 24 additional simulated cascades,
two improved and 22 were unchanged. Matches rose from 346 to 386 out of
720. Extra reports fell from 19 to 12. The same 24 setups with visible or
hidden losses kept their previous results, including missed drops.

A duration vote alone added false catches during simulated shaking.
Trusting a later visit to the hand also gave credit for a missed ball.
Even consecutive observations can hide a switch at contact. Live mode is
unchanged.

The table was measured while the default rule still trusted the median
gravity. Offline counting now replaces a median that lacks a majority if
more fits agree on another value
([details](parameter-tuning.md#gravity-when-false-fits-outnumber-the-throws)).
In 40 of these simulations it matches 839 of 1,200 throws without the option
instead of 550, with one extra report instead of 105. No simulation matches
fewer, and the option changes none of them. Independent practice recordings
with raised carries, short vertical throws, slips and other props near the
hands are still untested.

## Count a fall once when practice resumes

A drop used to reappear in the live total when the next run moved the
estimated hand height. In a simulated restart at 30 fps, one descending
ball produced three alerts on frames 143, 215 and 239. The fitted
crossing moved from 2.217 to 2.398 to 2.556 seconds. Each shift exceeded
the 150 ms matching window, even though all three fits used the same
44 observations.

Live mode now keeps the first confirmation. It remembers the time span,
coefficients, sample count and fit error while the fit can recur. A
different path can reuse the same window ID. Provisional observations
remain available for review. The change does not decide whether the
first report was a real loss, and a changed fit can still be reported
twice.

With saved simulated detections, the live command reported 148 drops
for 80 scripted losses before the change and 80 afterward. It retained
the first confirmation time for every loss and all 560 catch reports.
The 80 replays varied frame rate, restart time, hand height and which
runs contained a miss. They come from one generator. These checks cover
repeat reports, not accuracy across jugglers.

## When another ball lands after a drop (#21)

After a miss, a juggler may lower the other hand while holding a ball.
The rolling estimate of hand height can make that catch look like a
second drop. In a simulated 30 fps cascade, live analysis reported two
drops when one ball fell and the other moved sideways in the hand.

The experimental `live --catch-matching paired` mode now checks for a
continuous turn at nearly constant height after the ball slows. An earlier
loss must have happened while the second ball was in flight,
with detections descending farther on the same side. A gap through the
turn, a competing path or renewed descent leaves the report in place.
The check applies only to a miss inferred from depth and a pause in
throwing. It leaves bounce and free fall evidence alone.

On the simulation and its mirror, paired mode reports one drop and keeps
all six earlier catch reports. A second miss and a slip after a brief hold
still give two drops. The check can miss a save when the hand disappears.
It gives no extra catch credit and does not change the default matcher.

If the juggler stops recording before either decision is final, the
tracker can still see both balls in the same frames. It checks that one
falls deeper while the other turns and stays level through the last
frame. It keeps both reports if it sees the second ball start falling
again. A slip that starts after recording stops is unknowable.

At 25 fps the ball traveled far enough between frames that the tracker
lost the descent into the hand. Paired mode now checks each long step
against the speed and direction seen on an adjacent step of the same
flight. This check needs one visible ball from the final approach
through the decision. Once the hand turns back, the ball must hold
its height within the variation measured on its earlier free flight.
The check keeps the original report if the ball starts falling again.

The simulated save, its mirror and a shorter start each went from two
drops to one when stopped during the hold at 25 fps. If the detections
go blank and recording continues, paired mode still reports two.
Keeping the ball in sight gives one. The same short saves at 30 and
60 fps still gave one. All 384 catch confirmations in 66 paired
replays kept their fits, times and issue frames. Sampling
the same motion at four offsets each at 24, 25, 26, 30 and 60 fps
reduced false second drops from 12 to four in 20 holds. All 20 slips
still counted as two losses. With small random shifts in the detected
positions, only eight of 48 holds improved. All 48 slips retained
both losses. A single low landing needs separate evidence. These
simulations give no estimate of the effect on new performers.

When both reports are pending at shutdown, one high estimate of the
ball's center can make a steady grip look like another fall. After a
fast descent, paired mode now checks that the ball has already
reached that height during the hold. It must return to or above both
its usual height and its height two frames earlier. The last downward
step plus the scatter measured in flight must be smaller than a fall
from rest over the shortest frame interval since contact. That keeps
a camera slowdown from relaxing the check.

On the same 48 simulated holds at 25 fps, false second reports fell
from 40 to 37. All 48 slips kept both reports. All 576 catch
confirmations kept their fits and times. A release too brief to
distinguish from detector noise can still look like a hold. This
result applies only to the simulation. Default matching is unchanged.

If the juggler saves the second ball and lifts it to reset, the
height change can also look like a second loss. When recording stops
with both decisions pending, paired mode follows the ball from the
descent through a short pause. It looks for a lift that is still
speeding up in the last frame. A rebound normally slows as it rises.
A gap, another visible ball on the approach or a new downward step
keeps this check from removing the report.

In 24 simulated lifts at six frame rates, false second drops fell
from 24 to four. All four remaining cases were at 25 fps, where the
lift slowed in the last interval. All 24 matched releases retained
both drops. The 288 catch reports kept their original times. These
are variations of one exercise with supplied detections. The change
affects the final score in paired mode only. It does not advance a
live warning or change the default counter.

## A short fall after contact (#133)

At a low frame rate, the ball can touch the hand and fall out of view
in five sightings. A path starting at the first sighting can miss the
last one. In a simulated 25 fps cascade with detections on alternate
frames, the experimental persistent and paired matchers each credited
11 catches and missed the drop. There were ten secure catches.

When no single path has five sightings, both matchers now check
for two four-frame paths that start near contact. They must agree on
the same three intervening detections. The combined path still has to
pass the speed, gravity and hand checks. The tracker looks for a ball
stopping at either of the last two positions in case another ball
supplied the fifth sighting.

The simulation now gives ten catches and one drop. In a second version
the juggler holds the ball at the fourth position while another ball
passes below it. Skipping the extra stop check lost that catch. With
the check, all 11 catches remain and there is no drop.

Use `live --catch-matching paired` to combine this check with the
[color check for a missed final catch](practice-results.md#when-two-different-colors-land-close-together).
Starting the simulated video two seconds later changed the slip result
from nine catches and no drop to eight catches and one drop. When the
juggler resumed after the loss, all 16 catches in the next streak kept
their estimates and confirmation times. These are variants of one
simulation. A ball hidden in the hand can still make the association
ambiguous. The default matcher is unchanged.

## Correcting a score after the last frame

Some drops become final only when the camera stops. During the last run,
`d` has no effect and no further break follows. With `live --review-score`,
the camera releases before the juggler adjusts the final practice score.

In 40 simulated endings at five frame rates, the tracker reported one
drop at shutdown in every case. Half were low saves and half were losses.
Using the existing break controls gave 20 correct practice totals.
A scripted `d` on each known save brought that to 40. The 200 automatic
catch reports, their issue times and the automatic drop timelines stayed
identical. The script knew which balls were saved. This measures whether
a juggler can correct the score, and leaves automatic recognition untested
beyond these cases.

### Adding a drop the tracker missed (#133, #21)

A loss can disappear from the saved score if the juggler stops before
the next run. On one reviewed phone recording, three early stops all
showed zero drops. The second gravity check discarded the falling
ball's path. Later throws changed the estimated gravity enough for the
same path to survive.

A trial that looked for the ball bouncing at the bottom edge found the
loss at two of the three stops. It also called a deliberate low throw a
drop in a cropped view. Another ball could take over the path while the
first was hidden in the hand. The automatic decision stays unchanged.

With `live --review-score`, press `a` once on the final screen to add
a missed drop. This edits the practice total after all pending decisions
have settled. If a slip also earned a catch, correct that separately
with `s` for the last run or `-` for the session total alone.

### Passing an object of the same color (#135, #51)

The registered-color detector fills small gaps in each color mask to keep
a highlight from splitting one ball. That step can also join a ball to a
strip on the wall or a passing sleeve. The result is too large to be a ball,
even when the original image shows open space between the two.

The experimental `balls propose --separate-neighbors` checks the original
mask for a round component in that oversized region. It adds an observed
position only between two confirmed positions with an unambiguous motion
match. One added point cannot support another. The detector waits one
extra frame when exporting these proposals.

In simulated portrait and landscape passes with a one-pixel gap at the
working resolution, this restored the missing apex position. A square
patch at the same location failed the shape check. A moving round mark
can still impersonate the ball. Two frames of missing evidence or actual
contact can leave the gap open. Review the export before relying on
a refitted path. Automatic counts and live color recovery use the original
detector.
