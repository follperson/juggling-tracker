# Practice counter results through December 1, 2026

The counter improved from **40/177 to 177/177 complete flights** on the long
three-ball cascade at 640 pixels. It also recovered **5/5 reviewed catches**
in the normal-speed indoor phone window at both 640 and 1,280 pixels. The
December 1 regression replay found zero duplicate or unmatched reports on the
complete cascade and zero extras in the indoor window. The cascade ledger
also contains one opening partial flight, which the scorer excludes.
[Cascade recovery and timing](cascade-apex-recovery.md)

The half-rate test replayed the even and odd frames separately at their
original timestamps. The previous approach displaced one genuine catch on
each replay. The new offline review command kept every primary catch.
After source review, the totals rose from 18 to 19 on even frames and from
19 to 20 on odd frames. Without those reviews the automatic totals were 8
and 9. The other tested phones gained zero catches from this change.
[Low-frame-rate evaluation](#low-frame-rate-catch-displacement)

The catch-review gallery lets a reviewer follow a proposed catch on the original
phone video, including the frames omitted in a half-rate replay. Restoring
the saved reviews in the gallery reproduced the same catch decisions. A
separate test found that pixels next to an airborne ball often looked like
a grip, so the counter still requires review before adding these catches.
[Original-frame review and grip test](#reviewing-the-frames-that-sampling-omitted)

These results use the v3 detector and development recordings. Private phone
reviews were model-assisted and await independent human adjudication.
[Integrated counter update](https://github.com/follperson/juggling-tracker/pull/58),
[Source-reviewed recovery](https://github.com/follperson/juggling-tracker/pull/59)

## Offline defaults and opting out

`analyze` now enables regular-cascade reconstruction, stable-apex recovery and
motion-based contact-time estimation. Disable them independently with
`--no-recover-regular-cascades`, `--no-recover-stable-apexes` and
`--no-estimate-contact-times`. Contact timing changes the replay clock while
retaining the counted arc and its original crossing time.

Full-frame, stride-one fresh detector analysis also learns prop appearances
from counted flights and examines source pixels for additional color-supported
runs. This adds video passes and can change counts. Use
`--no-recover-color-runs` to skip it. Saved-detection and strided runs require
explicit `--recover-color-runs` to request that source-pixel work. Replaying
saved detections alone therefore does not reproduce an analysis that used it.

Across 22 Meschke development recordings, geometric complete-flight matches
rose from 1,016/1,485 to 1,160/1,485. Both versions produced ten duplicate
or unmatched reports. An independent comparison over the shared recording span
found the same 144 recoveries with one fewer reference flight. Detector choice
mattered on the long cascade. The 1,280-pixel variant matched 109/177, and
a different checkpoint matched 176/177. [Detector comparison](cascade-apex-recovery.md)

Motion-based timing brought three reviewed cascade events closer to first
contact. Their distances from the contact intervals fell from 249, 315 and
260 ms to 44, 177 and 0 ms, respectively, while the count stayed at 177/177.
On the ordinary-speed development panel the timing gain was smaller than one
video frame. These measurements concern the timestamp assigned to a catch.
The counter can issue the confirmation later. [First-contact timing](cascade-apex-recovery.md#first-contact-timing)

Recovery has a compute cost: three interleaved saved-detection runs of the
205-second long cascade had median counting times of .21 seconds before and
.84 seconds after reconstruction. Adding motion timing raised the later pass
from .83 to 1.71 seconds. These timings exclude decode and inference. Automatic
color recovery reads source pixels and incurs additional unmeasured work here.

## Practice-video tradeoffs

Automatic offline color recovery restored a five-contact indoor diagnostic
window and added further visually confirmed receptions across the recording.
Explicit profiles and source-motion support also recovered catches from an
otherwise empty phone analysis. Gains transferred unevenly: nearby recordings,
dimmer props, lower frame rates and moving hands still produced misses, early
timestamps and ambiguous ball identities. The receipt and review commands
make those failures inspectable; color alone cannot establish a retained catch.

Live color enrollment remains opt-in with `--learn-colors-for`. A separate
`--color-calibration-imgsz 640` can support a primary 1,280-pixel detector that
otherwise abstains during calibration. On an indoor development replay this
recovered eighteen source-reviewed receptions, including all five in the marked window.
The long cascade retained 177 complete flights. Other phone replays gained no
confirmed catches, so this does not establish cross-session transfer.
`--preview-color-catches` shows tentative cues that may later be withdrawn.
See [enrollment and source-binding requirements](flight-color-enrollment.md).

Persistent live catch matching remains experimental with
`--catch-matching persistent`; time-based matching remains the default. A
22-recording diagnostic reduced duplicate confirmations from 76 to two while
net matched references fell from 1,223 to 1,222. It also retained false catches on occluded
losses. Provisional drop traces can describe successful catches, and a fitted
crossing may precede physical loss and actual confirmation by seconds.
Use [source review](center-review.md) and the live confirmation ledger to
separate estimated event time from when the counter issued it.

The opt-in `balls propose --ballistic-apex` command exports candidate ball
positions around the top of a throw. Both camera motion and a carried prop can
produce a plausible trajectory. The offline review command can use these
positions to propose an earlier catch. [Review workflow](../README.md#review-a-missed-brightly-colored-ball)

## Reproducible public controls

Tracking tools measure how long the detector follows a ball through one
flight and where its assigned identity changes. A fitted path can still
switch to a different prop near a hand. That matters for both the catch count
and any warning that the ball is about to drop. [Within-flight continuity](tracking-continuity.md),
[track identities](offline-track-ids.md), [merging color profiles](registered-profile-merge-study.md)

On the original 25-recording panel, six whole runs were cascade-like, two
showed alternating landings and 17 were undetermined. All five labeled
three-ball cascades were in the cascade-like group.

Pattern review can now locate regular throws inside a run whose overall
pattern is undetermined. On 35 recordings, four-second windows yielded four
cascade-like verdicts among 722 occupied windows. A follow-up using twelve
seconds yielded 45 cascade-like and three alternating-landings verdicts among
252 windows. Two recordings gained a local cascade-like verdict despite
an undetermined whole-run result. In one, the original ball tracks showed a
steady warm-up followed by high and low throws. The real six-ball fountain
still lacked enough release evidence for a fountain label. Recognition on
new performers and advance drop-warning accuracy remain unmeasured.
[Window coverage and source checks](pattern-recognition.md#measured-window-coverage)

[Seeded synthetic controls](synthetic-data.md) expose physical IDs, masks,
occlusion, carried props, drops and continued juggling. Their truth supports
reproducible failure probes from this snapshot. They do not establish realistic
hand-contact accuracy. A [small fine-tuning pilot](synthetic-finetune-pilot-2026-11-26.md)
lost real center recall in both real-only and mixed arms, so neither fine-tuned
checkpoint replaced v3. Private recording registers, source hashes, per-frame
annotations and experiment receipts are outside the public release.

## Low-frame-rate catch displacement

Merging color positions into the primary detector changed the fit of an
existing catch on the even-frame indoor replay. A single added position was
sufficient to remove it. On the odd-frame replay the flight still fit, but
observations earlier in the run shifted the estimated receiving height. Its
projected contact moved from 137 to 163 ms beyond the last observed point,
crossing the counter's 150 ms limit.

The experimental offline `reconcile-prefix` command preserves the primary
replay and looks for earlier flights in a separate replay with color positions.
The two replays must agree on two consecutive primary flights. A proposed
earlier flight needs supplemental positions on both sides of its apex. The
report records the estimate, the later frame when the two replays agreed, and
the supporting frames. The detector uses future frames. These times measure
recorded-video reconstruction.

The two rows below sample the same indoor performance. “Whole replay” counts
every report. The five-catch window has source labels for individual receptions.

| Half-rate replay | Previous mixed detector, whole replay | Current automatic, whole replay | Current after source review, whole replay | Five-catch window, automatic → reviewed | Extras in reviewed window |
| --- | ---: | ---: | ---: | ---: | ---: |
| Even frames | 18 | 8 | 19 | 0/5 → 1/5 | 0 |
| Odd frames | 19 | 9 | 20 | 0/5 → 3/5 | 0 |

All eight even-frame and all nine odd-frame primary confirmations kept their
fitted flights, estimated times and issue frames. On each replay, eleven
additional flights matched eleven previously reviewed retained receptions.
The one-catch gain over the previous mixed detector came from keeping the
genuine later catch it had displaced. The eleven additions in each row can
overlap across rows because both sample the same recording.

### Original-speed checks and transfer

With the saved calibrated live session supplied via `--baseline-session`,
the command preserved all 30 indoor confirmations at 640 pixels and all 23
at 1,280. At each size, five landed in the marked window and all five matched
distinct reviewed receptions. Supplying 194 additional color positions mapped
back to the original frames added zero confirmations. Replaying the primary
detector alone missed all five at both sizes.

| Other phone replay | Primary reports before and after | Matched retained receptions | Newly confirmed |
| --- | ---: | ---: | ---: |
| December, original rate, 640 pixels | 13 | 3/6 | 0 |
| December, original rate, 1,280 pixels | 14 | 5/6 | 0 |
| December, half rate, 640 pixels, even frames | 12 | 4/6 | 0 |
| December, half rate, 640 pixels, odd frames | 11 | 3/6 | 0 |
| July, original rate, 1,280 pixels | 23 | Whole recording partially labeled | 0 |

The December 1,280-pixel and both half-rate replays still counted a known
slip. The July replay also kept a known false catch. Two source-reviewed
setup and held-prop windows yielded zero reports. Neither generated
supplemental color positions. On a separate native 15 fps archive recording,
the earlier mixed replay emitted three ambiguous reports. The new command
added zero and still missed the marked green reception.

### Why source review is required

In a synthetic pair, the released props and the continuously held props
followed nearly identical paths. Each sequence produced twelve candidates.
A slipped prop also produced a candidate at 15 fps, and both the slip and
the floor bounce produced candidates at 24 fps. Without source review, these
controls contributed zero additional confirmed catches.

A reviewer can mark a candidate retained after following the released prop
into the receiving hand on the original frames. The decision is tied to the
video, detector inputs and fitted trajectory. The command preserves a saved
calibrated baseline when supplied and withholds candidates if raw replay
produces a different primary sequence. [Implementation and regression tests](https://github.com/follperson/juggling-tracker/pull/59/files)

### Reviewing the frames that sampling omitted

The new offline `prefix-review` gallery shows consecutive original frames
around estimated contact and identifies the later frame when the counter
issued the proposal. On the indoor recording, each half-rate sample kept
453 of 906 frames. The odd sample started 33.28 ms after the original.
The exporter verified every sampled frame against the original pixels and
timestamps before displaying the missing context. A reviewer can toggle a
fitted-position overlay. On an omitted frame that position is interpolation.
[Gallery command and review workflow](../README.md#review-a-missed-brightly-colored-ball)

| Indoor replay | Candidates | Distinct original frames shown | Of these, omitted from the detector input | Automatic catches | Catches with prior reviews restored |
| --- | ---: | ---: | ---: | ---: | ---: |
| Even frames | 11 | 275 | 137 | 8 | 19 |
| Odd frames | 11 | 247 | 123 | 9 | 20 |

Each gallery shares frames across overlapping candidate windows. Every exported
image matched the corresponding original frame pixel for pixel. In a browser
round trip, changing one retained decision to uncertain reduced the reviewed
totals to 18 and 19. Loading a decision file from the other sampling phase
was rejected. These checks reused the existing model-assisted decisions.
Independent adjudication and whole-video precision remain open.

### Can nearby pixels tell whether a ball is held?

A three-frame rule looked for foreground touching the edge of a ball. In two
synthetic sequences with identical ball paths, the rule called 18 of 156 held
windows free and 69 of 156 airborne windows attached. On ten previously marked
airborne paths in the indoor phone video, it called 67 of 107 windows free,
16 attached and 24 uncertain. At least one false attachment occurred on five
of the ten flights. Moving the marked center by 12 native pixels in each of
four directions changed the outcome for 65 of 107 windows in at least one
direction. These overlapping windows came from one recording and used
model-assisted center marks. The cue remains experimental.


### A dark prop on another phone recording

A reviewer marked one retained reception and a separate carried interval on
the original frames before inspecting predictions. Both v3 resolutions missed
the reception and localized the incoming prop on **0 of 8 marked frames**.
Neither counted a catch during the eleven-frame carry. The marks come from
an earlier development recording and await independent human review.

Supplying only those eight marked centers let the 640-pixel replay fit the
flight within a median 3.31 native pixels. Its estimated hand height still
prevented a catch. At 1,280 pixels the fitter linked all eight centers and
then rejected the arc because its acceleration differed from the other fitted
flights. These interventions locate failures after detection. They use
reviewer-supplied information and contribute zero automatic recoveries.

The existing motion detector also returned zero proposals on the eight marked
frames. An experimental filter for small dark regions produced 227 proposals
across those frames. Its two candidates near the marked ball both merged the
ball with the juggler’s hair. The experiment produced no isolated track of
the ball.
