# Practice counter results through December 1, 2026

This release improves offline flight recovery, adds source-frame review tools
and exposes experimental live color and confirmation diagnostics. The current
v3 detector weights remain unchanged. Results below are development diagnostics;
private practice annotations were model-assisted and await human adjudication.
They do not establish accuracy on new performers or independent sessions.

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

On the 22-recording Meschke development comparison, geometric complete-flight
matches rose from 1,016/1,485 to 1,160/1,485 with ten existing duplicate or
unmatched reports in both versions. An independent common-span calculation
found the same 144 recoveries with a one-flight-smaller denominator. The long
three-ball cascade improved from 40/177 to 177/177; its reported total includes
one additional opening partial flight. Motion timing retained all 177 matches.
These references come from labeled trajectories and are threshold-sensitive.
See [counter recovery and timing](cascade-apex-recovery.md).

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

A low-rate, opt-in `balls propose --ballistic-apex` probe can recover dim
positions missed by the ordinary color witness. Carried props and camera
motion can also pass it. It exports candidates for review and does not
classify catches. Lower-rate samples recovered some additional receptions but
also displaced genuine later catches; no low-rate live default was promoted.

## Reproducible public controls

[Track identities](offline-track-ids.md), [within-flight continuity](tracking-continuity.md),
[pattern review](pattern-recognition.md) and [profile merging](registered-profile-merge-study.md)
report distinct quantities. Better center recall or fewer duplicate proposals
does not imply better catch counts or correct identity through the hand.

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

| Indoor replay | Primary catches | Earlier mixed replay | After source review | Matches in five-catch window | Extra reports in window |
| --- | ---: | ---: | ---: | ---: | ---: |
| Even frames | 8 | 18 | 19 | 1/5 | 0 |
| Odd frames | 9 | 19 | 20 | 3/5 | 0 |

On each phase, the eleven added fits match eleven receptions previously
reviewed on the original source. The phases sample the same performance.
On a different phone, the correction retained 13 and 14 primary catches at
the two native detector sizes, and 12 and 11 on its two half-rate phases. A
separate July recording retained all 23. The correction added zero on these
transfer runs. Existing errors include slips credited on both phones.
On the dim native 15 fps archive recording, the mixed replay emitted three
ambiguous reports. The revised method added zero and still missed the marked
green reception.

Two synthetic performances followed almost identical paths. In one the props
were released and caught. In the other the props stayed in the hands. Both
produced twelve candidates. A further control also proposed a slipped prop
and its floor bounce. For this reason the automatic total uses the primary
confirmations. A candidate enters the count only when its source review marks
a retained reception. On films with a saved calibrated live baseline, the
command checks the video, detector stream and native issue frames before
adopting that ledger. If raw replay gives a different primary sequence, the
saved baseline takes precedence and the command withholds the proposed prefix.
