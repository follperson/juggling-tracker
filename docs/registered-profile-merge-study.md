# Experimental merging of overlapping color profiles

Two registrations can cover the same ball color. Their independently confirmed
components can have different extents and fail the existing box-overlap duplicate
test. An optional proposal export merges nearby confirmed components **only when
the enrollment hue bands intersect**. It first completes the original box-duplicate pass in coordinate order, preserving
its representatives. It then prefers the larger remaining component and uses a
center distance of 0.75 times the smaller enrolled radius in source pixels.
Same-profile components retain the existing duplicate rule. Motion confirmation,
profiles, weights, and the default detector remain unchanged.

```sh
juggletrack balls propose recording.mp4 --profile orange.json --profile red-orange.json \
  --merge-overlapping-profiles --out /tmp/proposals-experimental.jsonl
juggletrack analyze recording.mp4 --detections /tmp/proposals-experimental.jsonl \
  --out /tmp/proposals-review
```

The flag is diagnostic and off by default. In Python the corresponding keyword
is `registered_proposals(frames, profiles, profile_merge_fraction=0.75)`; zero
uses the original output path. Compare the overlay with a separate default
export. Nearby distinct balls with overlapping colors can be suppressed.

## Development measurement

The experiment reused six previously exposed Meschke recordings, unchanged frozen
enrollment taps from their first two seconds, and scoring from 2–12 seconds
(or the recording end). Both arms received identical decoded arrays and actual
ffprobe PTS, with one preceding and two following frames for confirmation. The
matching rule was one-to-one center distance within 15 source pixels. No model
training, confidence changes, new taps, label edits, or matching-radius tuning
occurred. These are repeated frame observations and incomplete dataset labels,
not independent throws or a new evaluation cohort.

| Recording | Default matched / unmatched / missed | Experimental matched / unmatched / missed |
|---|---:|---:|
| ss3_id_016 | 592 / 82 / 308 | 592 / 82 / 308 |
| ss3_id_086 | 395 / 481 / 505 | 390 / 460 / 510 |
| ss3_id_110 | 201 / 132 / 405 | 201 / 51 / 405 |
| ss3_id_987 | 0 / 0 / 891 | 0 / 0 / 891 |
| ss42_id_011 | 532 / 45 / 368 | 532 / 45 / 368 |
| ss50505_id_012 | 691 / 51 / 209 | 691 / 51 / 209 |
| Total | 2411 / 791 / 2686 | 2406 / 689 / 2691 |

A three-profile control caught an earlier implementation changing an unrelated
same-profile duplicate's representative when any overlapping pair was configured.
The retained version performs the legacy duplicate pass first; that control now
matches default output. The table above is a fresh complete rerun of this version.

The useful result is 81 fewer unmatched boxes in ss3_id_110 with all 201 center
matches retained. Across the whole set, 102 fewer unmatched boxes cost five
matches in ss3_id_086. Enrollment remained unsupported for ss3_id_987; retaining
it in the denominator prevents hiding that failure. All fourteen repeated-frame
controls and five mismatched-cyan recorded windows emitted zero proposals in
both arms. Cyan controls do not establish that arbitrary backgrounds are safe.

A separate phone-video check with disjoint enrollment hue bands preserved
proposal streams and event results. An earlier unrestricted cross-profile merge
changed catch counts despite unchanged reviewed center recall and was rejected.
The retained hue-overlap restriction does not establish genuine-drop sensitivity.

Earlier exploratory checks rejected removing the fixed morphology opening
(center recall fell on every supported clip), and relaxing spatial association
with unique motion triples (additional matches came with many unmatched boxes).
The retained merge option was chosen after seeing these diagnostics. It is not
a preregistered generalization result, and its residual center-match regression
prevents promotion to the default. Test new sessions and crossings before using
it for event counting.

## Reproduce privately

The enrollment JSON maps each clip ID to `[frame, x, y, full_radius]` taps. The
input root contains `data/raw/meschke/videos/<clip>.MP4` and matching
`data/raw/meschke/csv/<clip>.csv`. Supply an existing frozen enrollment file;
do not select taps after inspecting the comparison. Output must be a new private
directory. No footage, labels, profiles, or prediction files are checked in.

```sh
uv run python scripts/registered_profile_merge_study.py \
  --root /path/to/input-checkout --enrollments /private/frozen-enrollment.json \
  --out /tmp/registered-profile-merge-study
```

The report records source, label, enrollment, implementation and prediction
SHA256 digests, dimensions, PTS endpoints, enrollment rejections, per-recording
fractions and controls. It exports both proposal streams for independent replay.
It scores centers only; evaluate contacts using full-recording context separately.
