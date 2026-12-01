# Within-flight detection continuity

`scripts/flight_continuity.py` measures detection gaps along complete, caught
flights from the existing independent per-ball reference. It does not fit arcs,
link predicted identities or count events. Use it to distinguish missing centers
from downstream extraction failures before changing tracking thresholds.

```bash
uv run python scripts/flight_continuity.py /tmp/continuity.json \
  --tolerance-px 10 --controls \
  --only ss3_id_016 --only ss3_id_086 --only ss3_id_110 \
  --only ss3_id_987 --only ss42_id_011 --only ss50505_id_012
uv run pytest -q tests/test_flight_continuity.py tests/test_flight_continuity_script.py
```

The root, CSV and video directories default to those of `flight_score.py` and
can be set with `--root`, `--csv-dir` and `--video-dir`. `--only` is repeatable.
Use a report path outside the shared input directories. Reports record input,
implementation and script hashes. Repeated runs are byte identical. Existing
input files, including hardlink and symlink aliases, are protected from writes.

For each frame, maximum-cardinality, minimum-distance one-to-one matching runs
against **all** visible ball labels, including held balls. Each reference flight
then selects its own labelled samples between launch and landing, inclusively.
Coordinates are converted to source pixels separately on each axis. A single
nearby prediction cannot cover two balls. Output includes:

- Visible and matched frame counts, recall and separate rise/fall counts.
- Longest consecutive labelled-but-unmatched streak, its start frame and duration
  in source-frame periods (`frames / fps`). Leading and trailing misses count.
- Unlabelled source frames, which are unjudged and break miss streaks. A flight
  with any unlabelled frame cannot be reported as fully matched.
- Stable `flight_idx`, ball ID, apex, launch and landing times for joining an
  individual diagnostic back to the reference and recording.

The scorer expects timestamps within 1 ms of `frame_idx / fps`. It rejects
out-of-video predictions and CSV/video length differences exceeding two frames.
Smaller differences trim both inputs to the common span **before** deriving
reference flights; a boundary flight can therefore differ from `flight_score.py`,
which does not trim labels. Both original lengths are recorded. The default
22-clip corpus currently contains a larger mismatch on `ss90501_id_145`; the
six-clip command above selects the trusted cohort explicitly.

A stride above one naturally creates source-frame gaps. Compare identical
sampling schedules or interpret those gaps as sampling losses. This score does
not measure false positives, persistent predicted identities, hand contact below
the reference landing line, or live event confirmation. Keep center precision,
independent catch scoring and held-ball/drop controls alongside it. Reference
flights are algorithm-derived and threshold-sensitive; flagged clips remain
flagged, and these tuned recordings are development diagnostics.

## Recorded diagnostic, 2026-11-26

On saved `post-hardening-2b` detections, six trusted clips supply 501 flights.
Two declared pixel radii give a localization sensitivity comparison, not a
threshold selection or new default. No event-core settings changed.

| Clip | Flights | Matched / visible, 10 px | Longest miss, 10 px | Matched / visible, 5 px | Longest miss, 5 px | Main matched catches |
|---|---:|---:|---:|---:|---:|---:|
| ss3_id_016 | 177 | 12,088 / 12,088 | 0 s | 12,076 / 12,088 | 0.067 s | 40 |
| ss3_id_086 | 27 | 746 / 770 | 0.133 s | 632 / 770 | 0.233 s | 24 |
| ss3_id_110 | 21 | 401 / 447 | 0.167 s | 283 / 447 | 0.333 s | 14 |
| ss3_id_987 | 20 | 687 / 760 | 0.168 s | 432 / 760 | 0.471 s | 19 |
| ss42_id_011 | 93 | 8,425 / 8,425 | 0 s | 8,425 / 8,425 | 0 s | 92 |
| ss50505_id_012 | 163 | 15,352 / 15,352 | 0 s | 15,351 / 15,352 | 0.033 s | 155 |

Across these clips, 37,699 / 37,842 flight centers match at 10 px and
37,199 / 37,842 at 5 px. There are no unlabelled within-flight frames. Main's
independent catch scorer matches 344 / 501. In particular, the long `ss3_id_016`
clip has almost complete detection continuity but only 40 / 177 matched catches.
Its failure is downstream of missing visible centers at these radii. The open
extraction work in PR #47 already targets that case; this diagnostic does not
duplicate its changes. On `ss3_id_110` and `ss3_id_987`, the narrower radius
exposes appreciable localization gaps that a pooled detection recall hides.

For all six clips at both radii, label-center predictions match every scored
frame; duplicating those predictions leaves every continuity field unchanged;
empty predictions match none. Removing a contiguous interval within 10% of each
flight's duration on either side of its labelled apex reduces per-clip recall
to 0.774–0.822 and creates longest gaps of 0.167–0.700 s. Synthetic tests also
exercise a missing-label hole, held-ball competition for a prediction, separate
pixel scales, source-clock errors and incomplete/dropped reference flights.

Decision: retain runtime defaults. Use per-flight gaps to select independent
review windows and distinguish a detector intervention from an extraction one.
The measurements support prioritization on this development corpus; they do not
establish transfer to new sessions or performers.
