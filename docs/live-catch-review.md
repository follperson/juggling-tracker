# Inspect a live catch on its source recording

Save a file replay's confirmation ledger with `juggletrack live VIDEO --catch-events --out DIR`.
Then select the catch by its **one-based confirmation order** in `live_session.json`:

```sh
juggletrack live-catch-review VIDEO DIR/live_session.json \
  --catch-index 1 --around contact --before .3 --after .5 \
  --out /path/to/new-private-review
```

Open `index.html`. It shows consecutive original native frames around the estimated
contact, plus the actual source frame at which the engine issued the confirmation.
The switch hides the fitted center and issue hand line. The center is shown only
within the fitted observations' span; the fit is never extrapolated. Original PNGs
remain unmodified. `source-review.html` opens the existing source-only labeling
viewer. `manifest.json` records the selected confirmation, fit, configuration,
source/ledger/image hashes, exact native PTS, session times and confirmation delay.
Native PTS come from ffprobe by decoded frame index; the backend's potentially
rebased clock is retained separately as `backend_pts_s`. If native timestamps
cannot be verified, the live loop still runs and records `source_pts_s: null`
with `source_pts_mode: unavailable_unverified`; source review rejects that entry.

Use `--around issue` to center the window on the actual issue source frame. This
uses its native presentation time, including for `finalize` confirmations after
EOF or an early stop. A finalize confirmation was never issued in the live HUD.
The index counts confirmations as recorded; delayed events may be out of contact
time order. Neither the ledger nor its fit establishes actual contact or retention.

The command verifies the source SHA256 against the ledger and checks the selected
frame index and clocks against original ffprobe presentation timestamps. File
sources and schema1 `catch_events` ledgers are required; webcam monotonic clocks
cannot be bound to a recording this way. The video may be relocated if its bytes
are unchanged. Invalid clocks or bindings fail before export. Output must be a
new directory. `--max-frames` defaults to 120, includes the issue frame, and rejects
larger windows without subsampling. Export failures clean only the newly created
review directory.

## Find the first reported catch after a pickup

Review the original video and note the last frame where the balls are still
held. Use that zero-based source frame to look up the next recorded catch.
For example, if the reviewed frame is 198, run

```sh
juggletrack live-catch-review VIDEO DIR/live_session.json \
  --after-frame 198 --out /path/to/new-private-review
```

The lookup uses the complete source-bound ledger. A confirmation qualifies
when its estimated contact and its live counter update both come after the
selected frame, and the estimate is within the processed recording. The
report selects the earliest qualifying **estimated contact** even if another
catch reached the counter first. Close-out confirmations are excluded.
A delayed update for an earlier flight is listed separately.

Use the original frames between the pickup and the selected contact to check
whether the juggler made an earlier catch that the counter missed. When that
stretch exceeds the frame cap, the page identifies the missing frame range.
Equal earliest estimates retain their original confirmation indices for
individual review with `--catch-index`. A search with no qualifying
confirmation shows the replay horizon and the source frame you selected.
Only the processed portion of a partial replay can support that lookup.

A failed reception can also be linked to its actual issued confirmation with a
separate source-review outcome:

```sh
juggletrack source-review VIDEO --frames FIRST LAST --out PRIVATE_GALLERY
# Review the same physical prop in the gallery's focal-flight review format.
# Mark at least three incoming descending centers and two subsequent falling
# centers, preserving uncertainty around contact rather than inferring support.
juggletrack review-live-failed-reception VIDEO LIVE_SESSION_JSON \
  PRIVATE_GALLERY/manifest.json FOCAL_REVIEW_JSON \
  --catch-index 1 --radius-px 20 --out PRIVATE_OUTCOME_JSON
```

The command checks source SHA-256 and native frame clocks, uniquely matches the
reviewed descending centers against every recorded confirmation fit, and rejects
intervening reviewed retention. It reports the second falling frame's time
relative to the actual issue frame. This is retrospective evidence availability,
not measured automatic detection latency. The original confirmation block and
report counts are copied intact into the new outcome; the input ledger and live
counter remain unchanged. Reused rolling-window arc IDs do not identify a prop.

## Correct a saved live session total

Supply one gallery manifest and focal review for each ball seen falling past the
hand. The command compares the marked descent with every confirmation's fitted
trajectory to identify the ball. Confirmation indices refer to the original
recording order, starting at one.

```sh
juggletrack review-live-failed-receptions VIDEO LIVE_SESSION_JSON \
  GALLERY_1/manifest.json FOCAL_REVIEW_1.json \
  GALLERY_2/manifest.json FOCAL_REVIEW_2.json \
  --out reviewed-session.json
```

Use `--radius-px` to set the matching distance in native image pixels (default
20). Supply a new path with `--out`, or omit it to print JSON to stdout and a
short total to stderr. The command checks the source video hash, gallery
dimensions, native timestamps, and all confirmation rows.

Each uniquely matched escape reduces the saved total once. A repeated review,
an ambiguous match, or a descent with no matching confirmation leaves the
total intact. A confirmation with missing geometry also blocks a subtraction
if its issue frame could include three of the marked incoming positions.
For a session that ended early, later source frames may establish that the
ball fell. Only positions within the recorded fit can establish which ball
was counted.

The report includes the original ledger, the kept and removed indices, and the
source frames and input hashes for each decision. `reviewed_confirmed_count`
includes the entire saved session. `reviewed_hud_feed_count` includes only
confirmations issued during playback. A ball first counted at close-out can
affect the former, and its review gives the close-out frame and time. Other
confirmations carry through pending further review.
