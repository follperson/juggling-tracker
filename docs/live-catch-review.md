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
