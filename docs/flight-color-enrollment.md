# Experimental colors from early flights

`juggletrack balls enroll-flights VIDEO --detections detections.jsonl --before 12 --out bank`
exports reusable `profile-*.json` files and `enrollment.json` into a new directory.
It samples only original pixels at or before the inclusive source-session cutoff,
using detector boxes supported by observed rising and falling ballistic paths.
No accepted juggling run is required. A prefix without enough pure chromatic
samples produces an explicit abstention and no profiles.

The receipt records source and detection hashes, native frame timestamps, the
decoded prefix hash, fitted support paths and every successful source sample.
Decoder and saved-detection clocks must agree with native source timestamps.
Existing detector-source content bindings are checked; legacy streams retain an
explicit `unbound` status because matching clocks alone cannot establish origin.
Native timestamps require ffprobe. A declared cutoff beyond a shorter donor's
last frame samples its observed source only and records the actual observed end.

The default preserves each witnessed flight's narrow color mode. `--broaden`
explicitly applies the experimental offline recovery allowance: multiply radius
by sqrt(2) and saturation floor by .85. It changes exported appearance bounds,
not the physical flight verifier. Different framing, illumination, blur and
moving skin can still prevent useful recovery or admit distractors.

`--split-hues` instead uses the same pure palette grouper as manual palette
enrollment on the already sampled records. It preserves one or two color modes;
each needs three distinct source frames and split groups cannot share a frame.
Ambiguous diffuse or unstable colors produce an abstention. The receipt stores
membership indices, source frames and contributing flight IDs. This option
changes aggregation only; it never samples later frames or changes the flight
support gate. `--broaden` remains a separate optional allowance.

These profiles are experimental proposals. Exporting a bank does not establish
catch accuracy, physical ball identity, or successful transfer to another video.
Activate live supplemental pixels after the enrollment cutoff when evaluating
causal recovery. A whole-file offline replay of an early bank answers a different
question because it can revisit frames preceding enrollment.

### Separate prefix detector size

A primary input size can have too few usable early flights to enroll colors even
when a smaller input detects them. Use an explicitly separate calibration pass
on each prefix frame while keeping the primary detector at its requested size:

```sh
juggletrack live VIDEO --imgsz 1280 --color-calibration-imgsz 640 \
  --learn-colors-for 12 --catch-matching persistent --catch-events \
  --no-display --out PRIVATE_OUTPUT
```

The calibration detector runs only through the inclusive 12-second cutoff. It
supplies appearance seeds, not primary events. After that prefix, only the
primary detector and enrolled color stream run. This adds one detector forward
pass per prefix frame; it does not change the model weights. Receipts distinguish
primary and calibration detector settings and prefix detection counts.

For controlled replay, use `--detections PRIMARY_JSONL` and
`--color-calibration-detections CALIBRATION_JSONL` instead of the calibration
size. The calibration file goes through the same source-binding and frame
validation as the primary replay and requires verified source provenance in its
sibling `analysis.json`; an unbound legacy stream is rejected. Its receipt records its own path, digest and
source-binding result and labels the run as saved-detection replay with no
inference. The two replay files must differ. A separate size requires fresh
primary inference and must differ from `--imgsz`; it cannot combine with saved
detections. Both separate-calibration options require `--learn-colors-for`.
