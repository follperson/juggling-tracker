"""juggletrack CLI: analyze videos, evaluate against labels."""
from __future__ import annotations

import enum
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import typer

from juggletrack.data.practice_intake import (
    PracticeAllowedUse,
    PracticeContinuity,
    PracticeSourceKind,
)

if TYPE_CHECKING:
    from juggletrack.pipeline.live import PracticeScore
    from juggletrack.practice.patterns import RunPattern
    from juggletrack.types import Detection, Run, SessionResult, UncountedPart

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _print_version(value: bool) -> None:
    if value:
        from importlib.metadata import version

        typer.echo(f"juggletrack {version('juggletrack')}")
        raise typer.Exit()


@app.callback()
def main(
    _version: bool = typer.Option(
        False, "--version", callback=_print_version, is_eager=True,
        help="Print the installed version and exit",
    ),
) -> None:
    pass


class DetectorBackend(str, enum.Enum):
    yolo = "yolo"
    motion = "motion"


class DotsMode(str, enum.Enum):
    tracked = "tracked"
    verified = "verified"
    all = "all"
    none = "none"


class CatchMatching(str, enum.Enum):
    flight = "flight"
    carry = "carry"
    paired = "paired"
    time = "time"
    persistent = "persistent"
    shared = "shared"


def _resolve_model(model: str | None) -> str:
    from juggletrack.detect.weights import resolve_model

    try:
        return resolve_model(model)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _is_local_path(source: str) -> bool:
    """False for what OpenCV opens without a file of that name: a URL or an image-sequence pattern."""
    return "://" not in source and "%" not in source


def _load_replay(
    detections: Path, video: Path | str | None, *, validate_frames: bool = True,
    provenance: dict | None = None, param_hint: str = "--detections",
) -> list[Detection]:
    """Load saved detections. With a local video, also check they fit inside it."""
    import hashlib
    import io

    from juggletrack.pipeline.offline import check_frames_in_video, parse_detections_jsonl
    from juggletrack.pipeline.source_binding import check_detector_source
    from juggletrack.video.reader import VideoReader

    source_bytes = detections.read_bytes()
    digest = hashlib.sha256(source_bytes).hexdigest() if video is not None or provenance is not None else None
    if video is not None:
        try:
            binding = check_detector_source(detections, video, detections_sha256=digest)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint=param_hint) from exc
    frame_count = None
    if validate_frames and video is not None:
        with VideoReader(video) as reader:
            frame_count = reader.info.frame_count
    try:
        dets = parse_detections_jsonl(io.BytesIO(source_bytes), detections)
        if frame_count is not None:
            check_frames_in_video(dets, frame_count, video_path=video)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint=param_hint) from exc
    if provenance is not None:
        provenance.update(detections_sha256=digest, detections_path=str(detections.resolve()))
        if video is not None:
            provenance['detector_source_binding'] = binding
    return dets


def _warn_if_short(video: Path, decoded: int, frame_count: int) -> None:
    if decoded < 0.9 * frame_count:
        typer.echo(
            f"warning: decoded {decoded} of the {frame_count} frames the header of {video} "
            "reports; the file may be cut short or its header may be stale",
            err=True,
        )


def _detect(video: Path, detector, stride: int) -> tuple[list[Detection], int]:
    """Return the detections and the number of frames decoded, warning on a short read."""
    from juggletrack.pipeline.offline import detect_frames
    from juggletrack.video.reader import VideoReader

    with VideoReader(video) as reader:
        dets, decoded = detect_frames(reader, detector, stride)
        frame_count = reader.info.frame_count
    _warn_if_short(video, decoded, frame_count)
    return dets, decoded


def _yolo_detector(model, conf, imgsz, device):
    from juggletrack.detect.yolo import YOLODetector

    return YOLODetector(model_path=_resolve_model(model), conf=conf, imgsz=imgsz, device=device)


def _check_out_dir(out: Path) -> Path:
    """Fail unless --out is, or could be created as, a writable directory. Create nothing."""
    # lexists and isdir never raise: a dangling link is there as far as mkdir
    # is concerned, and a parent that may not be searched is not writable.
    existing = next(p for p in (out, *out.parents) if os.path.lexists(p))
    if not os.path.isdir(existing):
        raise typer.BadParameter(f"cannot write {out}: {existing} is not a directory",
                                 param_hint="--out")
    if not os.access(existing, os.W_OK | os.X_OK):
        raise typer.BadParameter(f"cannot write {out}: {existing} is not writable",
                                 param_hint="--out")
    return out


def _check_report_output(out: Path, inputs: list[Path]) -> None:
    if out.is_dir():
        raise ValueError("report output must be a file")
    for source in inputs:
        if out.resolve() == source.resolve() or (
            out.exists() and source.exists() and out.samefile(source)
        ):
            raise ValueError(f"report output must not overwrite an input: {source}")


@contextmanager
def _atomic_report(out: Path, *, overwrite: bool = True):
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "report"
        yield path
        if overwrite:
            path.replace(out)
        else:
            # Both names are on the same filesystem; link publishes atomically
            # and fails if another writer created the requested NEW output.
            os.link(path, out)


def _result_name(video: Path) -> str:
    """The recorder calls every take raw.mp4, so only the folder tells two takes apart.
    ``live --record`` numbers the earlier ones, such as raw-1.mp4."""
    if not (raw := re.fullmatch(r"raw(-\d+)?\.mp4", video.name)):
        return video.stem
    take, number = video.parent.resolve(), raw[1] or ""
    if take.name == "continuation":
        return f"{take.parent.name}-continuation{number}"
    return f"{take.name}{number}" if take.name else video.stem


# The files of ``live`` in its folder. The earlier ones have a number.
_LIVE_FILE = re.compile(r"(?:live_session|raw|frames)(?:-(\d+))?\.(?:json|mp4|csv)", re.IGNORECASE)


def _set_aside(out: Path, keep: list[Path]) -> list[Path]:
    """Rename what an earlier live session left to name-N, with N one above the highest
    number in the folder. The video and its clock stay together. A raw.mp4 without
    frames.csv is not from ``live`` and stays. So do both when one of them cannot be
    renamed: they must not cost the new session."""
    video, clock = out / "raw.mp4", out / "frames.csv"
    files = [out / "live_session.json"]
    if clock.exists() and not {video.resolve(), clock.resolve()} & {path.resolve() for path in keep}:
        files += [video, clock]
    files = [path for path in files if path.exists()]
    if not files:
        return []
    numbers = [int(m[1]) for path in out.iterdir() if (m := _LIVE_FILE.fullmatch(path.name)) and m[1]]
    n = max(numbers, default=0) + 1
    moved = []
    for path in files:
        try:
            moved.append(path.rename(path.with_stem(f"{path.stem}-{n}")))
        except OSError:
            if path.suffix == ".json":
                raise
            if path == clock and video in files:
                moved.pop().rename(video)
            break
    return moved


def _print_streaks(practice: PracticeScore) -> None:
    from juggletrack.pipeline.framing import no_drop_seen

    practice_runs = practice.primary_run_catches
    entered = practice.primary_run_entered
    for i, run in enumerate(practice.primary_runs):
        span = f"{run.start_t:.2f}s"
        if run.last_catch_t is not None:
            span += f" to {run.last_catch_t:.2f}s"
        corrected = practice_runs[i] if practice_runs else run.catches
        edited = (f" (your count {corrected})" if entered and entered[i] else
                  f" (corrected to {corrected})" if corrected != run.catches else "")
        # A streak can go on after a drop, so do not say that the drop ended it.
        ending = f"drops {run.drops}" if run.drops else no_drop_seen(practice.hand_lines.get(i, 0.), run.catches)
        typer.echo(f"run {i + 1}: {span}  catches {run.catches}{edited}  {ending}")


def _write_patterns(out: Path, evidence: list[RunPattern]) -> None:
    with _atomic_report(out) as path:
        path.write_text(json.dumps([r.model_dump() for r in evidence], indent=2) + "\n")


_STRIDE_HELP = (
    "Sample every Nth frame. Keep N / fps at or below 0.18 seconds "
    "(at most 5 at 30 fps). Use 1 for best coverage."
)


def _warn_sparse_stride(video: Path, stride: int, link_max_dt: float) -> bool:
    """Check the requested sampling grid before starting a costly detector pass."""
    if stride == 1:
        return False
    from juggletrack.arcs.extract import _STATIC_RUN_GAP_S
    from juggletrack.video.reader import VideoReader

    with VideoReader(video) as reader:
        fps = reader.info.fps
    gap = stride / fps
    if gap > link_max_dt:
        risk = f"Balls may not link across frames (limit {link_max_dt:g} s)"
    elif gap > _STATIC_RUN_GAP_S:
        risk = f"Stationary objects may pass the background filter (limit {_STATIC_RUN_GAP_S:g} s)"
    else:
        return False
    typer.echo(
        f"warning: --stride {stride} at {fps:g} fps gives a nominal gap of {gap:.3f} s. "
        f"{risk}. Try --stride 1 for more reliable results.",
        err=True,
    )
    return True


@app.command()
def analyze(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path | None = typer.Option(
        None, help="Output directory (default outputs/<stem>). A raw.mp4 gets the name of its folder",
    ),
    overlay: bool = typer.Option(True, help="Render debug overlay video"),
    from_s: float = typer.Option(0., min=0., help="Ignore setup before this source time in seconds. "
                                 "Keeps the original clock and saved detections."),
    to_s: float | None = typer.Option(None, help="Ignore observations at or after this source time "
                                    "in seconds. Choose a pause after the last catch."),
    show_patterns: bool = typer.Option(False, "--patterns",
        help="Write patterns.json and show the observed pattern during each run"),
    pattern_motion: bool = typer.Option(False, "--pattern-motion",
        help="Experimental replay cue for repeated high motion one way and low motion back. Implies --patterns."),
    pattern_window_seconds: float | None = typer.Option(None,
        help="Review fixed source-time pattern windows; implies --patterns"),
    save_intermediates: bool = typer.Option(False, help="Save detections.jsonl"),
    recover_color_runs: bool | None = typer.Option(
        None, "--recover-color-runs/--no-recover-color-runs", show_default=False,
        help="Use observed prop colors to find additional runs. On by default for full-frame "
             "detector runs. Pass explicitly to examine the source pixels with saved detections."),

    recovery_profile: list[Path] | None = typer.Option(
        None, "--recovery-profile", exists=True, dir_okay=False,
        help="Repeat known ball-color profiles: recover only an otherwise empty result, after "
             "normal/automatic recovery. Reads raw source pixels even with --detections."),
    profile_motion_recovery: bool = typer.Option(False, "--profile-motion-recovery",
        help="Experimental symmetric motion recovery with explicit --recovery-profile colors."),
    estimate_contact_times: bool = typer.Option(True,
        help="Estimate offline catch times from the observed ball motion"),
    recover_regular_cascades: bool = typer.Option(True,
        help="Recover a continuous alternating cascade across fragmented runs"),
    recover_stable_apexes: bool = typer.Option(True,
        help="Recover additional witnessed flights in a stable cohort"),
    check_floor_y: float | None = typer.Option(None, min=0, max=1,
        help="Experimental slip check. Ball center at rest on the floor, as a fraction from the top."),
    recover_low_catches: bool = typer.Option(False, "--recover-low-catches",
        help="Experimentally check a low save. With --check-floor-y, require the ball to stay above the floor."),
    recover_noisy_flights: bool = typer.Option(False, "--recover-noisy-flights",
        help="Experimentally recover sparse, noisy or joined throws and flights or drops hidden by a stationary ball."),
    detections: Path | None = typer.Option(
        None, exists=True, dir_okay=False,
        help="Replay saved detections.jsonl instead of running the detector",
    ),
    model: str | None = typer.Option(None, help="Weights (default: env or local v3 model)"),
    conf: float = typer.Option(0.05, min=0, max=1, help="Detector confidence threshold"),
    imgsz: int = typer.Option(640, min=32, help="Detector input size"),
    stride: int = typer.Option(1, min=1, help=_STRIDE_HELP),
    device: str | None = typer.Option(None, help="Torch device (mps/cpu/cuda)"),
    link_max_dist: float = typer.Option(
        0.08, help="Linker max normalized distance per step (extract_arcs knob)"
    ),
    dots: DotsMode = typer.Option(
        DotsMode.verified,
        help="Overlay dot filtering: 'verified' (default, arc-assigned "
        "detections only), 'tracked' (experimental orange position estimates in short "
        "gaps, no effect on counts), 'all' (every raw detection), or 'none'",
    ),
) -> None:
    """Find juggling runs, catches and drops in a video; write analysis.json and an overlay."""
    from math import isfinite

    from pydantic import ValidationError

    from juggletrack.analyze import AnalyzeConfig
    from juggletrack.pipeline.offline import AnalysisStartError, run_offline

    if check_floor_y is not None and not 0 < check_floor_y < 1:
        raise typer.BadParameter("use a fraction strictly between 0 and 1", param_hint="--check-floor-y")
    if not isfinite(from_s):
        raise typer.BadParameter("must be finite", param_hint="--from-s")
    if to_s is not None and (not isfinite(to_s) or to_s <= from_s):
        raise typer.BadParameter("must be finite and greater than --from-s", param_hint="--to-s")
    if pattern_motion:
        show_patterns = True
    if pattern_window_seconds is not None:
        if not isfinite(pattern_window_seconds) or pattern_window_seconds <= 0:
            raise typer.BadParameter("must be finite and positive", param_hint="--pattern-window-seconds")
        from juggletrack.video.reader import VideoReader

        # Reject obviously unrepresentable bins before detector setup or output
        # creation. The classifier also checks actual source-clock bounds.
        with VideoReader(video) as reader:
            source_span = reader.info.duration
        if source_span + pattern_window_seconds <= source_span:
            raise typer.BadParameter("is below source-clock precision", param_hint="--pattern-window-seconds")
        show_patterns = True

    try:
        config = AnalyzeConfig(link_max_dist=link_max_dist,
                               estimate_contact_times=estimate_contact_times,
                               recover_regular_cascades=recover_regular_cascades,
                               recover_stable_apexes=recover_stable_apexes,
                               recover_noisy_flights=recover_noisy_flights)
    except ValidationError as exc:
        raise typer.BadParameter(exc.errors()[0]["msg"], param_hint="--link-max-dist") from exc
    out_dir = _check_out_dir(out or Path("outputs") / _result_name(video))
    if (from_s or to_s is not None) and detections is not None:
        # A replay report must not replace the original detector binding.
        sibling = detections.with_name("analysis.json")
        try:
            inputs = [detections, video]
            if sibling.exists():
                inputs.append(sibling)
            _check_report_output(out_dir / "analysis.json", inputs)
            if save_intermediates:
                _check_report_output(out_dir / "detections.jsonl", inputs)
        except ValueError as exc:
            raise typer.BadParameter("choose a separate output directory for this replay",
                                     param_hint="--out") from exc
    if show_patterns:
        try:
            _check_report_output(out_dir / "patterns.json",
                                 [p for p in (video, detections) if p is not None])
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--out") from exc
    profiles = []
    if profile_motion_recovery and not recovery_profile:
        raise typer.BadParameter("requires --recovery-profile", param_hint="--profile-motion-recovery")
    if recovery_profile:
        from juggletrack.detect.registered import BallProfile

        try:
            written = ["analysis.json"]
            if overlay:
                written.append("overlay.mp4")
            if show_patterns:
                written.append("patterns.json")
            if save_intermediates:
                written.append("detections.jsonl")
            inputs = [video, *recovery_profile]
            for filename in written:
                _check_report_output(out_dir / filename, inputs)
            for path in recovery_profile:
                profiles.append(BallProfile.model_validate_json(path.read_bytes()))
        except (OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc), param_hint="--recovery-profile") from exc
    warned = _warn_sparse_stride(video, stride, config.link_max_dt)
    if detections is not None:
        # Let run_offline reuse any recovery decode for validation and retain
        # the observed span when a stale header requires an EOF check.
        source = _load_replay(detections, video, validate_frames=False)
    else:
        from juggletrack.detect.yolo import YOLODetector

        source = YOLODetector(
            model_path=_resolve_model(model), conf=conf, imgsz=imgsz, device=device
        )

    try:
        session, analysed, info = run_offline(
            video, source,
            out_dir=out_dir, save_intermediates=save_intermediates, stride=stride,
            config=config, recover_color_runs=recover_color_runs, recover_low_catches=recover_low_catches,
            check_floor_y=check_floor_y,
            recovery_profiles=profiles, profile_motion_recovery=profile_motion_recovery,
            validate_source_frames=detections is not None, from_s=from_s, to_s=to_s,
        )
    except AnalysisStartError as exc:
        raise typer.BadParameter(str(exc), param_hint="--from-s") from exc
    except ValueError as exc:
        if detections is not None:
            raise typer.BadParameter(str(exc), param_hint="--detections") from exc
        raise
    if to_s is not None:
        typer.echo(f"Analyzing from {from_s:g}s up to but excluding {to_s:g}s on the original video clock.")
        typer.echo("Choose a pause after the last catch. Cutting through a run can change earlier counts.")
    elif from_s:
        typer.echo(f"Analyzing from {from_s:g}s on the original video clock.")
    if lost := session.meta.get("floor_misses"):
        typer.echo(f"Floor check found {lost} missed {'drop' if lost == 1 else 'drops'}. "
                   "Check the video for a save or another ball.", err=True)
    if "low_catch_recovered" in session.meta:
        typer.echo("Experimental recovery changed one drop to a catch. Check the video for a slip.", err=True)
    if "low_rethrow_recovered" in session.meta:
        typer.echo("Experimental recovery counted a low catch before the last throw. "
                   "Check the video for a slip or a second ball.", err=True)
    if session.meta.get("crossing_flights_recovered"):
        typer.echo("Experimental recovery used throws across the body instead of lifts in the hands. "
                   "Check the overlay for missed catches.", err=True)
    if session.meta.get("sparse_flights_recovered"):
        typer.echo("Experimental recovery replaced mixed paths in a sparsely sampled cascade. "
                   "Only catches followed by a matching rethrow count. Check the ending and any slips.", err=True)
    if session.meta.get("parked_flights_recovered"):
        typer.echo("Experimental recovery tracked throws past a stationary spot. "
                   "Only catches followed by a matching rethrow count. Check the ending and any slips.", err=True)
    if added := session.meta.get("noisy_flights_recovered"):
        typer.echo(
            f"Experimental recovery added {added} {'catch' if added == 1 else 'catches'}. "
            "Check the overlay for slips or duplicate balls.",
            err=True,
        )
    if removed := session.meta.get("split_descents_removed"):
        typer.echo(f"Experimental recovery removed {removed} duplicate "
                   f"{'catch' if removed == 1 else 'catches'} from split descents. "
                   "Check the overlay for two balls landing together.", err=True)
    hidden = session.meta.get("hidden_drop_found")
    if hidden is not None and any(d.arc_id == hidden for d in session.drops):
        typer.echo("Experimental recovery changed one catch to a drop. "
                   "Check the video for a save or another ball.", err=True)
    if stride > 1 and not any(run.catches for run in session.runs):
        if not warned:
            typer.echo(f"warning: --stride {stride} produced no catches.", err=True)
        typer.echo(
            "To retry one attempt, choose a new output directory such as --out retry. "
            "Run the original video at --stride 1 with --from-s and --to-s in seconds. "
            "Omit --detections to read skipped frames. Leave off --save-intermediates "
            "to limit detector work.",
            err=True,
        )
    if "frames_decoded" in session.meta:
        _warn_if_short(video, session.meta["frames_decoded"], info.frame_count)

    evidence = []
    motion = {}
    if show_patterns:
        from juggletrack.practice.patterns import recognize_patterns

        evidence = recognize_patterns(session, window_seconds=pattern_window_seconds)
        _write_patterns(out_dir / "patterns.json", evidence)
        if pattern_motion:
            from juggletrack.practice.motion import opposing_motion

            motion = opposing_motion(evidence, session.arcs, analysed, config)

    from juggletrack.pipeline.framing import drops_seen, first_leaving_throws, hands_too_low, run_ending
    from juggletrack.practice.activity import run_activity
    from juggletrack.practice.streak_stats import describe
    from juggletrack.types import run_hand_line

    activity = run_activity(session)
    stats = {s.run_number: s for s in session.streak_stats or []}
    for i, run in enumerate(session.runs):
        # A negative start_t is a throw extrapolated to before the first frame.
        span = f"{max(run.start_t, 0.0):.2f}s to {run.end_t:.2f}s"
        if run.start_t < 0:
            span += " (began before the clip)"
        pattern = f"  pattern={evidence[i].family}" if show_patterns else ""
        ending = run_ending(run, session.hand_line_y)
        typer.echo(f"run {i + 1}: {span}  catches {run.catches}  {ending}{pattern}")
        if i + 1 in stats:
            typer.echo(f"  throws: {describe(stats[i + 1])}")
        for cue in motion.get(i + 1, []):
            typer.echo(f"  Screen motion {cue.start_t:.2f}s to {cue.end_t:.2f}s  {cue.label}")
        owned = activity[i]
        if owned.catches_after_end:
            typer.echo(
                f"  owned catches continue to {owned.last_owned_catch_t:.2f}s; "
                f"{owned.catches_after_end} after reported end "
                "(does not establish an uninterrupted pattern)"
            )
    typer.echo(
        f"total: {sum(r.catches for r in session.runs)} catches, "
        f"{sum(r.throws for r in session.runs)} throws"
    )
    typer.echo(
        f"{len(session.runs)} run(s), {drops_seen(len(session.drops))}; "
        f"results in {out_dir}"
    )
    if any(hands_too_low(run_hand_line(run, session.hand_line_y), run.catches) for run in session.runs):
        typer.echo(
            "Your hands were close to the lower edge of the picture, so a dropped ball can fall "
            "out of it unseen. Next time, move the camera back until a quarter of the picture is "
            "free below your hands.",
            err=True,
        )
    from juggletrack.arcs.uncounted import lacks_catches

    # Options such as --recover-low-catches can add the missing catches after the parts were chosen.
    lacking = [part for part in session.uncounted or [] if lacks_catches(part, session.runs)]
    for number, part in enumerate(lacking, 1):
        typer.echo(_uncounted_notice(part, session.runs, number), err=True)
    if left := first_leaving_throws(analysed):
        # An answer at the side can come from balls carried out in the hands.
        edge = "top" if "top" in left else "side"
        # Tilting the camera up would push the hands towards the lower edge.
        advice = ("move the camera back, about one and a half times as far away"
                  if edge == "top" else "move the camera further back")
        typer.echo(
            f"Balls left the picture at the {edge}, for example at {left[edge]:.1f}s. "
            "If you were juggling then, catches can be missing from the count. "
            f"Next time, {advice}.",
            err=True,
        )
    # Last, so that nobody waits for a count that is already known.
    if overlay:
        from juggletrack.pipeline.overlay import render_overlay

        typer.echo(f"making the marked video {out_dir / 'overlay.mp4'}", err=True)
        render_overlay(video, session, out_dir / "overlay.mp4",
                       detections=analysed, dots=dots.value, patterns=evidence, motion=motion)


def _uncounted_notice(part: UncountedPart, runs: list[Run], number: int) -> str:
    """What this part adds to ``runs`` when it is counted alone, and how to do that."""
    from juggletrack.arcs.uncounted import clearly_more, hidden_streaks, missing_streaks, shown_catches

    missing = [streak.catches for streak in missing_streaks(part, runs)]
    shown = shown_catches(part, runs)
    others = part.catches - sum(missing)
    adds = []
    if missing:
        *first, last = map(str, missing)
        adds.append(f"{len(missing)} more {'streaks' if first else 'streak'} of "
                    f"{', '.join(first) + ' and ' if first else ''}{last} {'catch' if missing == [1] else 'catches'}")
    if clearly_more(others, shown):
        adds.append(f"{others} catches instead of {shown}{' in the others' if missing else ''}")
    lost = "".join(
        f" Counted alone, it does not show the whole streak of {run.catches} catches from "
        f"{max(run.start_t, 0):.1f}s to {run.end_t:.1f}s."
        for run in hidden_streaks(part, runs))
    return (
        f"If you were juggling between {part.start_t:g}s and {part.end_t:g}s, that part has {' and '.join(adds)}. "
        "The count lacks catches there, because the paths do not fit the rest of the recording. To count this "
        f"part alone, add --from-s {part.start_t:g} --to-s {part.end_t:g} and a new output directory such as "
        f"--out part{number}.{lost}"
    )


def _read_analysis(analysis_json: Path, *, data: bytes | None = None) -> SessionResult:
    from juggletrack.types import SessionResult

    document = json.loads(analysis_json.read_bytes() if data is None else data)
    keys = document if isinstance(document, dict) else {}
    missing = [key for key in ("schema_version", "runs", "arcs") if key not in keys]
    if missing:
        raise ValueError(
            f"{analysis_json} has no {', '.join(missing)} key; expected an analysis.json "
            "written by juggletrack analyze"
        )
    return SessionResult.model_validate(document)


def _format_flight_gap(start_t: float, end_t: float) -> str:
    if round(start_t, 2) == round(end_t, 2):
        return f"{start_t:.3f}–{end_t:.3f}s (<0.01s)"
    return f"{start_t:.2f}–{end_t:.2f}s"


@app.command()
def patterns(
    analysis_json: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path | None = typer.Option(None, help="Write per-run pattern evidence to JSON"),
    details: bool = typer.Option(False, help="Show usable flight times and side evidence"),
    timeline: bool = typer.Option(False, help="Locate rhythm and landing evidence by arc pair"),
    ball_count: bool = typer.Option(False,
        help="Show conditional steady-pattern ball candidates and flight/beat evidence"),
    window_seconds: float | None = typer.Option(None,
        help="Review occupied non-overlapping source-time windows within each run"),
    from_s: float | None = typer.Option(None, help="Selected source-time start in seconds (requires --to-s)"),
    to_s: float | None = typer.Option(None, help="Selected source-time end in seconds (requires --from-s)"),
) -> None:
    """Review a recorded run for cascade-like or asynchronous fountain-like throws."""
    from juggletrack.practice.patterns import recognize_pattern_range, recognize_patterns

    selection = None
    try:
        if out is not None:
            _check_report_output(out, [analysis_json])
        if from_s is not None or to_s is not None:
            if from_s is None or to_s is None:
                raise ValueError("--from-s and --to-s must be supplied together")
            if window_seconds is not None:
                raise ValueError("selected ranges cannot be combined with --window-seconds")
            selection = recognize_pattern_range(_read_analysis(analysis_json), from_s=from_s,
                                                to_s=to_s, timeline=timeline, ball_count=ball_count)
            evidence = [r.evidence for r in selection.runs]
            if out is not None:
                with _atomic_report(out) as path:
                    path.write_text(selection.model_dump_json(indent=2) + "\n")
        else:
            evidence = recognize_patterns(_read_analysis(analysis_json), timeline=timeline,
                                          ball_count=ball_count, window_seconds=window_seconds)
            if out is not None:
                _write_patterns(out, evidence)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if selection is not None:
        typer.echo(f"Selected source time {selection.start_t:.2f}–{selection.end_t:.2f}s")
        for gap in selection.gaps:
            typer.echo(f"  Gap {gap.start_t:.2f}–{gap.end_t:.2f}s: no detected run; pattern unknown.")
        if details:
            for run in selection.runs:
                typer.echo(f"  Run {run.run_number} boundary exclusions: {run.boundary_excluded_arc_ids}; "
                           f"observed spans crossing a boundary: {run.observed_boundary_arc_ids}; "
                           f"unusable: {run.unusable_arc_ids}; unlocated: {run.unlocated_arc_ids}.")
    if not evidence and selection is None:
        typer.echo("No run was detected.")
    for index, r in enumerate(evidence):
        typer.echo(f"Run {r.run_number} ({max(0.0, r.start_t):.2f}–{r.end_t:.2f}s)  "
                   f"{r.family}  |  {r.usable_flights}/{r.run_arcs} usable flights. {r.reason}")
        if selection is not None and (gaps := selection.runs[index].flight_gaps):
            longest = max(gaps, key=lambda gap: gap.end_t - gap.start_t)
            unit = "interval" if len(gaps) == 1 else "intervals"
            typer.echo(f"  {len(gaps)} {unit} without a usable fitted flight. "
                       f"Longest {_format_flight_gap(longest.start_t, longest.end_t)}.")
            typer.echo("  Check the source video for activity during the gap.")
            if details:
                for gap in gaps:
                    typer.echo(f"    Flight gap {_format_flight_gap(gap.start_t, gap.end_t)}")
        if ball_count:
            count = r.ball_count
            ratio = "unknown" if count.flight_to_beat is None else f"{count.flight_to_beat:.3f}"
            typer.echo(f"  Fitted flight/beat={ratio}; dwell envelope=0–2 beats.")
            if count.median_flight_s is not None:
                typer.echo(f"  Median fitted flight={count.median_flight_s:.3f}s; "
                           f"median launch beat={r.beat_s:.3f}s.")
            if count.ratio_variability_interval is not None:
                low, high = count.ratio_variability_interval
                typer.echo(f"  Empirical ratio variability={low:.3f}–{high:.3f}.")
            candidates = "unknown" if count.candidates is None else str(count.candidates)
            typer.echo(f"  Conditional ball candidates={candidates}. {count.reason}")
            typer.echo(f"  {count.qualification}")
        if details:
            if r.midpoint_x is not None:
                typer.echo(f"  Side evidence: {r.crossing} crossing, {r.same_side} same-side, "
                           f"{r.usable_flights - r.crossing - r.same_side} unresolved; "
                           f"midpoint x={r.midpoint_x:.3f}, margin={r.side_margin_x:.3f}.")
            if r.adjacent_pairs:
                typer.echo(f"  Adjacent pairs: {r.regular_launch_pairs}/{r.adjacent_pairs} "
                           f"regular launches, {r.alternating_landing_pairs}/{r.adjacent_pairs} "
                           f"alternating landings, {r.overlapping_pairs}/{r.adjacent_pairs} overlap; "
                           f"90th/10th flight duration ratio={r.duration_ratio:.2f}.")
            for flight in r.flights:
                typer.echo(f"  Arc {flight.arc_id}: {flight.launch_t:.2f}–{flight.landing_t:.2f}s "
                           f"x={flight.launch_x:.3f}→{flight.landing_x:.3f} {flight.geometry}")

        if timeline:
            typer.echo("  Timeline of successive usable fitted flights; times are fitted, "
                       "not observed contacts. Rhythm uses the "
                       + ("selected-run" if selection is not None else "whole-run") + " beat; "
                       "these are evidence checks, not pattern change points. "
                       "Gaps may include missed or excluded flights.")
            if r.excluded_arc_ids:
                typer.echo("  Unknown launch/landing evidence for excluded run arcs: "
                           + ", ".join(map(str, r.excluded_arc_ids)))
            if not r.pairs:
                typer.echo("  No usable adjacent flight pairs.")
            for pair in r.pairs:
                typer.echo(f"  Arcs {pair.first_arc_id}→{pair.second_arc_id}: "
                           f"launch {pair.first_launch_t:.2f}→{pair.second_launch_t:.2f}s, "
                           f"land {pair.first_landing_t:.2f}→{pair.second_landing_t:.2f}s; "
                           f"rhythm={pair.launch_rhythm} (gap {pair.launch_gap_s:.3f}s), "
                           f"landing-sides={pair.landing_sides}, "
                           f"landing-order={pair.landing_order}, {pair.overlap}")

        if window_seconds is not None:
            review = r.window_review
            typer.echo(f"  Source-time windows ({review.window_seconds:g}s, aligned to run start). "
                       + review.gap_semantics)
            if review.unassigned_arc_ids:
                typer.echo(f"  Unassigned arc IDs: {review.unassigned_arc_ids}")
            for window in review.windows:
                e = window.evidence
                typer.echo(f"  Window {window.window_index} ({window.start_t:.2f}–{window.end_t:.2f}s) "
                           f"{'partial; ' if window.partial else ''}{e.family}: "
                           f"{e.usable_flights}/{e.run_arcs} usable. {e.reason}")
                typer.echo(f"    Boundary exclusions: {window.boundary_excluded_arc_ids}; "
                           f"observed spans crossing a boundary: {window.observed_boundary_arc_ids}; "
                           f"unusable evidence: {window.unusable_arc_ids}.")
                if ball_count:
                    typer.echo(f"    Conditional ball candidates={e.ball_count.candidates}; "
                               "not verified ball counts.")
                if details:
                    for flight in e.flights:
                        typer.echo(f"    Arc {flight.arc_id}: {flight.launch_t:.2f}–"
                                   f"{flight.landing_t:.2f}s {flight.geometry}")
                if timeline:
                    for pair in e.pairs:
                        typer.echo(f"    Arcs {pair.first_arc_id}→{pair.second_arc_id}: "
                                   f"rhythm={pair.launch_rhythm}, landing-sides={pair.landing_sides}, "
                                   f"landing-order={pair.landing_order}, {pair.overlap}")


@app.command()
def pattern_review_eval(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    analysis_json: Path = typer.Argument(..., exists=True, dir_okay=False),
    review_json: Path = typer.Argument(..., exists=True, dir_okay=False),
    gallery: Path = typer.Option(..., exists=True, help="Original source-review gallery or manifest"),
    window_seconds: list[float] = typer.Option(
        ..., help="Use this width for full-session pattern windows; repeat for a batch"
    ),
    out: Path = typer.Option(..., help="Write the evaluated source frames to a new JSON file"),
) -> None:
    """Compare human pattern intervals with existing local-window recognition."""
    import hashlib

    from juggletrack.eval.pattern_review import (
        validate_pattern_review_widths,
        detector_clock_sidecar,
        evaluate_pattern_review_batch,
    )

    try:
        validate_pattern_review_widths(window_seconds)
        manifest = gallery / "manifest.json" if gallery.is_dir() else gallery
        inputs = [video, analysis_json, review_json, manifest]
        _check_report_output(out, inputs)
        if os.path.lexists(out):
            raise ValueError("pattern-review-eval requires a new --out file")
        analysis_data = analysis_json.read_bytes()
        session = _read_analysis(analysis_json, data=analysis_data)
        sidecar = detector_clock_sidecar(analysis_json, session)
        if sidecar is not None:
            _check_report_output(out, [sidecar])
        reports = evaluate_pattern_review_batch(
            video, session, review_json.read_bytes(), manifest.read_bytes(),
            window_seconds=window_seconds, sidecar=sidecar,
        )
        analysis_hash = hashlib.sha256(analysis_data).hexdigest()
        for report in reports:
            report["analysis_sha256"] = analysis_hash
        document = reports[0] if len(reports) == 1 else {
            "schema_version": 1, "kind": "pattern_review_eval_batch", "reports": reports,
        }
        with _atomic_report(out, overwrite=False) as path:
            path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    for report in reports:
        if len(reports) > 1:
            width_label = str(report["window_seconds"]).removesuffix(".0")
            typer.echo(f"Pattern verdicts for {width_label}s windows")
        _show_pattern_review(report)
    typer.echo(f"Pattern verdict report -> {out}")


def _show_pattern_review(report: dict) -> None:
    from collections import Counter

    coverage_labels = {
        "no_run": "no run",
        "skipped_window": "skipped window",
        "ambiguous_run": "ambiguous runs",
    }
    verdict_labels = {
        "match": "match",
        "wrong_family": "wrong family",
        "pause_named_output": "named output during pause",
        "unsupported_human_family": "unscored family",
        "excluded_uncertain": "unscored uncertainty",
    }
    for interval in report["intervals"]:
        if interval["kind"] == "unreviewed":
            continue
        tracker = Counter()
        for segment in interval["segments"]:
            family = segment["output_family"]
            state = (family if family is not None else coverage_labels[segment["coverage"]])
            if state == "undetermined":
                state = "undetermined in occupied window"
            tracker[state] += segment["last_frame_idx"] - segment["first_frame_idx"] + 1
        total = tracker.total()
        observed = ", ".join(f"{state} {count}/{total}" for state, count in tracker.items())
        verdict = "".join(f" · {label} {interval['counts'][category]}"
                          for category, label in verdict_labels.items()
                          if category in interval["counts"])
        first, last = interval["first"]["frame_idx"], interval["last"]["frame_idx"]
        human = interval["family"] or interval["kind"].capitalize()
        typer.echo(f"{first}–{last} · {human} · tracker {observed}{verdict}")
    typer.echo(f"Unreviewed frames: {report['counts']['excluded_unreviewed']}")


@app.command()
def eval(
    analysis_json: Path = typer.Argument(..., exists=True, dir_okay=False),
    labels_json: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path | None = typer.Option(None, help="Write evaluation JSON here"),
    catch_association_tolerance: float = typer.Option(
        0.14, min=0, help="Maximum geometric distance from a contact bracket for frozen pairing (s)"),
    catch_diagnostic_tolerance: float = typer.Option(
        0.0, min=0, help="Timing slack after pairing; original brackets stay unchanged (s)"),
) -> None:
    """Score a saved analysis.json against reviewed runs, drops or catch times."""
    from juggletrack.eval.catch_timing import compare_catch_clocks, evaluate_catch_timing
    from juggletrack.eval.labels import VideoLabels
    from juggletrack.eval.metrics import (
        CATCH_ERROR_PASS,
        RUN_IOU_PASS,
        evaluate_session,
    )

    try:
        if out is not None:
            _check_report_output(out, [analysis_json, labels_json])
        session = _read_analysis(analysis_json)
        labels = VideoLabels.model_validate_json(labels_json.read_text())
        timing = None
        comparison = None
        if labels.catch_windows is not None:
            timing = evaluate_catch_timing(session, labels.catch_windows)
            comparison = compare_catch_clocks(
                session, labels.catch_windows,
                association_tolerance_s=catch_association_tolerance,
                diagnostic_tolerance_s=catch_diagnostic_tolerance,
            )
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    contact_only = labels.catch_windows is not None and not (
        {"runs", "drops"} & labels.model_fields_set
    )
    document = {"video": labels.video, "evaluation_scope": "contact_only"} if contact_only else {}
    typer.echo(f"video: {labels.video}")
    if not contact_only:
        report = evaluate_session(session, labels)

        def fmt(score: float | None, spec: str) -> str:
            return "n/a" if score is None else format(score, spec)

        typer.echo(f"runs: {report.n_pred_runs} predicted / {report.n_labeled_runs} labeled")
        typer.echo(f"run boundary IoU>={RUN_IOU_PASS}: {fmt(report.frac_runs_iou90, '.0%')}")
        typer.echo(f"catch count within +/-{CATCH_ERROR_PASS}: {fmt(report.frac_catch_within_1, '.0%')}")
        typer.echo(
            f"drops: precision {fmt(report.drop_precision, '.2f')} "
            f"recall {fmt(report.drop_recall, '.2f')} "
            f"(tp={report.drop_tp} fp={report.drop_fp} fn={report.drop_fn})"
        )
        document = report.model_dump()
    if comparison is not None:
        typer.echo(f"contact timing: {comparison['associated_pairs']} associated pairs, "
                   f"{comparison['extra_reports']} unpaired reports, "
                   f"{comparison['missed_references']} unpaired references (time-only)")
    if out is not None:
        if timing is not None:
            document.update(catch_timing=timing, catch_clock_comparison=comparison)
        try:
            with _atomic_report(out) as path:
                path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
        except (OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc), param_hint="--out") from exc


@app.command()
def benchmark(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., help="Write benchmark report JSON here"),
    config: Path | None = typer.Option(None, exists=True, dir_okay=False,
                                     help="AnalyzeConfig JSON (otherwise shipped defaults)"),
    realtime: bool = typer.Option(False, help="Also replay constant-rate detections frame by frame"),
) -> None:
    """Benchmark saved detections against independently reviewed event labels."""
    from juggletrack.analyze import AnalyzeConfig
    from juggletrack.eval.benchmark import BenchmarkManifest, run_benchmark
    from juggletrack.eval.metrics import CATCH_ERROR_PASS

    try:
        manifest = manifest.resolve()
        spec = BenchmarkManifest.model_validate_json(manifest.read_text())
        inputs = [manifest] + ([config] if config else [])
        inputs += [manifest.parent / path for c in spec.clips for path in (c.detections, c.labels)]
        _check_report_output(out, inputs)
        cfg = AnalyzeConfig.model_validate_json(config.read_text()) if config else None
        report = run_benchmark(manifest, config=cfg, realtime=realtime)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False))
    summary = report["summary"]
    score = summary["frac_catch_within_1"]
    formatted = f"{score:.1%}" if score is not None else "n/a (no labeled runs)"
    typer.echo(
        f"{summary['n_videos']} videos, {summary['n_labeled_runs']} labeled runs; "
        f"catch count within +/-{CATCH_ERROR_PASS}: {formatted}; "
        f"missed runs {summary['unmatched_labeled']}, extra runs {summary['unmatched_pred']} "
        f"-> {out}"
    )


def _get_detections(video, detections, model, conf, imgsz, stride, device):
    if detections is not None:
        return _load_replay(detections, video)
    return _detect(video, _yolo_detector(model, conf, imgsz, device), stride)[0]


@app.command()
def label(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path | None = typer.Option(
        None, help="Output directory (default outputs/labels/<stem>). A raw.mp4 gets the name of its folder",
    ),
    detections: Path | None = typer.Option(
        None, exists=True, dir_okay=False,
        help="Replay saved detections.jsonl instead of running the detector",
    ),
    detector: DetectorBackend = typer.Option(
        DetectorBackend.yolo,
        help="Use 'motion' for review proposals from a fixed camera. It ignores "
        "--model/--conf/--imgsz. Check every exported image before training.",
    ),
    model: str | None = typer.Option(None, help="Weights (default: env or local v3 model)"),
    conf: float = typer.Option(0.05, min=0, max=1),
    imgsz: int = typer.Option(640, min=32),
    stride: int = typer.Option(1, min=1, help=_STRIDE_HELP + " Ignored with --detections."),
    device: str | None = typer.Option(None),
    link_max_dist: float = typer.Option(
        0.08, help="Linker max normalized distance per step (extract_arcs knob)"
    ),
    negatives: Path | None = typer.Option(
        None,
        help="Also mine arc-rejected junk detections into zero-box hard-negative "
        "images (COCO, same detections, no extra detection pass) at this dir; "
        "a frame that got a label is never a negative",
    ),
    neg_person_model: str = typer.Option(
        "yolo11n.pt",
        help="Stock COCO model for the hard-negative person-region veto "
        "(rejects candidate frames whose 'junk' sits on the juggler -- held "
        "balls and unstitched face/body crossings; turn-4 contamination "
        "postmortem). Runs only on the few frames that survive the pure "
        "gates. 'none' disables the veto (NOT recommended for training data).",
    ),
) -> None:
    """Propose COCO ball boxes from detections that fit a flight path."""
    from juggletrack.analyze import AnalyzeConfig
    from juggletrack.arcs.extract import (
        ball_box, dedup_parallel_arcs, extract_arcs, shows_copies, without_shadows,
    )
    from juggletrack.data.autolabel import (
        calibrate_label_boxes,
        export_hard_negatives,
        export_video_labels,
        select_autolabels,
    )
    from juggletrack.detect.cluster import cluster_detections

    out_dir = _check_out_dir(out or Path("outputs") / "labels" / _result_name(video))
    cfg = AnalyzeConfig()
    if detections is None:
        _warn_sparse_stride(video, stride, cfg.link_max_dt)
    if detector == DetectorBackend.motion:
        typer.echo(
            "Review every exported image before training. Motion can label clothing "
            "or the background as balls, even when the path fits an arc.",
            err=True,
        )
        if detections is None and stride > 1:
            typer.echo(
                "warning: --detector motion degrades at stride>1 (the "
                "background model expects consecutive frames); recommend "
                "--stride 1"
            )
        if detections is not None:
            dets = _load_replay(detections, video)
        else:
            from juggletrack.detect.motion import MotionDetector

            dets = _detect(video, MotionDetector(), stride)[0]
    else:
        dets = _get_detections(video, detections, model, conf, imgsz, stride, device)
    label_dets = cluster_detections(dets, merge_dist=cfg.cluster_merge_dist)
    used: list[Detection] = []
    flights = extract_arcs(label_dets, link_max_dist=link_max_dist, used=used)
    same = dict(overlap_frac=cfg.arc_dedup_overlap_frac, traj_tol=cfg.arc_dedup_traj_tol)
    label_arcs = dedup_parallel_arcs(
        without_shadows(flights, used, **same), ball=ball_box(used), **same)
    if shows_copies(label_arcs, used):
        label_arcs = dedup_parallel_arcs(flights, **same)
    labels, review = select_autolabels(label_dets, label_arcs)
    if detector == DetectorBackend.motion:
        labels = calibrate_label_boxes(labels, label_arcs)
    stats = export_video_labels(
        video, labels, out_dir, review_frames=review,
        motion=detector == DetectorBackend.motion,
    )
    typer.echo(
        f"{stats['n_images']} images, {stats['n_boxes']} boxes, "
        f"{stats['n_review_frames']} review frames -> {out_dir}"
    )
    if negatives is not None:
        neg_stats = export_hard_negatives(
            video, dets, extract_arcs(dets, link_max_dist=link_max_dist), negatives,
            person_model=None if neg_person_model.lower() == "none" else neg_person_model,
            labelled_frames={lb.frame_idx for lb in labels},
        )
        typer.echo(
            f"negatives: {neg_stats['n_images']} images "
            f"({neg_stats['n_candidate_frames']} candidates, "
            f"{neg_stats['n_skipped_ambiguous']} skipped ambiguous, "
            f"{neg_stats['n_skipped_active']} skipped active, "
            f"{neg_stats['n_skipped_transient']} skipped transient, "
            f"{neg_stats['n_skipped_floor']} skipped floor, "
            f"{neg_stats['n_skipped_person']} skipped person"
            + (f", {neg_stats['n_skipped_no_arcs']} skipped no-arcs"
               if neg_stats["n_skipped_no_arcs"] else "")
            + f") -> {negatives}"
        )


@app.command()
def coverage(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    detections: Path | None = typer.Option(
        None, exists=True, dir_okay=False,
        help="Score saved detections.jsonl (pass the SAME --stride it was made with)",
    ),
    model: str | None = typer.Option(None, help="Weights (default: env or local v3 model)"),
    conf: float = typer.Option(0.05, min=0, max=1),
    imgsz: int = typer.Option(640, min=32),
    stride: int = typer.Option(1, min=1),
    device: str | None = typer.Option(None),
) -> None:
    """Detection-coverage stats: the before/after fine-tuning metric."""
    import math
    import statistics
    from collections import Counter

    from juggletrack.video.reader import VideoReader

    if detections is not None:
        dets = _load_replay(detections, video)
        with VideoReader(video) as reader:
            n_frames = reader.info.frame_count
    else:
        dets, n_frames = _detect(video, _yolo_detector(model, conf, imgsz, device), stride)
    off_grid = next((d.frame_idx for d in dets if d.frame_idx % stride), None)
    if off_grid is not None:
        raise typer.BadParameter(
            f"detection at frame {off_grid} is not on the --stride {stride} grid; "
            "pass the stride the detections were made with",
            param_hint="--stride",
        )
    n_sampled = math.ceil(n_frames / stride)
    per_frame = Counter(d.frame_idx for d in dets)
    cov = {
        k: sum(1 for v in per_frame.values() if v >= k) / n_sampled if n_sampled else 0.0
        for k in (1, 2, 3)
    }
    typer.echo(f"detections {len(dets)} over {n_sampled} sampled frames")
    typer.echo(f"coverage >=1: {cov[1]:.1%}  >=2: {cov[2]:.1%}  >=3: {cov[3]:.1%}")
    if dets:
        typer.echo(
            f"median conf {statistics.median(d.confidence for d in dets):.3f}  "
            f"median w {statistics.median(d.w for d in dets):.4f}"
        )


@app.command()
def detection_eval(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    detections: Path = typer.Argument(..., exists=True, dir_okay=False),
    centers_csv: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., help="Write center-metric report JSON here"),
    tolerance_px: float = typer.Option(10.0, min=0.001, help="Center matching distance in pixels"),
    stride: int = typer.Option(1, min=1, help="Use the same frame stride as the detector"),
    conf: float = typer.Option(0.0, min=0, max=1, help="Filter saved predictions by confidence"),
) -> None:
    """Score detections against Meschke ball centers; no event oracle or model needed."""
    import csv
    import hashlib

    from juggletrack.data.meschke_import import CITATION, load_meschke_trajectories
    from juggletrack.eval.detection_metrics import evaluate_ball_centers
    from juggletrack.pipeline.offline import load_detections_jsonl
    from juggletrack.video.reader import VideoReader

    try:
        _check_report_output(out, [video, detections, centers_csv])
        with VideoReader(video) as reader:
            info = reader.info
        with centers_csv.open(newline="") as stream:
            rows = csv.reader(stream)
            next(rows, None)
            n_rows = sum(bool(row) for row in rows)
        if abs(n_rows - info.frame_count) > 2:
            raise ValueError("ground-truth row count and video frame count differ by more than 2")
        frame_count = min(n_rows, info.frame_count)
        targets = load_meschke_trajectories(
            centers_csv, fps=info.fps, width=info.width, height=info.height,
        )
        dets = load_detections_jsonl(detections)
        if any(not 0 <= d.frame_idx < info.frame_count for d in dets):
            raise ValueError("prediction frame index is outside the video frame range")
        report = evaluate_ball_centers(
            [d for d in dets if d.frame_idx < frame_count],
            [d for trajectory in targets for d in trajectory if d.frame_idx < frame_count],
            width=info.width, height=info.height, frame_count=frame_count,
            tolerance_px=tolerance_px, stride=stride, min_conf=conf,
        )
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    report.update(video=str(video), citation=CITATION,
                  frames_trimmed=abs(n_rows - info.frame_count))
    for name, path in (("detections", detections), ("centers", centers_csv)):
        with path.open("rb") as stream:
            report[f"{name}_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False))
    precision = f"{report['precision']:.1%}" if report["precision"] is not None else "n/a"
    recall = f"{report['recall']:.1%}" if report["recall"] is not None else "n/a"
    typer.echo(f"center precision {precision}, recall {recall}; "
               f"duplicate candidates {report['duplicate_fp']}, "
               f"other false positives {report['background_fp']} -> {out}")


@app.command("drop-warning-eval")
def drop_warning_eval(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    timeline: Path = typer.Argument(..., exists=True, dir_okay=False, help="Saved live drop timeline"),
    detections: Path = typer.Argument(..., exists=True, dir_okay=False, help="Detection stream used in replay"),
    review: Path = typer.Argument(..., exists=True, dir_okay=False, help="Source-bound reviewed trial JSON"),
    out: Path = typer.Option(..., help="New JSON report path"),
    parent_detections: Path | None = typer.Option(
        None, exists=True, dir_okay=False,
        help="Score an assisted replay and list edits relative to this bound raw stream."),
    show_issues: bool = typer.Option(False, "--show-issues",
        help="List native issue frames, timing relative to loss onset, marked-ball fits and unreviewed frames."),
) -> None:
    """Measure when a recorded drop signal first appeared in each reviewed trial."""
    import hashlib

    from juggletrack.data.drop_interval_timeline import validate_timeline_binding
    from juggletrack.data.review import _source_frame_pts
    from juggletrack.data.warning_review import strict_json_object
    from juggletrack.eval.drop_warning import score_warning_trials
    from juggletrack.pipeline.source_binding import sha256_file

    try:
        inputs = [video, timeline, detections, review]
        if parent_detections is not None:
            inputs.extend([parent_detections, parent_detections.with_name("analysis.json")])
        _check_report_output(out, inputs)
        source_hash = sha256_file(video)
        stream_hash = sha256_file(detections)
        timeline_bytes = timeline.read_bytes()
        review_bytes = review.read_bytes()
        recorded = strict_json_object(timeline_bytes, label="live timeline")
        labels = strict_json_object(review_bytes, label="review")
        if parent_detections is None:
            validate_timeline_binding(recorded, source_hash, stream_hash, require_all_file_clocks=True)
        if (type(labels.get("schema_version")) is not int
                or labels["schema_version"] != 1 or labels.get("source_sha256") != source_hash):
            raise ValueError("review must use schema_version 1 and match the supplied video SHA-256")
        if labels.get("review_method") not in ("human", "model_assisted"):
            raise ValueError("review_method must be human or model_assisted")
        pts = _source_frame_pts(video)
        source_size = None
        if (isinstance(labels.get("trials"), list)
                and any(isinstance(t, dict) and "source_marks" in t for t in labels["trials"])):
            from juggletrack.video.reader import VideoReader

            with VideoReader(video) as reader:
                # Decode the source rather than trusting review-provided dimensions.
                decoded = next(reader.frames(), None)
                if decoded is None:
                    raise ValueError("source marks require a decodable source frame")
                image = decoded[2]
                source_size = (image.shape[1], image.shape[0])
        if parent_detections is None:
            result = score_warning_trials(recorded, pts, labels.get("trials"), source_size=source_size)
        else:
            from juggletrack.eval.assisted_warning import score_assisted_warning

            result = score_assisted_warning(
                video, parent_detections, detections, recorded, pts, labels.get("trials"),
                source_hash=source_hash, stream_hash=stream_hash, source_size=source_size,
            )
        if sha256_file(video) != source_hash:
            raise ValueError("video changed while reading source timestamps")
        result.update(source_sha256=source_hash, detections_sha256=stream_hash,
                      timeline_sha256=hashlib.sha256(timeline_bytes).hexdigest(),
                      review_sha256=hashlib.sha256(review_bytes).hexdigest(),
                      review_method=labels["review_method"], source_pts_offset_s=pts[0])
        with _atomic_report(out, overwrite=False) as temporary:
            temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if parent_detections is not None:
        changes = result["assisted_comparison"]["changed_frames"]
        reordered = sum(change["order_only"] for change in changes)
        typer.echo(f"Reviewer-assisted replay. Detection content changed on "
                   f"{len(changes) - reordered} frame(s). Only the order changed on "
                   f"{reordered} frame(s). Exclude from automatic accuracy results.")
    typer.echo(f"Scored {len(result['trials'])} reviewed trials. Report saved to {out}")
    for kind, label in (("loss", "loss"), ("no_loss", "no-loss")):
        marked = [t["provisional_source_evidence"] for t in result["trials"]
                  if t["kind"] == kind and "provisional_source_evidence" in t]
        if marked:
            scorable = [e for e in marked if e["status"] == "scorable"]
            counts = {status: sum(e["status_counts"][status] for e in scorable)
                      for status in ("compatible", "contradictory", "inconclusive")}
            typer.echo(
                f"Marked {label} geometry: {len(scorable)} scorable trial(s), "
                f"{len(marked)-len(scorable)} unscorable trial(s). "
                f"Recorded starts in scorable trials: {counts['compatible']} compatible, "
                f"{counts['contradictory']} contradictory, {counts['inconclusive']} inconclusive."
            )
    if show_issues:
        _show_warning_issues(result)


def _show_warning_issues(report: dict) -> None:
    ranges = ", ".join(f"{first}–{last}" for first, last in report["unreviewed_frame_ranges"])
    typer.echo(f"Unreviewed source frames (excluded): {ranges or 'none'}")
    for trial in report["trials"]:
        kind = "no loss" if trial["kind"] == "no_loss" else "loss"
        typer.echo(f"Trial {json.dumps(trial['id'])}, {kind}, "
                   f"source frames {trial['first_frame']}–{trial['last_frame']}")
        for name, label in (("provisional_episode_starts", "Provisional diagnostic"),
                            ("live_counter_confirmations", "Live counter")):
            signal = trial["signals"][name]
            if signal["issues"] is None:
                typer.echo(f"  {label}: unscorable ({signal['reason'].replace('_', ' ')})")
            elif not signal["issues"]:
                typer.echo(f"  {label}: 0 recorded issues")
            else:
                for issue in signal["issues"]:
                    episode = f", episode {issue['episode_id']}" if "episode_id" in issue else ""
                    timing = ""
                    if "timing_category" in issue:
                        low, high = issue["issue_minus_onset_interval_s"]
                        category = issue["timing_category"]
                        if category == "on_bracket":
                            category = "within onset bracket"
                        timing = f" — {category} (issue minus onset {low:+.6f} to {high:+.6f} s)"
                    typer.echo(f"  {label}: issued at frame {issue['frame_idx']}{episode} "
                               f"({issue['issue_t']:.6f} s elapsed, "
                               f"estimated event {issue['estimated_event_t']:.6f} s elapsed){timing}")
        evidence = trial.get("provisional_source_evidence")
        if evidence and evidence["status"] == "scorable":
            for start in evidence["starts"]:
                typer.echo(f"  Diagnostic episode {start['episode_id']} at frame "
                           f"{start['issue_frame_idx']}: {start['status']} with the marked ball "
                           f"({start['supported_mark_count']}/{len(start['marks'])} marks "
                           f"in fitted support)")


@app.command()
def drop_audit(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    analysis_or_timeline: Path = typer.Argument(..., exists=True, dir_okay=False,
                                                help="Analysis JSON or bound live timeline"),
    detections: Path = typer.Argument(..., exists=True, dir_okay=False),
    drop_index: int | None = typer.Option(None, min=0, help="Zero-based recorded drop index"),
    provisional_episode: int | None = typer.Option(None, min=1, help="Live timeline episode ID"),
    interval: bool = typer.Option(False, help="Review a bound analysis interval without selecting an event"),
    live_timeline: Path | None = typer.Option(None, exists=True, dir_okay=False,
                                            help="Optional bound live evidence for --interval"),
    frames: tuple[int, int] = typer.Option(..., help="Inclusive native frame range: FIRST LAST"),
    out: Path = typer.Option(..., help="New directory for original PNGs, overlays and hashes"),
    max_frames: int = typer.Option(120, min=1, help="Maximum exported native frames"),
) -> None:
    """Audit a drop, provisional episode, or event-independent source interval."""
    from juggletrack.data.drop_audit import export_drop_audit

    analysis = analysis_or_timeline if provisional_episode is None else None
    try:
        result = export_drop_audit(video, analysis, detections, out,
                                   drop_index=drop_index, frames=frames, interval=interval,
                                   live_timeline=live_timeline,
                                   provisional_timeline=(analysis_or_timeline
                                                         if provisional_episode is not None else None),
                                   provisional_episode=provisional_episode,
                                   max_frames=max_frames)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    target = ("source interval" if interval else
              f"provisional episode {provisional_episode}" if provisional_episode is not None
              else f"recorded drop {drop_index}")
    typer.echo(f"{len(result['frames'])} native frames for {target} -> "
               f"{out / 'index.html'}")


@app.command()
def reconcile_prefix(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    detections: Path = typer.Option(..., exists=True, dir_okay=False, help="Primary detector JSONL"),
    proposals: Path = typer.Option(..., exists=True, dir_okay=False, help="Supplemental color positions JSONL"),
    out: Path = typer.Option(..., help="Write the offline catch report as JSON"),
    review: Path | None = typer.Option(None, exists=True, dir_okay=False,
        help="Reviewed outcomes from this report's prefix_review block"),
    baseline_session: Path | None = typer.Option(None, exists=True, dir_okay=False,
        help="Preserve this content-bound persistent live-session catch ledger"),
) -> None:
    """Review early catch candidates while preserving primary confirmations."""
    from juggletrack.data.review import _source_frame_pts
    from juggletrack.pipeline.anchored_prefix import _propose_anchored_prefix
    from juggletrack.pipeline.prefix_review import PrefixReview, apply_prefix_review
    from juggletrack.pipeline.source_binding import sha256_file

    primary_info, proposal_info = {}, {}
    try:
        protected = [video, detections, proposals, detections.with_name("analysis.json"),
                     proposals.with_name("analysis.json")]
        if baseline_session is not None:
            protected.append(baseline_session)
        if review is not None:
            protected.append(review)
        _check_report_output(out, protected)
        source_hash = sha256_file(video)
        pts = _source_frame_pts(video)
        primary = _load_replay(detections, video, validate_frames=False, provenance=primary_info)
        extra = _load_replay(proposals, video, validate_frames=False,
                             provenance=proposal_info, param_hint="--proposals")
        frames = [(i, t - pts[0]) for i, t in enumerate(pts)]
        report = _propose_anchored_prefix(primary, extra, frames)
        if baseline_session is not None:
            from juggletrack.pipeline.prefix_baseline import apply_baseline_session

            report = apply_baseline_session(report, baseline_session, source_sha256=source_hash,
                detections_sha256=primary_info['detections_sha256'], source_pts=pts)
        if sha256_file(video) != source_hash:
            raise ValueError("source video changed during replay")
        report["inputs"] = dict(source_sha256=source_hash, frames=len(pts), first_source_pts_s=pts[0],
                                primary=primary_info, proposals=proposal_info)
        hashes = {"video": source_hash, "primary": primary_info["detections_sha256"],
                  "proposals": proposal_info["detections_sha256"]}
        if baseline_session is not None:
            hashes["baseline_session"] = report["baseline_session"]["sha256"]
        decisions = PrefixReview.model_validate_json(review.read_bytes()) if review is not None else None
        report = apply_prefix_review(report, hashes, decisions)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Saved {report['catches_total']} confirmed catches to {out}. "
               f"Source review credited {report['supplemental_catches_total']} of "
               f"{len(report['prefix_candidates'])} early candidates.")


@app.command()
def prefix_review(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    report: Path = typer.Argument(..., exists=True, dir_okay=False,
                                  help="JSON report from reconcile-prefix"),
    out: Path = typer.Option(..., help="New private offline review directory"),
    before: float = typer.Option(.8, min=0),
    after: float = typer.Option(.7, min=0),
    max_frames: int = typer.Option(120, min=1, help="Per-candidate cap; never subsample"),
    parent_video: Path | None = typer.Option(None, exists=True, dir_okay=False,
        help="Full-rate parent source for verified sampled video"),
    sample_receipt: Path | None = typer.Option(None, exists=True, dir_okay=False,
        help="Sampler receipt; requires --parent-video"),
) -> None:
    """Review original prefix context and save/load explicit candidate decisions."""
    from juggletrack.data.prefix_gallery import export_prefix_review

    try:
        result = export_prefix_review(video, report, out, before=before, after=after,
                                      max_frames=max_frames, parent_video=parent_video,
                                      sample_receipt=sample_receipt)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{len(result['candidates'])} prefix candidates -> {out / 'index.html'}. "
               "Save decisions JSON for reconcile-prefix --review.")


@app.command()
def live_catch_review(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    ledger: Path = typer.Argument(..., exists=True, dir_okay=False,
                                  help="live_session.json saved with live --catch-events"),
    catch_index: int | None = typer.Option(None, min=1, help="One-based catch confirmation index"),
    after_frame: int | None = typer.Option(
        None, min=0, help="Find the first estimated contact after this native source frame",
    ),
    around: str = typer.Option("contact", help="Window around contact or actual issue source frame"),
    before: float = typer.Option(.3, min=0),
    after: float = typer.Option(.5, min=0),
    out: Path = typer.Option(..., help="New private native-frame review directory"),
    max_frames: int = typer.Option(120, min=1, help="Reject larger windows; never subsample"),
) -> None:
    """Inspect one issued live catch with its exact fit, source clock and native pixels."""
    from juggletrack.data.live_catch_review import export_live_catch_review

    try:
        result = export_live_catch_review(video, ledger, out, catch_index=catch_index,
                                          after_frame=after_frame,
                                          around=around, before=before, after=after,
                                          max_frames=max_frames)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    lookup = result.get("after_frame_lookup")
    if lookup:
        if lookup["status"] == "tied_earliest_estimate":
            indices = ", ".join(str(i) for i in lookup["tied_confirmation_indices"])
            typer.echo(f"Confirmations {indices} share the earliest contact estimate after frame "
                       f"{after_frame}. Inspect each with --catch-index.")
        elif lookup["status"] == "no_eligible_confirmation":
            typer.echo(f"No qualifying live confirmation after frame {after_frame}. "
                       f"Replay processed through {lookup['processed_source_end_t']:.6f} s.")
        else:
            typer.echo(f"First eligible contact estimate after frame {after_frame} "
                       f"was {lookup['earliest_estimated_event_t']:.6f} s.")
    subject = (f"live catch {result['catch_index']}" if result['catch_index'] is not None
               else f"source frame {after_frame}")
    typer.echo(f"{len(result['frames'])} native frames for {subject} -> {out / 'index.html'}")


@app.command()
def warning_review(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    frames: tuple[int, int] = typer.Option(..., help="Inclusive native decoded indices FIRST LAST"),
    out: Path = typer.Option(..., help="New private directory for source-only trial review"),
    resume: Path | None = typer.Option(None, exists=True, dir_okay=False,
                                      help="Existing full-source reviewed trial JSON"),
    max_frames: int = typer.Option(120, min=1, help="Reject larger windows; never subsample"),
    review_method: str = typer.Option("human", help="human or model_assisted"),
) -> None:
    """Review physical loss/no-loss trials using consecutive unmodified source frames."""
    from juggletrack.data.warning_review import export_warning_review

    try:
        result = export_warning_review(video, out, frames=frames, resume=resume,
                                       max_frames=max_frames, review_method=review_method)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{len(result['frames'])} source frames exported -> {out / 'index.html'}")


@app.command()
def source_review(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., help="New private directory for HTML, native PNGs and manifest"),
    at: float | None = typer.Option(None, min=0, help="Session seconds from first source frame; no event required"),
    frames: tuple[int, int] | None = typer.Option(None, help="Inclusive decoded-frame range: FIRST LAST"),
    before: float | None = typer.Option(None, min=0, help="Seconds before target (inclusive; --at mode)"),
    after: float | None = typer.Option(None, min=0, help="Seconds after target (inclusive; --at mode)"),
    max_frames: int = typer.Option(120, min=1, help="Reject larger windows; never subsample"),
    seed_track: Path | None = typer.Option(None, help="Optional validated tracker JSON overlay"),
    pattern_intervals: bool = typer.Option(False, help="Review pattern intervals on source frames only"),
) -> None:
    """Inspect consecutive native source frames around a catch, missed catch or drop."""
    from juggletrack.data.review import export_source_review

    try:
        if at is None and frames is None:
            raise ValueError('choose --at seconds or --frames FIRST LAST')
        if frames is not None and (before is not None or after is not None):
            raise ValueError('--before/--after time windows cannot be combined with --frames')
        result = export_source_review(video, out, at=at, before=before, after=after,
                                      frames=frames, max_frames=max_frames, seed_track=seed_track,
                                      pattern_intervals=pattern_intervals)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    first, last = result['frames'][0], result['frames'][-1]
    typer.echo(f"{len(result['frames'])} source frames: "
               f"{first['frame_idx']} @ {first['t']:.6f}s through "
               f"{last['frame_idx']} @ {last['t']:.6f}s "
               f"(source PTS offset {result['source_pts_offset_s']:.6f}s) -> {out / 'index.html'}")


@app.command()
def streak_review(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., help="New private directory for native PNGs and offline reviewer"),
    frames: tuple[int, int] = typer.Option(..., help="Inclusive native decoded indices FIRST LAST"),
    use: str = typer.Option("training_candidate", help="training_candidate or holdout"),
    max_frames: int = typer.Option(120, min=1),
) -> None:
    """Annotate visible blur extent and uncertainty separately from center labels."""
    from juggletrack.data.streak_review import export_streak_review

    try:
        result = export_streak_review(video, out, frames=frames, use=use, max_frames=max_frames)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{len(result['frames'])} native source frames -> {out / 'index.html'}")


@app.command()
def streak_samples(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    labels: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., help="New directory for reviewed pixel regions and provenance"),
) -> None:
    """Export each marked ball, distractor or uncertain region from its original video."""
    from juggletrack.data.streak_review import export_streak_samples

    try:
        report = export_streak_samples(video, labels, out)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{len(report['samples'])} reviewed regions ({report['use']}) -> {out / 'manifest.json'}")


@app.command()
def review_centers(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., help="Checkpoint confirmed center reviews to this JSON file"),
    start_frame: int = typer.Option(0, min=0, help="First selected source frame"),
    stop_frame: int | None = typer.Option(None, min=1, help="Exclusive source-frame stop"),
    stride: int = typer.Option(30, min=1, help="Use 1 for a consecutive window"),
    max_frames: int = typer.Option(30, min=1, help="Cap selected frames before opening images"),
    method: str = typer.Option("human", help="human, model_assisted or synthetic provenance"),
) -> None:
    """Click raw ball centers; confirm complete or empty frames, skip uncertain work."""
    from juggletrack.data.review import collect_review

    try:
        result = collect_review(video, out, start=start_frame, stop=stop_frame,
                                stride=stride, max_frames=max_frames, review_method=method)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Confirmed {result['confirmed']}/{result['selected']} selected frames "
               f"({result['newly_saved']} newly saved); {result['pending']} pending -> {out}")


@app.command()
def correct_centers(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    review: Path = typer.Argument(..., exists=True, dir_okay=False),
    frame: int = typer.Option(..., min=0, help="Reviewed source frame index to correct"),
    out: Path = typer.Option(..., help="New JSON file for the corrected review"),
    method: str = typer.Option("human", help="Provenance must match the original review"),
) -> None:
    """Reopen one confirmed empty frame and save marked centers as a derived review."""
    from juggletrack.data.review import correct_reviewed_center_frame

    try:
        saved = correct_reviewed_center_frame(video, review, out, frame_idx=frame,
                                             review_method=method)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if saved:
        typer.echo(f"Corrected frame {frame} -> {out}")
    else:
        typer.echo(f"No correction saved for frame {frame}")


@app.command()
def reviewed_detection_eval(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    detections: Path = typer.Argument(..., exists=True, dir_okay=False),
    labels: Path = typer.Argument(..., exists=True, dir_okay=False),
    tolerance_px: float = typer.Option(..., min=0.001, help="Match radius in displayed pixels"),
    out: Path = typer.Option(..., help="Write the reviewed-frame report here"),
    conf: float = typer.Option(0.0, min=0, max=1, help="Filter saved predictions by confidence"),
) -> None:
    """Score ball centers and optional visible box extents on reviewed frames."""
    import hashlib

    from juggletrack.eval.benchmark import _implementation_sha256, _sha256
    from juggletrack.eval.reviewed_centers import (
        ReviewedCenters,
        evaluate_reviewed_centers,
        same_frame_time,
    )
    from juggletrack.video.reader import VideoReader

    try:
        inputs = [video, detections, labels]
        sidecar = detections.with_name("analysis.json")
        if sidecar.exists():
            inputs.append(sidecar)
        _check_report_output(out, inputs)
        label_bytes = labels.read_bytes()
        review = ReviewedCenters.model_validate_json(label_bytes)
        if _sha256(video) != review.source_sha256:
            raise ValueError("source video SHA-256 differs from the reviewed recording")
        provenance = {}
        dets = _load_replay(detections, video, provenance=provenance, param_hint="detections")
        remaining = {frame.frame_idx: frame.t for frame in review.frames}
        with VideoReader(video) as reader:
            if (reader.info.width, reader.info.height) != (review.width, review.height):
                raise ValueError("reviewed dimensions differ from the displayed video dimensions")
            for idx, t, _ in reader.frames():
                if idx in remaining:
                    if not same_frame_time(remaining.pop(idx), t):
                        raise ValueError(f"review timestamp differs from source at frame {idx}")
                    if not remaining:
                        break
        if remaining:
            raise ValueError(f"video ended before reviewed frame {min(remaining)}")
        report = evaluate_reviewed_centers(dets, review, tolerance_px=tolerance_px, min_conf=conf)
        report.update(
            labels_sha256=hashlib.sha256(label_bytes).hexdigest(),
            detections_sha256=provenance["detections_sha256"],
            detector_source_binding=provenance["detector_source_binding"],
            implementation_sha256=_implementation_sha256(),
        )
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    complete = report["exhaustive_frames"]
    partial = report["n_reviewed_frames"] - complete["n_frames"]
    if partial:
        typer.echo(f"Known centers matched {report['tp']}/{report['tp'] + report['fn']}. "
                   f"{report['n_unjudged_predictions']} unmatched predictions left unjudged "
                   f"on {partial} partially labeled frames.")
        if complete["n_frames"]:
            typer.echo(f"Extra predictions: {complete['fp']} across "
                       f"{complete['n_frames']} exhaustively labeled frame(s).")
        else:
            typer.echo("No exhaustively labeled frames to assess extra predictions.")
    elif "visible" in report["states"] or "box_localization" in report:
        typer.echo(f"Definite centers matched {report['tp']}/{report['tp'] + report['fn']}")
    if "box_localization" in report:
        boxes = report["box_localization"]
        typer.echo(f"Measured boxes with at least twice the labeled area "
                   f"{boxes['at_least_double_area']}/{boxes['with_predicted_extent']}")
    empty = report["confirmed_empty_frames"]
    if empty["n_frames"]:
        typer.echo(
            f"False detections on {empty['frames_with_predictions']}/{empty['n_frames']} "
            f"confirmed empty frames ({empty['false_positives']} total, "
            f"{empty['false_positives_per_frame']:.3g} per frame)."
        )
    else:
        typer.echo("No confirmed empty frames to assess false positives per frame.")
    airborne = report["states"]["airborne"]
    typer.echo(f"Airborne centers matched {airborne['matched']}/{airborne['n']} "
               f"on {report['n_reviewed_frames']} reviewed frames -> {out}")


@app.command()
def check_training_data(
    data_yaml: Path = typer.Argument(..., exists=True, dir_okay=False),
) -> None:
    """Check that a training list is audited, split by recording and has ball-free pictures."""
    from juggletrack.data import training_check

    problems = training_check.check_training_data(data_yaml)
    for problem in problems:
        typer.echo(f"- {problem}", err=True)
    if problems:
        raise typer.Exit(1)
    typer.echo("training data: OK")


@app.command()
def train(
    data_yaml: Path = typer.Argument(..., exists=True, dir_okay=False),
    model: str = typer.Option("yolo11n.pt", help="Base weights to fine-tune"),
    epochs: int = typer.Option(40, min=1),
    imgsz: int = typer.Option(640),
    device: str | None = typer.Option(None),
    project: Path = typer.Option(
        Path("runs/finetune"), help="Run directory parent, relative to the current directory",
    ),
    name: str = typer.Option(
        "juggletrack", help="Run name; an existing run gets a numbered suffix, never overwritten",
    ),
    skip_data_check: bool = typer.Option(
        False, "--skip-data-check", help="Train even if check-training-data finds problems",
    ),
) -> None:
    """Fine-tune the ball detector on an assembled dataset."""
    from juggletrack.train.finetune import train_detector

    if not skip_data_check:
        try:
            check_training_data(data_yaml)
        except typer.Exit:
            typer.echo(
                "Training did not start. See docs/training-data.md, or add --skip-data-check "
                "for a smoke test.", err=True,
            )
            raise
    best = train_detector(
        data_yaml, base_model=model, epochs=epochs, imgsz=imgsz,
        device=device, project=project, name=name,
    )
    typer.echo(f"best weights: {best}")


@app.command()
def export(
    weights: Path = typer.Argument(..., exists=True, dir_okay=False),
    imgsz: int = typer.Option(640),
    half: bool = typer.Option(True, "--half/--no-half"),
) -> None:
    """Export detector weights to CoreML (.mlpackage) for the Mac live path."""
    from juggletrack.train.export import export_coreml

    typer.echo(f"exported: {export_coreml(weights, imgsz=imgsz, half=half)}")


@app.command()
def live(
    ctx: typer.Context,
    source: str = typer.Argument("0", help="Webcam index (digits) or video file path"),
    model: str | None = typer.Option(
        None, help="Weights (default: env or local v3 model)",
    ),
    detections: Path | None = typer.Option(
        None, exists=True, dir_okay=False,
        help="Replay saved detections.jsonl (file sources only; no detector run)",
    ),
    conf: float = typer.Option(0.05, min=0, max=1),
    imgsz: int = typer.Option(640, min=32),
    device: str | None = typer.Option(None),
    display: bool = typer.Option(True, "--display/--no-display"),
    review_score: bool = typer.Option(
        False, "--review-score",
        help="Adjust practice totals and streaks after capture stops. Type the real length of a streak, "
             "press a to add a missed drop, Enter to finish.",
    ),
    check_floor_y: float | None = typer.Option(
        None, min=0, max=1,
        help="Experimental check for low saves and slips after a catch with colored balls. "
             "Enter the height of a resting ball's "
             "center on the floor as a fraction from the top.",
    ),
    check_framing: bool = typer.Option(
        False, "--check-framing", help="Experimental webcam warm-up. Z toggles detail, P replays up to two seconds. "
             "When shown, 3 and 6 choose 320 or 640 for detection. Space starts practice.",
    ),
    max_frames: int | None = typer.Option(None, min=1),
    out: Path | None = typer.Option(None, help="Directory to write live_session.json into. An earlier one is kept under a number"),
    record: bool = typer.Option(
        False, "--record",
        help="Save the video without drawings as raw.mp4 in --out, and the counter's time of each picture "
             "in frames.csv. No sound.",
    ),
    catch_events: bool = typer.Option(False, help="Save individual catch fits and confirmation frames in --out"),
    catch_matching: CatchMatching = typer.Option(
        CatchMatching.flight,
        help="How a catch that is fitted again is recognized. Flight compares landing time and "
             "place and the top of each flight. Time compares landing times only. "
             "Experimental carry matching adds a check for hand motion counted as another flight. "
             "Experimental paired matching checks short falls after contact and uses color "
             "to look for a missed final catch of a different ball when a run closes. "
             "Experimental shared matching suppresses repeat counts from overlapping fits. "
             "Persistent matching checks flight geometry and can retain recurring cascade catches.",
    ),
    pattern_motion: bool = typer.Option(False, "--pattern-motion",
        help="Show recent high and low screen directions during practice (experimental, requires display)."),
    preview_catches: bool = typer.Option(
        False, "--preview-catches",
        help="Show pending catches separately on the HUD. These estimates can disappear.",
    ),
    preview_color_catches: bool = typer.Option(False, "--preview-color-catches",
        help="Show tentative color catches before confirmation and save their outcomes in --out."),
    learn_colors_for: float | None = typer.Option(
        None, help="Experimental one-pass color enrollment from primary flight observations through this many source seconds.",
    ),
    color_calibration_imgsz: int | None = typer.Option(
        None, min=32, help="Separate YOLO input size for the color-learning prefix only.",
    ),
    color_calibration_detections: Path | None = typer.Option(
        None, exists=True, dir_okay=False,
        help="Source-bound saved detections for color calibration only; requires --learn-colors-for.",
    ),
    live_recovery_profile: list[Path] | None = typer.Option(
        None, "--live-recovery-profile", exists=True, dir_okay=False,
        help="Experimental separate causal color cohorts from enrolled profiles; delayed confirmation.",
    ),
    live_recovery_after: float | None = typer.Option(
        None, help="Begin supplemental pixels strictly after this live source-clock time; primary starts at zero.",
    ),
    drop_timeline: Path | None = typer.Option(
        None, help="Write opt-in drop confirmation timing JSON (estimated crossing vs surfaced frame)",
    ),
    provisional_drops: bool = typer.Option(
        False, help="Experimental expert timeline: provisional candidate lifecycle; requires --drop-timeline",
    ),
) -> None:
    """Track juggling live. Between runs, press s to subtract one catch from
    the last primary run and practice total, or - for the total alone.
    Press d to subtract a drop from the practice total. Press u to undo
    the latest edit. Automatic counts and events stay unchanged.
    """
    from juggletrack.pipeline.framing import drops_seen
    from juggletrack.pipeline.live import (
        PracticeScore,
        SessionStop,
        SetupCancelled,
        SourceOpenError,
        run_live,
    )
    from juggletrack.pipeline.realtime import RealtimeConfig

    # S4: str.isdigit() is true for various non-ASCII digit characters
    # (e.g. superscripts like '²', circled digits like '①', full-width
    # digits like '１'), some of which int() then rejects (ValueError) and
    # some of which int() silently converts (e.g. '３' -> 3) -- neither is
    # the intended "webcam index" parse for a CLI argument. Require ASCII
    # digits first so `source` only ever takes the int() branch for what a
    # user actually typed as an ordinary webcam index.
    src: int | str = int(source) if source.isascii() and source.isdigit() else source
    if pattern_motion and not display:
        raise typer.BadParameter("requires a display", param_hint="--pattern-motion")
    if review_score and not display:
        raise typer.BadParameter("requires a display", param_hint="--review-score")
    if check_framing and (not isinstance(src, int) or not display):
        raise typer.BadParameter("requires a webcam and display", param_hint="--check-framing")
    # S7: --detections replays a saved detections.jsonl keyed by frame_idx
    # against file-source frame timestamps (see FakeDetector); a webcam
    # index has no frames to replay against.
    if detections is not None and isinstance(src, int):
        raise typer.BadParameter("--detections requires a file source")
    from math import isfinite

    if preview_color_catches and not (live_recovery_profile or learn_colors_for is not None):
        raise typer.BadParameter("requires color enrollment or live recovery profiles",
                                 param_hint="--preview-color-catches")
    if learn_colors_for is not None:
        if not isfinite(learn_colors_for) or learn_colors_for <= 0:
            raise typer.BadParameter("must be finite and positive", param_hint="--learn-colors-for")
        if live_recovery_profile or live_recovery_after is not None:
            raise typer.BadParameter("cannot combine with explicit profiles or activation", param_hint="--learn-colors-for")
    if color_calibration_imgsz is not None or color_calibration_detections is not None:
        if learn_colors_for is None:
            raise typer.BadParameter("separate calibration requires --learn-colors-for")
        if color_calibration_imgsz is not None:
            if color_calibration_detections is not None or detections is not None:
                raise typer.BadParameter("calibration size cannot combine with saved detections")
            if color_calibration_imgsz == imgsz:
                raise typer.BadParameter("calibration size must differ from primary --imgsz")
        if color_calibration_detections is not None:
            if isinstance(src, int) or not _is_local_path(src):
                raise typer.BadParameter("calibration detections require a local file source")
            if detections is not None and color_calibration_detections.resolve() == detections.resolve():
                raise typer.BadParameter("calibration detections must differ from primary detections")
    if live_recovery_after is not None:
        if not isfinite(live_recovery_after) or live_recovery_after < 0:
            raise typer.BadParameter("must be finite and nonnegative", param_hint="--live-recovery-after")
        if not live_recovery_profile:
            raise typer.BadParameter("requires --live-recovery-profile", param_hint="--live-recovery-after")
    live_recovery_after = live_recovery_after or 0.
    local = isinstance(src, str) and _is_local_path(src)
    if detections is not None and local and not Path(src).exists():
        raise typer.BadParameter(f"file {src} does not exist", param_hint="source")
    if out is not None:
        _check_out_dir(out)
    if catch_events and out is None:
        raise typer.BadParameter("requires --out", param_hint="--catch-events")
    if record and out is None:
        raise typer.BadParameter("requires --out", param_hint="--record")
    if check_floor_y is not None and not 0 < check_floor_y < 1:
        raise typer.BadParameter("use a fraction strictly between 0 and 1", param_hint="--check-floor-y")
    if provisional_drops and drop_timeline is None:
        raise typer.BadParameter("requires --drop-timeline", param_hint="--provisional-drops")
    timeline = None
    selected_model = _resolve_model(model) if detections is None else None
    provenance = {}
    detector_info = None
    if drop_timeline is not None or out is not None:
        protected = ([Path(src)] if local else []) + list(live_recovery_profile or [])
        if color_calibration_detections is not None:
            protected += [color_calibration_detections, color_calibration_detections.with_name("analysis.json")]
        if detections is not None:
            protected += [detections, detections.with_name("analysis.json")]
        elif _is_local_path(selected_model):
            protected.append(Path(selected_model))
        try:
            if drop_timeline is not None:
                _check_report_output(drop_timeline, protected + (
                    [out / "live_session.json", *(path for path in out.glob("*") if _LIVE_FILE.fullmatch(path.name))]
                    if out is not None else []
                ))
                target = drop_timeline.resolve()
                # Also a name that is still free: an earlier file may get it during the session.
                if out is not None and _LIVE_FILE.fullmatch(target.name) and (
                        target.parent == out.resolve() or
                        (out.exists() and target.parent.exists() and target.parent.samefile(out))):
                    raise ValueError(f"report output must not overwrite a file of live: {drop_timeline}")
                if out is not None and (out.resolve().is_relative_to(drop_timeline.resolve()) or
                        (out / "live_session.json").resolve() in drop_timeline.resolve().parents):
                    raise ValueError("drop timeline and live session need distinct writable file paths")
                _check_out_dir(drop_timeline.parent)
            if out is not None:
                _check_report_output(out / "live_session.json", protected + (
                    [drop_timeline] if drop_timeline is not None else []
                ))
        except (ValueError, OSError) as exc:
            raise typer.BadParameter(str(exc), param_hint="--drop-timeline" if drop_timeline else "--out") from exc
    trace_catches = catch_events or learn_colors_for is not None or preview_color_catches
    if drop_timeline is not None or trace_catches:
        from juggletrack.pipeline.source_binding import sha256_file

        if local:
            if not Path(src).is_file():
                raise typer.BadParameter(f"file {src} does not exist", param_hint="source")
            provenance["source_sha256"] = sha256_file(src)
        if trace_catches and detections is None:
            detector_info = dict(model=selected_model, imgsz=imgsz, confidence=conf, device=device)
            if _is_local_path(selected_model) and Path(selected_model).is_file():
                detector_info["weights_sha256"] = sha256_file(selected_model)
    if drop_timeline is not None:
        from juggletrack.pipeline.drop_timeline import DropTimeline

        timeline = DropTimeline(source=src, provisional=provisional_drops)
    if detections is not None:
        from juggletrack.detect.fake import FakeDetector

        detector = FakeDetector(_load_replay(detections, src if local else None,
                                            provenance=provenance if timeline is not None or trace_catches else None))
    else:
        from juggletrack.detect.yolo import YOLODetector

        detector = YOLODetector(
            model_path=selected_model, conf=conf, imgsz=imgsz, device=device,
        )

    calibration_detector = None
    calibration_info = None
    if color_calibration_detections is not None:
        from juggletrack.detect.fake import FakeDetector

        calibration_info = {}
        calibration_detector = FakeDetector(_load_replay(
            color_calibration_detections, src, provenance=calibration_info))
        if calibration_info.get("detector_source_binding") != "verified_detector_source":
            raise typer.BadParameter("calibration replay requires verified detector source provenance",
                                     param_hint="--color-calibration-detections")
        calibration_info["mode"] = "saved_detection_replay_no_inference"
    elif color_calibration_imgsz is not None:
        calibration_detector = YOLODetector(
            model_path=selected_model, conf=conf, imgsz=color_calibration_imgsz, device=device)
        calibration_info = dict(detector_info or {}, imgsz=color_calibration_imgsz,
                                mode="separate_prefix_inference")

    profiles = []
    if live_recovery_profile:
        from juggletrack.detect.registered import BallProfile

        try:
            profiles = [BallProfile.model_validate_json(p.read_bytes()) for p in live_recovery_profile]
        except (ValueError, OSError) as exc:
            raise typer.BadParameter(str(exc), param_hint="--live-recovery-profile") from exc
    config = RealtimeConfig(catch_matching=catch_matching.value)
    confirmations: list[dict] = []
    enrollment: dict = {}
    support: dict = {}
    preview = None
    if preview_color_catches:
        from juggletrack.pipeline.color_preview import ColorCatchPreview

        preview = ColorCatchPreview(record=out is not None, config=config.analyze)
    practice = PracticeScore()
    stop = SessionStop()
    # Until the command ends, so that no signal interrupts the saving.
    ctx.with_resource(stop.on_signals())
    earlier: list[Path] = []
    own: list[Path] = []
    recording = None
    if record:
        from juggletrack.video.recording import LiveRecording

        def make_room() -> None:
            earlier.extend(_set_aside(out, protected))
            # Only now. Without a picture or without room, these are the earlier session's.
            own.extend((out / "raw.mp4", out / "frames.csv"))

        recording = ctx.with_resource(LiveRecording(out, before_first=make_room))
    try:
        final, fps = run_live(
            src, detector, config=config,
            display=display, max_frames=max_frames, practice=practice, stop=stop,
            **({"review_score": True} if review_score else {}),
            **({"check_floor_y": check_floor_y} if check_floor_y is not None else {}),
            **({"check_framing": True} if check_framing else {}),
            **({"preview_catches": True} if preview_catches else {}),
            **({"pattern_motion": True} if pattern_motion else {}),
            **({"recovery_profiles": profiles, "recovery_after": live_recovery_after} if profiles else {}),
            **({"learn_colors_for": learn_colors_for, "color_enrollment": enrollment,
                "calibration_detector": calibration_detector}
               if learn_colors_for is not None else {}),
            **({"drop_timeline": timeline} if timeline is not None else {}),
            **({"catch_events": confirmations} if catch_events else {}),
            **({"color_preview": preview} if preview is not None else {}),
            **({"color_support_evidence": support} if profiles or learn_colors_for is not None else {}),
            **({"recording": recording} if recording is not None else {}),
        )
    except SetupCancelled as exc:
        typer.echo(f"{exc}. No practice session saved.")
        raise typer.Exit(1) from exc
    except SourceOpenError as exc:
        if isinstance(src, int):
            message = f"{exc}; check the camera index and that this terminal may use the camera"
        elif local and not Path(src).exists():
            message = f"could not open source {src}: the file does not exist"
        else:
            message = f"could not open source {src}"
        raise typer.BadParameter(message, param_hint="source") from exc
    # A setup choice applies to every practice frame, including enrollment.
    practice_imgsz = detector.imgsz if check_framing else imgsz
    if detector_info is not None:
        detector_info["imgsz"] = practice_imgsz
    practice_runs = practice.primary_run_catches
    practice_total = practice.catch_total(final)
    # Lengths that the person entered can add more than the other corrections removed.
    change = practice_total - final.catches_total
    practice_drops = practice.drop_total(final)
    unsaved = None
    # Save before printing: the program that reads the output can be gone by now.
    try:
        if (timeline is not None or trace_catches) and local and sha256_file(src) != provenance["source_sha256"]:
            raise typer.BadParameter("source changed during the timeline recording", param_hint="source")
        if (detector_info and "weights_sha256" in detector_info
                and sha256_file(selected_model) != detector_info["weights_sha256"]):
            raise typer.BadParameter("weights changed during the catch recording", param_hint="--model")
        if timeline is not None:
            timeline.report.update(provenance)
            if practice_imgsz != imgsz:
                timeline.report["detector_imgsz"] = practice_imgsz
            with _atomic_report(drop_timeline) as temporary:
                temporary.write_text(json.dumps(timeline.report, indent=2) + "\n")
        if calibration_info is not None:
            enrollment["calibration_detector"] = calibration_info
        if out is not None:
            with _atomic_report(out / "live_session.json") as temporary:
                if (practice.primary_runs or practice.edited or practice_imgsz != imgsz
                        or check_floor_y is not None or practice.slowest_rate is not None
                        or catch_events or catch_matching != CatchMatching.time or profiles or learn_colors_for is not None):
                    report = final.model_dump()
                    if practice_imgsz != imgsz:
                        report["detector_imgsz"] = practice_imgsz
                    if check_floor_y is not None:
                        report["check_floor_y"] = check_floor_y
                    if practice.slowest_rate is not None:
                        report["pictures_per_second"] = dict(
                            mean=round(fps, 1), slowest_10_s=round(practice.slowest_rate, 1),
                        )
                    if practice.primary_runs:
                        report["primary_runs"] = dict(
                            schema_version=1, records=[r.model_dump() for r in practice.primary_runs],
                        )
                    if practice.edited:
                        report["practice"] = dict(catches_total=practice_total,
                                                  manually_removed=max(0, -change))
                        if change > 0:
                            report["practice"]["manually_added"] = change
                        if practice.has_drop_edits:
                            report["practice"]["drops_total"] = practice_drops
                        if practice.removed_drops:
                            report["practice"]["manually_removed_drops"] = practice.removed_drops
                        if practice.added_drops:
                            report["practice"]["manually_added_drops"] = practice.added_drops
                        if practice_runs:
                            report["practice"]["primary_run_catches"] = practice_runs
                        if practice.primary_run_entered:
                            report["practice"]["primary_run_entered"] = practice.primary_run_entered
                    if preview is not None:
                        report["color_catch_previews"] = dict(schema_version=1, source=src,
                            clock="live_source_relative_seconds", events=preview.records, **provenance)
                        if detector_info is not None:
                            report["color_catch_previews"]["detector"] = detector_info
                    if support:
                        report["attached_support"] = support
                    if learn_colors_for is not None:
                        report["color_enrollment"] = {**enrollment, **provenance}
                        if detector_info is not None:
                            report["color_enrollment"]["detector"] = detector_info
                        report["throws_and_runs_scope"] = "primary_detector_only"
                    if profiles:
                        report["live_recovery_profiles"] = [p.model_dump() for p in profiles]
                        report["live_recovery_after"] = live_recovery_after
                        report["live_recovery_clock"] = "live_source_relative_seconds"
                        report["throws_and_runs_scope"] = "primary_detector_only"
                    if catch_matching != CatchMatching.time:
                        report["catch_matching"] = catch_matching.value
                    if catch_events:
                        from juggletrack.pipeline.catch_timing import summarize_catch_timing

                        report["catch_events"] = dict(schema_version=1, source=src,
                            config=config.model_dump(), confirmations=confirmations,
                            confirmation_timing=summarize_catch_timing(confirmations), **provenance)
                        if learn_colors_for is not None:
                            report["catch_events"]["color_enrollment"] = enrollment
                        if profiles:
                            report["catch_events"]["live_recovery_after"] = live_recovery_after
                            report["catch_events"]["live_recovery_clock"] = "live_source_relative_seconds"
                        if detector_info is not None:
                            report["catch_events"]["detector"] = detector_info
                    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                else:
                    temporary.write_text(final.model_dump_json(indent=2))
                # A practice session cannot be repeated, so never replace one.
                earlier += _set_aside(out, protected + own)
    except OSError as exc:
        unsaved = exc.strerror or str(exc)
    finally:
        _print_streaks(practice)
    if unsaved is not None:
        typer.echo(f"this session could not be saved: {unsaved}", err=True)
    elif out is not None:
        typer.echo(f"results in {out / 'live_session.json'}")
    if practice_imgsz != imgsz:
        typer.echo(f"Practice used --imgsz {practice_imgsz}. Use this setting to repeat it.")
    if recording is not None:
        recording.close()
        if recording.saved:
            typer.echo(f"video in {recording.video}")
        if recording.error is not None:
            typer.echo(f"{'the video ends early' if recording.saved else 'no video was saved'}: {recording.error}")
        elif recording.lost:
            typer.echo(f"the video lacks {recording.lost} of {recording.added} pictures, because the computer was too busy")
    if earlier:
        typer.echo(f"earlier session kept as {', '.join(map(str, earlier))}")
    typer.echo(
        f"{final.runs_completed} runs, {final.catches_total} catches, "
        f"{drops_seen(final.drops_total)} @ {fps:.0f} fps"
    )
    if practice.primary_runs:
        counts = [r.catches for r in practice.primary_runs]
        typer.echo(f"Primary runs: last {counts[practice.latest]} catches, best {max(counts)} catches")
        other = getattr(final, "primary_catches_total", final.catches_total) - sum(counts)
        if other:
            typer.echo(f"Other primary catches already in the total: {other}")
    if practice.has_drop_edits:
        edits = []
        if practice.added_drops:
            edits.append(f"{practice.added_drops} manually added")
        if practice.removed_drops:
            edits.append(f"{practice.removed_drops} manually removed")
        typer.echo(f"Practice drops: {practice_drops} ({', '.join(edits)})")
    if change:
        typer.echo(f"Practice total: {practice_total} catches "
                   f"({abs(change)} manually {'added' if change > 0 else 'removed'})")
    if practice_runs:
        typer.echo(f"Practice runs: last {practice_runs[practice.latest]} catches, best {max(practice_runs)} catches")
    stop.raise_error()
    if unsaved is not None:
        raise typer.Exit(1)



balls = typer.Typer(no_args_is_help=True, help="Review moving candidates for registered ball colors.")
app.add_typer(balls, name="balls")


def _pick_circle(image) -> tuple[int, int, int]:
    import sys

    import cv2

    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY")
                                                or os.environ.get("WAYLAND_DISPLAY")):
        raise ValueError("an interactive display is required for --pick; use --circle X Y R")
    h, w = image.shape[:2]
    scale = min(1.0, 1100/w, 750/h)
    preview = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))))
    title = "Box one whole ball, then press Enter"
    try:
        x, y, bw, bh = cv2.selectROI(title, preview, showCrosshair=True, fromCenter=False)
    finally:
        cv2.destroyWindow(title)
    if not bw or not bh:
        raise ValueError("ball selection cancelled")
    sx, sy = w / preview.shape[1], h / preview.shape[0]
    return round((x+bw/2)*sx), round((y+bh/2)*sy), round(min(bw*sx, bh*sy)/2)


@balls.command("enroll-palette")
def enroll_color_palette(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    selections: Path = typer.Option(..., exists=True, dir_okay=False,
                                    help="JSON list of chronological [frame,x,y,radius] circles"),
    before_s: float = typer.Option(..., "--before-s", "--before",
                                   help="Exclusive source-session timestamp for every selection"),
    note: str = typer.Option("Manual source circles; identity and visibility unverified.",
                             help="Describe the props, warmup and selection visibility"),
    out: Path = typer.Option(..., help="New directory for one/two profiles and enrollment receipt"),
) -> None:
    """Enroll one or two supported colors from at least three original source frames."""
    import hashlib
    import cv2

    from juggletrack.data.color_palette import enroll_palette, write_palette

    try:
        if out.exists():
            raise ValueError("palette output must be a new directory")
        payload = selections.read_bytes()
        profiles, receipt = enroll_palette(video, json.loads(payload), before_s=before_s, note=note)
        receipt["selections_file"] = str(selections.resolve())
        receipt["selections_file_sha256"] = hashlib.sha256(payload).hexdigest()
        write_palette(out, profiles, receipt)
    except (ValueError, OSError, cv2.error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Saved {len(profiles)} supported color profiles and source receipt -> {out}")


@balls.command("enroll-color")
def enroll_color_source(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    frame: int = typer.Option(..., min=0, help="Zero-based source frame"),
    circle: tuple[int, int, int] = typer.Option(..., help="Center X Y and full radius in source pixels"),
    before_s: float = typer.Option(..., help="Declared exclusive cutoff in native session seconds"),
    note: str = typer.Option(..., help="Describe the selected prop, visibility and pose"),
    sample_hue_width: bool = typer.Option(False, help="Estimate hue tolerance from this surface"),
    out: Path = typer.Option(..., help="New directory for profile.json and enrollment.json"),
) -> None:
    """Save a color profile with source hashes and a checked native-clock cutoff.

    The declared cutoff does not verify that a ball is fully exposed or that a
    run has not started. Review the original pose before reusing the profile.
    """
    import cv2

    from juggletrack.data.color_enrollment import enroll_color, write_enrollment

    try:
        if out.exists():
            raise ValueError("enrollment output must be a new directory")
        profile, receipt = enroll_color(video, frame=frame, circle=circle, before_s=before_s,
                                       note=note, sample_hue_width=sample_hue_width)
        write_enrollment(out, profile, receipt)
    except (ValueError, OSError, cv2.error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Saved source-bound profile and enrollment receipt -> {out}")


@balls.command("enroll-flights")
def enroll_flight_colors(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    detections: Path = typer.Option(..., exists=True, dir_okay=False),
    before: float = typer.Option(..., help="Inclusive source-session cutoff in seconds"),
    broaden: bool = typer.Option(False, "--broaden", help="Experimental sqrt(2) radius and .85 saturation allowance"),
    split_hues: bool = typer.Option(False, "--split-hues", help="Use shared one-or-two-mode palette grouping of prefix samples"),
    out: Path = typer.Option(..., help="New directory for profiles and source-bound enrollment receipt"),
) -> None:
    """Export experimental colors from witnessed prefix flights; may abstain."""
    import cv2

    from juggletrack.data.flight_enrollment import enroll_flights

    try:
        report = enroll_flights(video, detections, out, before=before, broaden=broaden,
                               split_hues=split_hues)
    except (OSError, ValueError, cv2.error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Saved {len(report['profiles'])} profiles to {out}; abstained={report['abstained']}")


@balls.command("register")
def register_color(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    frame: int = typer.Option(..., min=0, help="Zero-based frame showing the whole ball"),
    circle: tuple[int, int, int] | None = typer.Option(
        None, help="Center X Y and full radius in upright source pixels",
    ),
    pick: bool = typer.Option(False, "--pick", help="Drag a box around one ball on screen"),
    sample_hue_width: bool = typer.Option(
        False, "--sample-hue-width", help="Set hue tolerance from the sampled ball surface",
    ),
    out: Path = typer.Option(..., help="Write the reusable color profile JSON"),
) -> None:
    """Sample one uniformly colored ball at a known size."""
    import cv2

    from juggletrack.detect.registered import register_ball
    from juggletrack.video.reader import VideoReader

    if pick == bool(circle):
        raise typer.BadParameter("choose exactly one of --pick and --circle X Y R")
    try:
        _check_report_output(out, [video])
        with VideoReader(video) as reader:
            image = next((img for i, _, img in reader.frames() if i == frame), None)
        if image is None:
            raise ValueError(f"could not decode frame {frame}")
        profile = register_ball(
            image, *(_pick_circle(image) if pick else circle),
            sample_hue_width=sample_hue_width,
        )
        with _atomic_report(out) as path:
            path.write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, cv2.error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Saved ball profile to {out}")


@app.command("inspect-profile-flights")
def inspect_profile_flights(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    primary: Path = typer.Option(..., exists=True, file_okay=False, help="First analyze directory with saved detections"),
    alternate: Path = typer.Option(..., exists=True, file_okay=False, help="Second detector run on the same recording"),
    profile: Path = typer.Option(..., exists=True, dir_okay=False, help="Color and radius profile for the target prop"),
    out: Path = typer.Option(..., help="Write unresolved flight evidence as JSON"),
) -> None:
    """Find uncounted incoming flights for visual review of catches, carries and misses."""
    from juggletrack.eval.profile_catch_review import review_profile_catches

    try:
        inputs = [d / name for d in (primary, alternate) for name in ("analysis.json", "detections.jsonl")]
        _check_report_output(out, [video, profile, *inputs])
        report = review_profile_catches(video, primary, alternate, profile)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{report['candidate_count']} unresolved flights for source review -> {out}")


@app.command()
def review_failed_receptions(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    analysis: Path = typer.Argument(..., exists=True, dir_okay=False),
    windows: list[Path] = typer.Argument(..., exists=True, dir_okay=False,
        help="Pairs of gallery manifest and focal review of a known failed reception."),
    radius_px: float = typer.Option(..., help="Maximum incoming center error in native pixels"),
    out: Path = typer.Option(..., help="New reviewed catch ledger"),
) -> None:
    """Correct reported catches for reviewed failed landings on the same incoming ball."""
    from juggletrack.detect.seed_track import write_inspection
    from juggletrack.practice.failed_receptions import review_failed_receptions as build

    if len(windows) % 2:
        raise typer.BadParameter("supply a manifest and focal review for each failed reception")
    try:
        report = build(video, analysis, list(zip(windows[::2], windows[1::2])), radius_px=radius_px)
        write_inspection(out, report)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{report['automatic_catches']} automatic catches, "
               f"{report['reviewed_catches']} after source review -> {out}")


@app.command()
def review_live_failed_reception(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    ledger: Path = typer.Argument(..., exists=True, dir_okay=False),
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    labels: Path = typer.Argument(..., exists=True, dir_okay=False),
    catch_index: int = typer.Option(..., help="One-based confirmation order"),
    radius_px: float = typer.Option(..., help="Maximum incoming center error in native pixels"),
    out: Path = typer.Option(..., help="New source-review outcome; original ledger is preserved"),
) -> None:
    """Link one issued live catch to a reviewed same-prop escape without changing its ledger."""
    from juggletrack.detect.seed_track import write_inspection
    from juggletrack.practice.live_failed_reception import review_live_failed_reception as build

    try:
        report = build(video, ledger, manifest, labels,
                       catch_index=catch_index, radius_px=radius_px)
        write_inspection(out, report)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Confirmation {catch_index} linked to source-reviewed escape; "
               f"{report['original_confirmed_count']} original confirmations preserved -> {out}")


@app.command()
def review_live_failed_receptions(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    ledger: Path = typer.Argument(..., exists=True, dir_okay=False),
    windows: list[Path] = typer.Argument(..., exists=True, dir_okay=False,
        help="Pairs of gallery manifest and focal review for each failed reception."),
    radius_px: float = typer.Option(20., help="Maximum incoming center error in native pixels"),
    out: Path | None = typer.Option(None, help="New JSON report; omit to print JSON"),
) -> None:
    """Correct a recorded-live total using source-only failure reviews."""
    from juggletrack.detect.seed_track import write_inspection
    from juggletrack.practice.live_failed_reception import review_live_failed_receptions as build

    if len(windows) % 2:
        raise typer.BadParameter("supply a manifest and focal review for each failed reception")
    try:
        pairs = list(zip(windows[::2], windows[1::2]))
        report = build(video, ledger, pairs, radius_px=radius_px)
        if out is None:
            typer.echo(json.dumps(report, indent=2, allow_nan=False))
        else:
            write_inspection(out, report)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{report['original_confirmed_count']} original confirmations, "
               f"{report['reviewed_confirmed_count']} after source review "
               f"({len(report['removed_confirmation_indices'])} removed)"
               + (f" -> {out}" if out is not None else ""), err=out is None)


@app.command()
def review_drops(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    analysis: Path = typer.Argument(..., exists=True, dir_okay=False),
    retained: list[str] | None = typer.Option(None, help="Observed control. Repeat DROP_INDEX:FIRST_FRAME:LAST_FRAME."),
    confirmed: list[str] | None = typer.Option(None, help="Observed loss. Repeat DROP_INDEX:FIRST_FRAME:LAST_FRAME."),
    observed_loss: list[str] | None = typer.Option(None, help="Source-witnessed unreported loss. Repeat zero-based inclusive FIRST_FRAME:LAST_FRAME; first < last. Adds a source-only interval, no exact time or run owner."),
    assert_no_matching_drop: bool = typer.Option(False, help="Assert EACH observed loss has no matching existing automatic event, including unreviewed or retained events. Overlapping events/marks/additions are rejected; inspect all events first."),
    reviewer: str = typer.Option("unspecified", help="Who checked the source frames, e.g. human or model_assisted."),
    out: Path = typer.Option(..., help="Save the reviewed totals and run-end estimates as a separate JSON file."),
) -> None:
    """Review automatic drops or add visually witnessed unreported losses to a separate report.

    Observed losses require --reviewer human or model_assisted and
    --assert-no-matching-drop. Use --confirmed for matching automatic alarms.
    Disjoint frames alone do not prove distinct losses. Source-only additions
    never alter catches, automatic analysis or run attribution.
    """
    from juggletrack.practice.drop_review import review_drops as build_report

    try:
        _check_report_output(out, [video, analysis, analysis.parent / "detections.jsonl"])
        report = build_report(video, analysis, retained or [], confirmed or [], reviewer,
                              observed_loss or [], assert_no_matching_drop)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{report['automatic_drops']} automatic drops, {report['drops_after_review']} after review "
               f"({report['unreviewed_drops']} unreviewed, {report['observed_losses']} source-only), {report['counted_catches']} catches -> {out}")


@app.command("catch-review-page")
def catch_review_page(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    report: Path = typer.Argument(..., exists=True, dir_okay=False, help="Candidate reception report"),
    primary_analysis: Path = typer.Option(..., exists=True, dir_okay=False, help="Original primary analysis.json"),
    out: Path = typer.Option(..., help="New directory for the review page and source-frame previews"),
    before: float = typer.Option(.55, min=0, help="Seconds to include before each reported catch"),
    after: float = typer.Option(.45, min=0, help="Seconds to include after each reported catch"),
) -> None:
    """Inspect proposed additions, mark contact and export or reopen a reviewed count."""
    from juggletrack.practice.catch_review import export_catch_review

    try:
        manifest = export_catch_review(video, report, primary_analysis, out, before, after)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{len(manifest['candidates'])} candidate catches to review in {out / 'index.html'}")


@app.command("review-catch-differences")
def catch_difference_review(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    primary: Path = typer.Option(..., exists=True, file_okay=False, help="Accepted analyze output directory"),
    alternate: Path = typer.Option(..., exists=True, file_okay=False, help="Second analyze output for the same video"),
    out: Path = typer.Option(..., help="Write candidate catches and source-frame evidence as JSON"),
) -> None:
    """Review extra catches supported by two saved detector runs, for example at two resolutions."""
    from juggletrack.eval.catch_differences import review_catch_differences

    try:
        inputs = [d / name for d in (primary, alternate) for name in ("analysis.json", "detections.jsonl")]
        _check_report_output(out, [video, *inputs])
        report = review_catch_differences(video, primary, alternate)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{report['candidate_count']} additional catches for review -> {out}")


@balls.command("review-fitted-receptions")
def review_fitted_events(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    analysis: Path = typer.Option(..., exists=True, file_okay=False,
                                  help="Saved source-bound analyze output directory"),
    live_session: Path | None = typer.Option(None, exists=True, dir_okay=False,
        help="Annotate exact fitted geometry issued in a native replay ledger"),
    out: Path = typer.Option(..., help="Write uncounted observed flights for explicit source review"),
) -> None:
    """Queue uncounted fits for catch-review-page; automatic counts stay unchanged."""
    from juggletrack.eval.fitted_receptions import review_fitted_receptions

    try:
        _check_report_output(out, [video, analysis / "analysis.json", analysis / "detections.jsonl",
                                   *([live_session] if live_session is not None else [])])
        report = review_fitted_receptions(video, analysis, live_session)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{report['candidate_count']} uncounted flights for source review -> {out}")


@balls.command("review-receptions")
def review_template_events(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    gallery: list[Path] = typer.Option(..., exists=True, dir_okay=False),
    review: list[Path] = typer.Option(..., exists=True, dir_okay=False, help="Focal reviews in gallery order"),
    radius_px: float = typer.Option(..., help="Ball radius in native enrollment pixels"),
    profile: list[Path] = typer.Option(..., exists=True, dir_okay=False, help="Registered target ball colors"),
    accepted_analysis: Path = typer.Option(..., exists=True, dir_okay=False, help="Existing target analysis"),
    out: Path = typer.Option(..., help="Write additional candidate receptions and source observations"),
    enrollment_video: Path | None = typer.Option(None, exists=True, dir_okay=False),
) -> None:
    """Queue candidate receptions for review outside the existing runs."""
    import cv2

    from juggletrack.detect.template_receptions import review_template_receptions

    enrollment = enrollment_video or video
    try:
        _check_report_output(out, [video, enrollment, *gallery, *review, *profile, accepted_analysis])
        report = review_template_receptions(video, enrollment, gallery, review, radius_px, profile, accepted_analysis)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (ValueError, OSError, cv2.error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{report['candidate_count']} candidate receptions for review outside accepted runs -> {out}")


@balls.command("propose-temporal")
def propose_temporal(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., help="Write a NEW source-bound review JSON, not detector JSONL"),
    occupancy_context: bool = typer.Option(False, "--occupancy-context",
        help="Rank lightening and darkening regions by their contrast with the temporal background."),
    pair_fragments: bool = typer.Option(False, "--pair-fragments",
                                       help="Also rank nearby components that move together as offline seed proposals."),
) -> None:
    """Review unseeded temporal silhouettes; requires five future source frames."""
    import cv2

    from juggletrack.detect.temporal import temporal_report

    try:
        _check_report_output(out, [video])
        if out.exists():
            raise ValueError("temporal output must be a new file")
        if occupancy_context and pair_fragments:
            raise ValueError("choose one proposal recipe: --occupancy-context or --pair-fragments")
        report = temporal_report(video, occupancy_context=True) if occupancy_context else temporal_report(video)
        if pair_fragments:
            from juggletrack.data.motion_seed import add_motion_seeds

            add_motion_seeds(report)
        with _atomic_report(out, overwrite=False) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, cv2.error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Saved {report['candidate_count']} review-only temporal candidates -> {out}")


@balls.command("inspect-motion-seed")
def inspect_motion_seed(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    frame: int = typer.Option(..., min=0, help="Original frame containing the motion proposal"),
    rank: int = typer.Option(1, min=1, help="One-based rank among the chosen kind"),
    kind: str = typer.Option("pair", help="Proposal to inspect: pair, single, or occupancy (fixed-region contrast)"),
    max_frames: int = typer.Option(8, min=1, help="Maximum tracking frames including the seed"),
    preview_merged_seed: bool = typer.Option(False, "--preview-merged-seed",
                                            help="Also inspect an unconfirmed foreground path after a merged first step"),
    out: Path = typer.Option(..., help="New directory for original images and the offline inspection"),
) -> None:
    """Inspect a temporal seed and follow its bounding box on the original video."""
    import cv2

    from juggletrack.data.motion_seed import export_motion_seed

    try:
        report = export_motion_seed(video, frame=frame, kind=kind, rank=rank, max_frames=max_frames,
                                    preview_merged_seed=preview_merged_seed, out=out)
    except (OSError, ValueError, cv2.error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Frame {frame} {kind} #{rank} available at frame {report['available_frame']} "
               f"({report['lookahead_s']:.3f} s later). Open {out / 'index.html'}")


@balls.command("inspect-motion-paths")
def inspect_motion_paths(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    first_frame: int = typer.Option(..., min=5, help="First of five consecutive native source frames"),
    fixed_camera: bool = typer.Option(False, "--fixed-camera", help="Assume zero camera translation"),
    through: tuple[int, int] | None = typer.Option(
        None, help="Condition the search on a reviewed source FRAME and zero-based COMPONENT index"),
    out: Path = typer.Option(..., help="New directory for five-frame path comparison"),
) -> None:
    """Inspect competing ball trajectories over five source frames."""
    import cv2

    from juggletrack.data.motion_path_review import export_motion_paths

    try:
        report = export_motion_paths(video, out, first=first_frame, fixed_camera=fixed_camera, through=through)
    except (OSError, ValueError, cv2.error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    search = report["search"]
    typer.echo(f"{len(search['paths'])} paths ({search['status']}); available on frame "
               f"{report['available_frame']}. Open {out/'index.html'}")


@balls.command("propose-templates")
def propose_reviewed_templates(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    gallery: list[Path] = typer.Option(..., exists=True, dir_okay=False, help="One source gallery per flight"),
    review: list[Path] = typer.Option(..., exists=True, dir_okay=False, help="Focal reviews in gallery order"),
    radius_px: float = typer.Option(..., help="Ball radius in native enrollment pixels"),
    out: Path = typer.Option(..., help="Write experimental moving ball proposals as JSONL"),
    enrollment_video: Path | None = typer.Option(None, exists=True, dir_okay=False,
                                                 help="Video used for the galleries; defaults to target video"),
) -> None:
    """Find a familiar moving prop using reviewed airborne appearances."""
    import cv2

    from juggletrack.detect.review_templates import enroll_review_templates, template_proposals
    from juggletrack.pipeline.offline import save_detections_jsonl
    from juggletrack.video.reader import VideoReader

    enrollment = enrollment_video or video
    try:
        _check_report_output(out, [video, enrollment, *gallery, *review])
        bank, radius = enroll_review_templates(enrollment, gallery, review, radius_px)
        with VideoReader(video) as reader, _atomic_report(out) as path:
            save_detections_jsonl(template_proposals(reader.frames(), bank, radius), path)
            decoded = reader.decoded_span.frames
            if not decoded:
                raise ValueError("could not decode any target frames")
            _warn_if_short(video, decoded, reader.info.frame_count)
    except (OSError, ValueError, cv2.error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Saved proposals from {decoded} frames using {len(bank)} source appearances -> {out}")


@balls.command("propose")
def propose_colors(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    profile: list[Path] = typer.Option(
        ..., exists=True, dir_okay=False, help="Repeat for each ball color",
    ),
    out: Path = typer.Option(..., help="Write candidate detections as JSONL"),
    ballistic_apex: bool = typer.Option(
        False, help="Experimental: five-position color apex witness; camera and carry artifacts remain",
    ),
    separate_neighbors: bool = typer.Option(
        False, help="Experimental: follow a ball across a one-frame gap beside a similar color.",
    ),
    merge_overlapping_profiles: bool = typer.Option(
        False, help="Experimental: merge nearby proposals from overlapping hue profiles; may miss balls",
    ),
) -> None:
    """Export offline candidates for visual review with analyze --detections."""
    import cv2

    from juggletrack.detect.registered import BallProfile, registered_proposals
    from juggletrack.pipeline.offline import save_detections_jsonl
    from juggletrack.video.reader import VideoReader

    try:
        _check_report_output(out, [video, *profile])
        if separate_neighbors and (ballistic_apex or merge_overlapping_profiles):
            raise ValueError("--separate-neighbors cannot combine with other proposal modes")
        if ballistic_apex and merge_overlapping_profiles:
            raise ValueError("--ballistic-apex cannot combine with --merge-overlapping-profiles")
        profiles = []
        for source in profile:
            try:
                profiles.append(BallProfile.model_validate_json(source.read_bytes()))
            except ValueError as exc:
                raise ValueError(f"invalid ball profile {source}: {exc}") from exc
        with VideoReader(video) as reader, _atomic_report(out) as path:
            decoded = 0

            def frames():
                nonlocal decoded
                for row in reader.frames():
                    decoded += 1
                    yield row

            if ballistic_apex:
                from juggletrack.detect.ballistic_color import ballistic_color_proposals
                proposals = ballistic_color_proposals(frames(), profiles)
            else:
                proposals = registered_proposals(
                    frames(), profiles,
                    profile_merge_fraction=.75 if merge_overlapping_profiles else 0.,
                    separate_neighbors=separate_neighbors,
                )
            save_detections_jsonl(proposals, path)
            if not decoded:
                raise ValueError("could not decode any frames")
            _warn_if_short(video, decoded, reader.info.frame_count)
            empty = path.stat().st_size == 0
    except (OSError, ValueError, cv2.error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if empty:
        typer.echo("No moving candidates matched the registered profiles.")
    typer.echo(f"Saved candidates from {decoded} frames to {out}")


@app.command()
def reception_motion(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    review: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., help="Write paired positions and consecutive relative velocities"),
) -> None:
    """Measure one reviewed ball's position and motion relative to its receiving palm."""
    from juggletrack.eval.focal_track import reception_motion as measure

    try:
        _check_report_output(out, [manifest, review])
        report = measure(manifest, review)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{report['paired_frames']} of {len(report['frames'])} frames have both centers -> {out}")


@app.command()
def reception_benchmark(
    study_json: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., help="Write comparison to a NEW report file"),
) -> None:
    """Compare paired separation/down cues and an independent ball-only down cue."""
    from juggletrack.eval.reception_benchmark import reception_benchmark as measure

    try:
        report = measure(study_json, out=out)
        with _atomic_report(out, overwrite=False) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{len(report['cases'])} reviewed cases compared -> {out}")


@app.command()
def reception_separation(
    coordinates: Path = typer.Argument(..., exists=True, dir_okay=False,
        help="Coordinate JSON, or a paired source review when using --manifest"),
    out: Path = typer.Option(..., help="Write causal coordinate-only separation diagnostics"),
    manifest: Path | None = typer.Option(None, exists=True, dir_okay=False,
        help="Native frame gallery manifest for a paired source review"),
    ball_error_px: float | None = typer.Option(None, min=0, help="Reviewed ball's radial error bound in pixels"),
    palm_error_px: float | None = typer.Option(None, min=0, help="Reviewed palm's radial error bound in pixels"),
    from_closest_approach: bool = typer.Option(False, "--from-closest-approach",
        help="Use the nearest observed ball–palm separation 40–250 ms before each frame"),
) -> None:
    """Measure ball–palm separation with positional uncertainty."""
    from juggletrack.eval.reception_separation import export_separation, reviewed_separation

    try:
        _check_report_output(out, [coordinates] if manifest is None else [coordinates, manifest])
        if manifest is None:
            if ball_error_px is not None or palm_error_px is not None:
                raise ValueError("standalone coordinates specify error_px on each point")
            report = export_separation(coordinates, from_closest_approach=from_closest_approach)
        else:
            report = reviewed_separation(manifest, coordinates, ball_error_px=ball_error_px,
                                         palm_error_px=palm_error_px, from_closest_approach=from_closest_approach)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{len(report['frames'])} coordinate rows -> {out}")


@app.command()
def reception_intervals(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    review: Path = typer.Argument(..., exists=True, dir_okay=False),
    reported_catch_t: float | None = typer.Option(None, help="Matched catch time in session seconds, if reported"),
    out: Path = typer.Option(..., help="Write reviewed support and release interval measurements"),
) -> None:
    """Summarize reviewed ball/palm intervals without deciding retention or changing counts."""
    from juggletrack.eval.reception_intervals import reception_intervals as measure

    try:
        _check_report_output(out, [manifest, review])
        report = measure(manifest, review, reported_catch_t=reported_catch_t)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{len(report['spans'])} reviewed state intervals -> {out}")


@app.command()
def focal_proposal_eval(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    review: Path = typer.Argument(..., exists=True, dir_okay=False),
    detections: Path = typer.Argument(..., exists=True, dir_okay=False),
    radius_px: float = typer.Option(..., help="Match radius in native displayed source pixels"),
    conf: float = typer.Option(0.0, min=0, max=1, help="Minimum saved proposal confidence"),
    nearest: int = typer.Option(3, min=1, help="Nearest eligible proposals retained per scored frame"),
    compare: Path | None = typer.Option(None, exists=True, dir_okay=False,
        help="Compare a second saved detector stream on the same reviewed centers"),
    out: Path = typer.Option(..., help="Write focal raw detector coverage and pixel offsets to JSON"),
) -> None:
    """Check raw detector proposals near one reviewed ball, without track identities."""
    from juggletrack.eval.focal_track import compare_focal_proposals, score_focal_proposals

    try:
        streams = [detections] if compare is None else [detections, compare]
        inputs = [video, manifest, review, *streams]
        inputs.extend(p.with_name("analysis.json") for p in streams if p.with_name("analysis.json").exists())
        _check_report_output(out, inputs)
        report = score_focal_proposals(video, manifest, review, detections,
                                      radius_px=radius_px, min_conf=conf, nearest=nearest)
        if compare is not None:
            alternate = score_focal_proposals(video, manifest, review, compare,
                                              radius_px=radius_px, min_conf=conf, nearest=nearest)
            report["comparison"] = compare_focal_proposals(report, alternate)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    counts = report["counts"]
    typer.echo(f"Raw proposals cover {counts['matched']}/{counts['scored']} definite ball centers; "
               f"{counts['unmatched']} unmatched, {counts['unscored']} unscored. "
               f"Detector source {report['detector_source_binding']} -> {out}")
    if compare is not None:
        result = report["comparison"]
        typer.echo(f"Either stream covered {result['either_matched']}/{result['scored']} positions. "
                   f"Primary alone covered {len(result['frames']['primary_only'])}, "
                   f"comparison alone covered {len(result['frames']['alternate_only'])}.")


@app.command()
def synthetic_edge_pair(
    out: Path = typer.Option(..., help="New directory for two lossless clips and their instance masks"),
    edge: str = typer.Option("left", help="Image boundary: left, right, top or bottom"),
    seed: int = typer.Option(0, min=0, help="Shared background seed"),
    scenario: str = typer.Option("reversal", help="Pair to generate: reversal or disappearance"),
) -> None:
    """Generate paired clips for tracking a clipped ball or detecting a false continuation."""
    from juggletrack.data.edge_pair import generate_edge_pair

    try:
        report = generate_edge_pair(out, edge=edge, seed=seed, scenario=scenario)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Saved two clips with {report['shared_prefix_frames']} identical initial frames to {out}")


@app.command()
def synthetic_edge_eval(
    scene: Path = typer.Argument(..., exists=True, file_okay=False, help="One scene directory from synthetic-edge-pair"),
    inspection: Path = typer.Argument(..., exists=True, dir_okay=False, help="inspect-seed-track JSON"),
    out: Path = typer.Option(..., help="New JSON file for the per-frame identity scores"),
) -> None:
    """Score where a tracker's centers landed before, during and after a scripted exit."""
    from juggletrack.detect.seed_track import write_inspection
    from juggletrack.eval.synthetic_edges import score_edge_inspection

    try:
        report = score_edge_inspection(scene, inspection)
        write_inspection(out, report)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    totals = report["totals"]
    visible = totals["target"] + totals["visible_target_missed"]
    typer.echo(f"{totals['target']}/{visible} visible positions on target, "
               f"{totals['distractor']} centers on the other prop, "
               f"{totals['background']} on background -> {out}")


@app.command()
def synthetic_catch_eval(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False, help="Single synthetic scene manifest"),
    analysis: Path = typer.Argument(..., exists=True, dir_okay=False),
    tolerance_px: float = typer.Option(..., help="Maximum median flight error in native pixels"),
    min_frames: int = typer.Option(6, min=1, help="Minimum shared airborne source frames"),
    out: Path = typer.Option(..., help="Write per-report identity and signed clock errors to JSON"),
) -> None:
    """Score offline events or a live --catch-events ledger against the scripted flights."""
    from juggletrack.eval.synthetic_catches import score_synthetic_catches

    try:
        scene = manifest.parent
        _check_report_output(out, [manifest, analysis, scene / "scene.mp4",
                                   scene / "annotations.json", scene / "detections.jsonl"])
        report = score_synthetic_catches(manifest, analysis, tolerance_px=tolerance_px, min_frames=min_frames)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{report['counts']['catch']}/{report['expected_receptions']} scripted receptions matched "
               f"from {report['reported']} reported catches -> {out}")


@app.command()
def focal_arc_eval(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    review: Path = typer.Argument(..., exists=True, dir_okay=False),
    analysis: Path = typer.Argument(..., exists=True, dir_okay=False),
    max_median_error_px: float = typer.Option(..., help="Maximum median native pixel error"),
    min_frames: int = typer.Option(3, min=1, help="Minimum overlapping definite airborne marks"),
    contact_frames: tuple[int, int] | None = typer.Option(
        None, help="Inclusive decoded contact frame pair, both in the gallery"),
    out: Path = typer.Option(..., help="Write fitted-arc evidence and catch timing to JSON"),
) -> None:
    """Evaluate fitted arc identity against one source-reviewed airborne ball."""
    from juggletrack.eval.focal_arc import score_focal_arcs

    try:
        _check_report_output(out, [manifest, review, analysis])
        report = score_focal_arcs(
            manifest, review, analysis, min_frames=min_frames,
            max_median_error_px=max_median_error_px, contact_frames=contact_frames)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Focal arc {report['status']}: {report['candidate_arc_ids']}; "
               f"analysis source {report['analysis_source_binding']} -> {out}")


@app.command('seed-track-eval')
def seed_track_eval(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False, help="Source gallery manifest"),
    review: Path = typer.Argument(..., exists=True, dir_okay=False, help="Focal ball review JSON"),
    inspection: Path = typer.Argument(..., exists=True, dir_okay=False, help="inspect-seed-track report"),
    radius_px: float = typer.Option(..., help="Maximum center error in native pixels"),
    compare: Path | None = typer.Option(None, exists=True, dir_okay=False,
                                       help="Second inspection starting on the same source frame"),
    out: Path = typer.Option(..., help="New JSON file for the per-frame score"),
) -> None:
    """Compare observed track centers with reviewed ball positions on the original frames."""
    from juggletrack.detect.seed_track import write_inspection
    from juggletrack.eval.seed_inspections import score_seed_inspections

    try:
        report = score_seed_inspections(manifest, review, inspection, radius_px=radius_px, compare=compare)
        write_inspection(out, report)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    for name, counts in report['totals'].items():
        typer.echo(f"{name}: {counts['matched']}/{sum(counts.values())} centers within radius, "
                   f"{counts['outside_radius']} outside, {counts['missing']} missing")


@app.command()
def bind_prop_mask(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    mask: Path = typer.Argument(..., exists=True, dir_okay=False, help="Native binary PNG (0 or 255)"),
    frame: int = typer.Option(..., min=0, help="Decoded source frame used to generate the mask"),
    focal_id: str = typer.Option(..., help="Identity followed by the mask producer"),
    method: str = typer.Option(..., help="Name of segmentation method"),
    inputs: str = typer.Option(..., help="Inputs used, including reviewed boxes or corrections"),
    out: Path = typer.Option(..., help="New portable JSON with the exact prediction pixels"),
) -> None:
    """Bind a producer-supplied binary mask to a native source-review frame."""
    from juggletrack.detect.seed_track import write_inspection
    from juggletrack.eval.prop_masks import bind_prop_mask as bind

    try:
        result = bind(manifest, mask, frame_idx=frame, focal_id=focal_id, method=method, inputs=inputs)
        write_inspection(out, result)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Saved mask for frame {frame} -> {out}")


@app.command()
def prop_mask_eval(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    review: Path = typer.Argument(..., exists=True, dir_okay=False, help="Saved pixel-region review"),
    prediction: Path = typer.Argument(..., exists=True, dir_okay=False, help="Bound prediction JSON"),
    compare: Path | None = typer.Option(None, exists=True, dir_okay=False, help="Second bound prediction"),
    video: Path | None = typer.Option(None, exists=True, dir_okay=False,
        help="Verify the reviewed frame pixels and PTS by decoding the original video from the start"),
    out: Path = typer.Option(..., help="New JSON with per-label pixel counts"),
) -> None:
    """Measure target coverage and hand or background contamination on one reviewed frame."""
    from juggletrack.detect.seed_track import write_inspection
    from juggletrack.eval.prop_masks import score_prop_masks

    try:
        report = score_prop_masks(manifest, review, prediction, compare=compare, video=video)
        write_inspection(out, report)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Scored {len(report['predictions'])} masks on frame {report['frame_idx']} -> {out}")


@app.command()
def prop_flow_eval(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    first_review: Path = typer.Argument(..., exists=True, dir_okay=False, help="Pixel review on the starting frame"),
    next_review: Path = typer.Argument(..., exists=True, dir_okay=False, help="Independent pixel review on the next frame"),
    video: Path | None = typer.Option(None, exists=True, dir_okay=False,
        help="Verify the reviewed frame pixels and PTS by decoding the original video from the start"),
    out: Path = typer.Option(..., help="New JSON report or standalone .html view with both native frames"),
) -> None:
    """Compare optical flow with stationary positions on the reviewed ball and hand."""
    from juggletrack.detect.seed_track import write_inspection
    from juggletrack.eval.prop_flow import score_prop_flow

    try:
        report = score_prop_flow(manifest, first_review, next_review, video=video)
        if out.suffix.lower() in {".htm", ".html"}:
            from juggletrack.data.prop_flow_view import write_prop_flow_view

            write_prop_flow_view(out, manifest, report)
        else:
            write_inspection(out, report)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    for name, score in report["classes"].items():
        typer.echo(f"{name}: {score['sampled']} features, {score['accepted']} accepted, "
                   f"{score['same_label_endpoints']} on marked {name} pixels")


@app.command('seed-chain-eval')
def seed_chain_eval(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False, help="Original source gallery manifest"),
    review: Path = typer.Argument(..., exists=True, dir_okay=False, help="Focal-ball reference labels"),
    tracks: list[Path] = typer.Argument(..., exists=True, dir_okay=False, help="Initial inspection, then restarts in time order"),
    radius_px: float = typer.Option(..., help="Maximum center error in native pixels"),
    motion_review: list[Path] | None = typer.Option(None, exists=True, dir_okay=False,
        help="Matching review.json for a selected motion candidate; repeat for each gallery"),
    declined_review: list[Path] | None = typer.Option(None, exists=True, dir_okay=False,
        help="Motion gallery inspected without a selection; repeat to include its guide inputs"),
    through_frame: int | None = typer.Option(None, min=0, help="Last scored native frame, inclusive"),
    out: Path = typer.Option(..., help="New JSON file for the audit"),
) -> None:
    """Measure tracking after reviewed restarts on the same frames as the initial inspection."""
    from juggletrack.detect.seed_track import write_inspection
    from juggletrack.eval.seed_chain import score_seed_chain

    try:
        result = score_seed_chain(manifest, review, tracks, radius_px=radius_px,
                                  motion_reviews=motion_review or [], declined_reviews=declined_review or [],
                                  through_frame=through_frame)
        write_inspection(out, result)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    for name, counts in result['totals'].items():
        typer.echo(f"{name}: {counts['matched']}/{sum(counts.values())} centers within radius, "
                   f"{counts['outside_radius']} outside, {counts['missing']} missing")
    typer.echo(f"{result['restarts']} restarts; {result['distinct_region_artifacts']} distinct region inputs")


@app.command()
def focal_track_eval(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False),
    review: Path = typer.Argument(..., exists=True, dir_okay=False),
    tracks: Path = typer.Argument(..., exists=True, dir_okay=False),
    radius_px: float = typer.Option(..., help="Maximum center distance in displayed source pixels"),
    seed_frame: int | None = typer.Option(None, min=0, help="Default: first definitely visible annotation"),
    out: Path = typer.Option(..., help="Write per-frame identity and center coverage to JSON"),
) -> None:
    """Follow one track ID from a marked ball and compare it with the later source frames."""
    from juggletrack.eval.focal_track import score_focal_track

    try:
        _check_report_output(out, [manifest, review, tracks])
        report = score_focal_track(manifest, review, tracks, radius_px=radius_px, seed_frame=seed_frame)
        with _atomic_report(out) as path:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    counts = report["counts"]
    candidate_counts = report["post_seed_candidate_counts"]
    typer.echo(
        f"Of {counts['post_seed_visible']} visible frames after the seed, "
        f"{candidate_counts['none']} had no track in range, {candidate_counts['one']} had one, "
        f"and {candidate_counts['multiple']} had multiple."
    )
    sensitivity = report["seed_sensitivity"]
    candidates = sensitivity["candidates"]
    if report["seed"]["status"] == "matched":
        qualifier = "Conditional nearest-seed primary: " if len(candidates) > 1 else ""
        if report["fixed_id_coverage"] is None:
            typer.echo(f"{qualifier}no subsequent definite visible frames; "
                       f"fixed-ID coverage unavailable -> {out}")
        else:
            typer.echo(f"{qualifier}{counts['matched']} fixed-ID matches in "
                       f"{counts['post_seed_visible']} subsequent visible frames -> {out}")
    else:
        typer.echo(f"Seed {report['seed']['status']}. Fixed-ID coverage unavailable -> {out}")
    if len(candidates) > 1:
        typer.echo(f"Seed identity ambiguous: {len(candidates)} IDs within the global "
                   f"{sensitivity['radius_px']:g}px radius; later matches do not choose an ID.")
        for candidate in candidates:
            c = candidate["counts"]
            typer.echo(f"  ID {candidate['track_id']}: seed distance {candidate['distance_px']:.3f}px; "
                       f"{c['matched']}/{sensitivity['post_seed_visible']} post-seed matches, "
                       f"{c['outside_radius']} outside, {c['missing']} missing")
        if sensitivity["coverage_min"] is None:
            typer.echo("Seed sensitivity coverage unavailable: no subsequent definite visible frames.")
        else:
            typer.echo(f"Seed sensitivity coverage range: {sensitivity['coverage_min']:.1%} "
                       f"to {sensitivity['coverage_max']:.1%}.")



@app.command()
def tracks(
    detections: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., "--out", dir_okay=False, help="New JSON output file"),
    method: str = typer.Option("motion", help="Association method: motion or nearest"),
    video: Path | None = typer.Option(None, exists=True, dir_okay=False,
        help="Record the source digest and check detection frame timestamps against this video"),
    max_gap_s: float = typer.Option(.2, min=0, help="Track retention gap in seconds"),
    max_distance: float = typer.Option(.08, min=0, help="Maximum normalized center distance"),
) -> None:
    """Export provisional detection identities for trajectory review."""
    from juggletrack.tracking.export import export_tracks

    if method not in ("motion", "nearest"):
        raise typer.BadParameter("must be motion or nearest", param_hint="--method")
    try:
        count = export_tracks(detections, out, method=method, max_gap_s=max_gap_s,
                              max_distance=max_distance, video=video)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Exported {count} observed points to {out}")


@app.command('inspect-catch-followthrough')
def inspect_catch_followthrough_command(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    analysis: Path = typer.Option(..., exists=True, dir_okay=False),
    detections: Path = typer.Option(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., help='New unresolved review-proposal JSON file'),
) -> None:
    """Inspect observed detector descent after counted flights; no event changes."""
    from juggletrack.detect.catch_followthrough import inspect_catch_followthrough
    from juggletrack.detect.seed_track import write_inspection

    if out.exists() or out.is_symlink():
        raise typer.BadParameter('output must be a new file', param_hint='--out')
    try:
        report = inspect_catch_followthrough(video, analysis, detections)
        write_inspection(out, report)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    coverage = report['coverage']
    typer.echo(f"Saved {coverage['proposals']} unresolved proposals; "
               f"{coverage['fit_supported']}/{coverage['counted_reports']} reports have "
               f"enough observed follow-through for this gate -> {out}")
    geometry = {
        'insufficient_overlap': 'too few overlapping positions',
        'outside_incoming_fit': 'backward path diverges from the incoming flight',
        'near_incoming_fit': 'backward positions lie near the incoming flight fit',
        'near_multiple_fits': 'backward path overlaps multiple fitted flights',
    }
    for proposal in report['proposals']:
        summary = proposal['reverse_summary']
        distance = summary['median_distance_px']
        detail = (f" ({distance:.1f} px median over {summary['overlapping_positions']} positions)"
                  if distance is not None else '')
        first, last = proposal['suggested_review_frames']
        typer.echo(f"Arc {proposal['arc_id']} · {geometry[summary['status']]}{detail}. "
                   f"Inspect source frames {first}–{last}.")


@app.command('summarize-foreground-reviews')
def summarize_foreground_reviews_command(
    report: Path = typer.Argument(..., exists=True, dir_okay=False,
        help='Exact inspection report used to build the source gallery.'),
    reviews: list[Path] = typer.Argument(..., exists=True, dir_okay=False,
        help='Foreground proposal judgments downloaded from that gallery.'),
    out: Path = typer.Option(..., help='New summary JSON file'),
) -> None:
    """Summarize verified proposal judgments by review method, recording disagreements."""
    from juggletrack.detect.seed_track import write_inspection
    from juggletrack.eval.foreground_reviews import summarize_foreground_reviews

    try:
        summary = summarize_foreground_reviews(report, reviews)
        write_inspection(out, summary)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Checked {summary['review_file_count']} review files against "
               f"{summary['total_proposals_in_report']} proposals -> {out}")


@app.command('summarize-foreground-cohort')
def summarize_foreground_cohort_command(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False,
        help='JSON manifest of inspection reports and their downloaded reviews.'),
    out: Path = typer.Option(..., help='New cohort summary JSON file'),
) -> None:
    """Find reviewed, conflicting and unreviewed foreground regions across recordings."""
    from juggletrack.detect.seed_track import write_inspection
    from juggletrack.eval.foreground_cohort import summarize_foreground_cohort

    try:
        summary = summarize_foreground_cohort(manifest)
        write_inspection(out, summary)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{summary['unique_proposals']} distinct seed/frame regions across "
               f"{summary['unique_inspections']} inspections on {summary['source_count']} sources -> {out}")


@app.command('export-foreground-crops')
def export_foreground_crops_command(
    manifest: Path = typer.Argument(..., exists=True, dir_okay=False,
        help='Cohort manifest of exact inspection reports and downloaded region reviews.'),
    videos: list[Path] = typer.Option([], '--video', exists=True, dir_okay=False,
        help='Original source video; repeat for every eligible recording.'),
    review_method: str = typer.Option(..., help='model_assisted or synthetic; keep provenance separate.'),
    out: Path = typer.Option(..., help='New directory for native PNG crops and their bound manifest.'),
) -> None:
    """Export reviewed source regions with their actual seeds; these are not complete detector labels."""
    from juggletrack.data.foreground_crops import export_foreground_crops

    try:
        result = export_foreground_crops(manifest, videos, review_method=review_method, out=out)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Exported {result['exported_regions']} reviewed regions on {result['source_count']} sources; "
               f"skipped {result['skipped_conflicting']} conflicting and {result['skipped_unreviewed']} "
               f"unreviewed -> {out}")


@app.command('review-seed-motion')
def review_seed_motion(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    previous_region: Path = typer.Argument(..., exists=True, dir_okay=False,
                                           help="Same ball on the immediately preceding frame"),
    seed_region: Path = typer.Argument(..., exists=True, dir_okay=False,
                                      help="Starting box drawn on the native seed frame"),
    out: Path = typer.Option(..., help="New private directory for the three-frame review"),
) -> None:
    """Inspect first-step color candidates using two marked positions and native frame times."""
    from juggletrack.data.seed_motion import export_seed_motion_review

    try:
        report = export_seed_motion_review(video, previous_region, seed_region, out)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{len(report['candidates'])} candidate regions on frame "
               f"{report['frames'][-1]['frame_idx']} -> {out / 'index.html'}")


@app.command('review-seed-branches')
def review_seed_branches(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    seed_region: Path = typer.Argument(..., exists=True, dir_okay=False,
                                      help="Starting box drawn on the native seed frame"),
    out: Path = typer.Option(..., help="New directory for the original frames and comparison"),
) -> None:
    """Compare where each eligible first-step region leads on the following source frame."""
    from juggletrack.data.seed_motion import export_seed_branch_review

    try:
        report = export_seed_branch_review(video, seed_region, out)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{len(report['branches'])} first-step regions compared on original frames "
               f"{report['frames'][1]['frame_idx']} and {report['frames'][2]['frame_idx']} -> {out / 'index.html'}")


@app.command('inspect-seed-track')
def inspect_seed_track_command(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    detections: Path | None = typer.Option(None, exists=True, dir_okay=False,
        help='Source-bound detector stream for --seed-row or --at-pixel.'),
    seed_region: Path | None = typer.Option(None, exists=True, dir_okay=False,
        help='Tracking rectangle exported by source-review or review-seed-motion.'),
    adapt_area: bool = typer.Option(False, '--adapt-area',
        help='Use recent observations to follow a smaller color component when the fixed-size track stops.'),
    stop_on_color_conflict: bool = typer.Option(False, '--stop-on-color-conflict',
        help='Stop when the predicted color region was rejected and a disconnected region would be selected.'),
    preview_merged_seed: bool = typer.Option(False, '--preview-merged-seed',
        help='Preview a possible path when the first step merges the ball with its surroundings.'),
    preview_foreground: bool = typer.Option(False, '--preview-foreground',
        help='At a stopped frame, preview color regions separated from the seed background for source review.'),
    seed_row: int | None = typer.Option(None, min=0, help='Zero-based nonempty raw detector row'),
    at_pixel: tuple[int, int, int] | None = typer.Option(
        None, help='Select the detector box containing this native source pixel.', metavar='FRAME X Y'),
    out: Path = typer.Option(..., help='New inspection JSON file'),
    max_frames: int = typer.Option(30, min=1, max=300),
) -> None:
    """Follow a selected ball through source pixels from a review rectangle or detector box."""
    from juggletrack.detect.seed_track import inspect_seed_track, write_inspection

    if out.exists() or out.is_symlink():
        raise typer.BadParameter('output must be a new file', param_hint='--out')
    try:
        report = inspect_seed_track(video, detections, region=seed_region, seed_row=seed_row,
                                    at_pixel=at_pixel, max_frames=max_frames, adapt_area=adapt_area,
                                    separate_background=preview_foreground, preview_merged_seed=preview_merged_seed,
                                    stop_on_color_conflict=stop_on_color_conflict)
        write_inspection(out, report)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Saved {len(report['frames'])} inspection rows to {out}")
    if preview_merged_seed:
        preview = report.get('merged_seed_preview', {})
        count = sum(row['status'] == 'proposed' for row in preview.get('frames', ()))
        typer.echo(f"{count} unconfirmed foreground positions available for review.")


@app.command("practice-intake")
def practice_intake_command(
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., "--out", help="New private intake directory"),
    creator_group: str = typer.Option(..., "--creator-group", help="Pseudonymous creator group"),
    session_group: str = typer.Option(..., "--session-group", help="Pseudonymous session group"),
    source_kind: PracticeSourceKind = typer.Option(..., "--source-kind"),
    continuity: PracticeContinuity = typer.Option(..., "--continuity"),
    allowed_use: list[PracticeAllowedUse] = typer.Option(
        ..., "--allowed-use", help="Explicit permitted use; repeat for multiple uses"),
    permission_note: str | None = typer.Option(
        None, "--permission-note", help="Optional brief note on how permission was obtained"),
) -> None:
    """Privately copy a practice video with explicit use and source metadata."""
    from juggletrack.data.practice_intake import intake_practice_video

    try:
        manifest = intake_practice_video(
            video, out, creator_group=creator_group, session_group=session_group,
            source_kind=source_kind.value, continuity=continuity.value,
            allowed_use=[use.value for use in allowed_use], permission_note=permission_note)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    pts = manifest["video"]["native_pts_clock"]
    clock_label = (f"{pts['span_seconds']:.3f}s native PTS span" if pts["available"]
                   else "native PTS unavailable")
    typer.echo(f"Privately copied {manifest['video']['decoded_frame_count']} decoded frames; "
               f"{clock_label} -> {out}")


if __name__ == "__main__":
    app()
