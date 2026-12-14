"""Collect explicit frame reviews without showing detector predictions."""
from __future__ import annotations

import errno
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import cv2
import numpy as np

from juggletrack.eval.benchmark import _sha256
from juggletrack.eval.reviewed_centers import (
    ReviewedCenter,
    ReviewedCenters,
    ReviewedFrame,
    same_frame_time,
)
from juggletrack.video.reader import VideoReader


@dataclass
class FrameDecision:
    action: Literal["confirm", "partial", "empty", "skip", "quit"]
    centers: list[ReviewedCenter] = field(default_factory=list)


def select_frames(*, frame_count: int, start: int = 0, stop: int | None = None,
                  stride: int = 30, max_frames: int = 30) -> list[int]:
    """Preselect source indices; stop is exclusive, stride=1 is contiguous."""
    stop = frame_count if stop is None else stop
    if stride < 1 or max_frames < 1 or not 0 <= start < stop <= frame_count:
        raise ValueError("require 0 <= start < stop <= frame count, stride/max_frames >= 1")
    return list(range(start, stop, stride)[:max_frames])


def _collection_sidecars(review: Path) -> tuple[Path, Path]:
    return (review.with_suffix(review.suffix + '.selection.json'),
            review.with_suffix(review.suffix + '.lock'))


def _atomic_write(path: Path, content: bytes, expected: bytes | None = None, *,
                  exclusive: bool = False):
    """Publish a complete file against an expected revision or a new path."""
    if expected is not None:
        if not path.exists() or path.read_bytes() != expected:
            raise ValueError(f"review changed during collection; refusing to overwrite {path}")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.',
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if expected is not None:
            os.replace(temporary, path)
            return
        try:
            os.link(temporary, path)
        except OSError as exc:
            # Serialized collection can still write on volumes without hard
            # links. Corrections always require exclusive publication.
            if exclusive or exc.errno not in {errno.EPERM, errno.ENOTSUP,
                                             errno.EOPNOTSUPP, errno.ENOSYS}:
                raise
            if os.path.lexists(path):
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), path) from exc
            os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def opencv_review_frame(frame: np.ndarray, idx: int, t: float) -> FrameDecision:
    """Interactive clicks are provisional until Enter or explicit empty (E)."""
    title = 'Juggletrack center review'
    height, width = frame.shape[:2]
    scale = min(1., 1280 / width, 760 / height)
    shown_width, shown_height = max(1, round(width * scale)), max(1, round(height * scale))
    full = (0, 0, width, height)
    left, top, view_width, view_height = full
    pointer = (shown_width // 2, shown_height // 2)
    base = cv2.resize(frame, (shown_width, shown_height))
    points: list[ReviewedCenter] = []
    active = 'visible'
    help_text = 'Enter after marking every ball. P saves a partial review. B marks an uncertain ball.'
    message = help_text
    colors = {'airborne': (80, 240, 80), 'held': (240, 180, 60),
              'visible': (60, 240, 240), 'ambiguous': (230, 100, 230)}

    def mouse(event, x, y, flags, _param):
        nonlocal pointer
        if 0 <= x < shown_width and 0 <= y < shown_height:
            pointer = (x, y)
            if event == cv2.EVENT_LBUTTONDOWN:
                points.append(ReviewedCenter(
                    x=(left + x * view_width / shown_width) / width,
                    y=(top + y * view_height / shown_height) / height, state=active,
                ))
        if event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, mouse)
    try:
        while True:
            image = base.copy()
            for i, point in enumerate(points, 1):
                # Check crop membership before rounding. A zoom click in the
                # final half pixel can round beyond the full-frame canvas.
                if not (left / width <= point.x < (left + view_width) / width
                        and top / height <= point.y < (top + view_height) / height):
                    continue
                x = min(shown_width - 1, round((point.x * width - left) * shown_width / view_width))
                y = min(shown_height - 1, round((point.y * height - top) * shown_height / view_height))
                color = colors[point.state]
                cv2.drawMarker(image, (x, y), color, cv2.MARKER_CROSS, 12, 1)
                cv2.putText(image, f'{i}:{point.state[0]}', (x + 6, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
            # A fixed-width footer keeps key help legible on portrait/tiny source frames.
            canvas = np.zeros((shown_height + 125, max(880, shown_width), 3), dtype=np.uint8)
            canvas[:shown_height, :shown_width] = image
            zoomed = (left, top, view_width, view_height) != full
            view_help = ('Zoomed | Z full frame to confirm or mark empty' if zoomed else
                         'Z zoom at pointer | Enter confirm | E empty')
            lines = [f'Frame {idx} | decoded t={t:.6f}s | next click: {active} | {len(points)} points',
                     'A airborne | H held | V visible | B ambiguous | left click adds',
                     f'{view_help} | U undo',
                     'P save partial marks | S skip frame | Q quit and keep saved frames', message]
            for i, line in enumerate(lines):
                cv2.putText(canvas, line, (8, shown_height + 19 + i * 23),
                            cv2.FONT_HERSHEY_SIMPLEX, .48, (240, 240, 240), 1)
            cv2.imshow(title, canvas)
            key = cv2.waitKey(30) & 0xff
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1 or key in (ord('q'), 27):
                return FrameDecision('quit')
            if key in (ord('a'), ord('h'), ord('v'), ord('b')):
                active = {ord('a'): 'airborne', ord('h'): 'held',
                          ord('v'): 'visible', ord('b'): 'ambiguous'}[key]
            elif key == ord('z'):
                message = help_text
                if not zoomed:
                    view_width, view_height = max(1, width // 4), max(1, height // 4)
                    cx = round(pointer[0] * width / shown_width)
                    cy = round(pointer[1] * height / shown_height)
                    left = min(max(0, cx - view_width // 2), width - view_width)
                    top = min(max(0, cy - view_height // 2), height - view_height)
                else:
                    left, top, view_width, view_height = full
                crop = frame[top:top + view_height, left:left + view_width]
                base = cv2.resize(crop, (shown_width, shown_height))
            elif key in (ord('u'), 8, 127) and points:
                points.pop()
            elif zoomed and key in (10, 13, ord('e')):
                message = 'Press Z and check the whole frame first. P saves partial marks.'
            elif key in (10, 13, ord('p')):
                if points:
                    return FrameDecision('partial' if key == ord('p') else 'confirm', points)
                message = 'No points: use E to explicitly confirm an empty frame, or S to skip.'
            elif key == ord('e'):
                if not points:
                    return FrameDecision('empty')
                message = 'Undo all provisional points before confirming an empty frame.'
            elif key == ord('s'):
                return FrameDecision('skip')
    finally:
        cv2.destroyWindow(title)


def collect_review(
    video: Path, out: Path, *, start: int = 0, stop: int | None = None,
    stride: int = 30, max_frames: int = 30,
    review_method: Literal['human', 'model_assisted', 'synthetic'] = 'human',
    reviewer: Callable[[np.ndarray, int, float], FrameDecision] = opencv_review_frame,
) -> dict:
    """Freeze a frame plan, resume confirmed reviews, checkpoint each new decision.

    The callback is an explicit testing seam. Automated tests must use synthetic
    provenance; it is not evidence of a human review. Unconfirmed/skip frames
    never appear as empty labels. A POSIX advisory lock prevents simultaneous
    collectors for an output; an interrupted process releases it automatically.
    """
    import fcntl

    video, out = Path(video), Path(out)
    plan_path, lock_path = _collection_sidecars(out)
    if any(p.resolve() == video.resolve() for p in (out, plan_path, lock_path)):
        raise ValueError('output must differ from source video')
    if any(p.is_symlink() for p in (out, plan_path, lock_path)):
        raise ValueError('review outputs must not be symlinks')
    if review_method not in {'human', 'model_assisted', 'synthetic'}:
        raise ValueError('unknown review method')
    out.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('another collector is using this review output') from exc
        return _collect_locked(video, out, plan_path, start=start, stop=stop, stride=stride,
                               max_frames=max_frames, review_method=review_method, reviewer=reviewer)


def _collect_locked(video, out, plan_path, *, start, stop, stride, max_frames,
                    review_method, reviewer):
    def signature():
        stat = video.stat()
        return stat.st_size, stat.st_mtime_ns

    source_stat = signature()
    source_hash = _sha256(video)
    if signature() != source_stat:
        raise ValueError('source changed while hashing')
    revision = out.read_bytes() if out.exists() else None
    old = ReviewedCenters.model_validate_json(revision) if revision is not None else None
    with VideoReader(video) as reader:
        info = reader.info
        selected = select_frames(frame_count=info.frame_count, start=start, stop=stop,
                                 stride=stride, max_frames=max_frames)
        plan = {'schema_version': 1, 'source_sha256': source_hash, 'width': info.width,
                'height': info.height, 'review_method': review_method,
                'selection': {'start': start, 'stop': stop, 'stride': stride,
                              'max_frames': max_frames}, 'frame_indices': selected,
                'clock': 'VideoReader decoded PTS with its documented fallback'}
        if old and (old.source_sha256 != source_hash or old.width != info.width
                    or old.height != info.height or old.review_method != review_method):
            raise ValueError('existing review source, dimensions or review method differs')
        if old and not {frame.frame_idx for frame in old.frames} <= set(selected):
            raise ValueError('existing reviewed frames fall outside the requested selection')
        created_plan = None
        if plan_path.exists():
            if json.loads(plan_path.read_bytes()) != plan:
                raise ValueError('selection differs from saved plan; resume with the original options')
        else:
            created_plan = (json.dumps(plan, indent=2) + '\n').encode()
            _atomic_write(plan_path, created_plan)
        confirmed = {frame.frame_idx: frame for frame in old.frames} if old else {}
        remaining = set(selected)
        skipped, saved, quit_early = 0, 0, False
        for idx, t, frame in reader.frames():
            if idx not in remaining:
                continue
            remaining.remove(idx)
            if signature() != source_stat:
                raise ValueError('source changed during review')
            if (frame.shape[1], frame.shape[0]) != (info.width, info.height):
                raise ValueError('decoded frame dimensions differ from source metadata')
            if idx in confirmed:
                if not same_frame_time(confirmed[idx].t, t):
                    raise ValueError(f'existing review timestamp differs at frame {idx}')
            else:
                decision = reviewer(frame, idx, t)
                if decision.action == 'quit':
                    quit_early = True
                    break
                if decision.action == 'skip':
                    skipped += 1
                else:
                    marked = decision.action in {'confirm', 'partial'}
                    if not (marked or decision.action == 'empty') or bool(decision.centers) != marked:
                        raise ValueError('confirm requires points, as does partial; empty requires zero points')
                    new_frame = ReviewedFrame(frame_idx=idx, t=t, centers=decision.centers,
                                              exhaustive=decision.action != 'partial')
                    candidate = {**confirmed, idx: new_frame}
                    review = ReviewedCenters(schema_version=1, review_method=review_method,
                                             source_sha256=source_hash, width=info.width,
                                             height=info.height,
                                             frames=[candidate[i] for i in sorted(candidate)])
                    if signature() != source_stat:
                        raise ValueError('source changed during review')
                    content = (review.model_dump_json(indent=2, exclude_defaults=True) + '\n').encode()
                    try:
                        _atomic_write(out, content, revision)
                    except FileExistsError:
                        # Collection lost the first publication, so its new
                        # selection must not describe the other writer's JSON.
                        if (revision is None and created_plan is not None
                                and plan_path.is_file() and plan_path.read_bytes() == created_plan):
                            plan_path.unlink()
                        raise
                    revision, confirmed = content, candidate
                    saved += 1
            if not remaining:
                break
        if remaining and not quit_early:
            raise ValueError(f'video ended before selected frame {min(remaining)}')
    return {'selected': len(selected), 'confirmed': len(confirmed), 'newly_saved': saved,
            'skipped': skipped, 'quit_early': quit_early,
            'pending': len(selected) - len(confirmed), 'out': str(out), 'plan': str(plan_path)}


def correct_reviewed_center_frame(
    video: Path, review_path: Path, out: Path, *, frame_idx: int,
    review_method: Literal['human', 'model_assisted', 'synthetic'] = 'human',
    reviewer: Callable[[np.ndarray, int, float], FrameDecision] | None = None,
) -> bool:
    """Replace a complete empty frame in a derived review after checking its source."""
    video, review_path, out = Path(video), Path(review_path), Path(out)
    # Resolve the directory, keeping the final name available for exclusive creation.
    out = out.parent.resolve() / out.name
    for parent in (review_path, review_path.resolve()):
        if any(out == sidecar.resolve() for sidecar in _collection_sidecars(parent)):
            raise ValueError('correction output must differ from the original review sidecars')

    def verify_destination():
        if any(os.path.lexists(path) for path in (out, *_collection_sidecars(out))):
            raise ValueError(f'correction output must be a new file without collection sidecars: {out}')

    verify_destination()
    revision = review_path.read_bytes()
    review = ReviewedCenters.model_validate_json(revision)
    if review.review_method != review_method:
        raise ValueError(f'correction method must match the original review ({review.review_method})')
    frames = {item.frame_idx: item for item in review.frames}
    target = frames.get(frame_idx)
    if target is None or not target.exhaustive or target.centers:
        raise ValueError(f'frame {frame_idx} must be a previously confirmed complete empty frame')

    def source_signature():
        stat = video.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def verify_source():
        if source_signature() != source_stat:
            raise ValueError('source changed during correction')

    source_stat = source_signature()
    if _sha256(video) != review.source_sha256:
        raise ValueError('source video SHA-256 differs from the reviewed recording')
    verify_source()
    target_frame = None
    with VideoReader(video) as reader:
        if (reader.info.width, reader.info.height) != (review.width, review.height):
            raise ValueError('reviewed dimensions differ from the displayed video dimensions')
        for idx, t, image in reader.frames():
            if idx not in frames:
                continue
            if image.shape[:2] != (review.height, review.width):
                raise ValueError(f'decoded dimensions differ at reviewed frame {idx}')
            if not same_frame_time(frames.pop(idx).t, t):
                raise ValueError(f'review timestamp differs from source at frame {idx}')
            if idx == frame_idx:
                target_frame = image, t
            if not frames:
                break
    verify_source()
    if frames:
        raise ValueError(f'video ended before reviewed frame {min(frames)}')

    assert target_frame is not None  # The target was among the validated reviewed indices.
    target_image, decoded_time = target_frame
    decision = (reviewer or opencv_review_frame)(target_image, frame_idx, decoded_time)
    if decision.action in {'empty', 'skip', 'quit'} and not decision.centers:
        return False
    if decision.action not in {'confirm', 'partial'} or not decision.centers:
        raise ValueError('a correction requires confirmed center marks')

    # Preserve the parent JSON's fields, including explicit defaults on unrelated frames.
    document = json.loads(revision)
    corrected = next(item for item in document['frames'] if item['frame_idx'] == frame_idx)
    corrected['centers'] = [center.model_dump(mode='json', exclude_defaults=True)
                            for center in decision.centers]
    if decision.action == 'partial':
        corrected['exhaustive'] = False
    content = (json.dumps(document, indent=2, allow_nan=False) + '\n').encode()
    ReviewedCenters.model_validate_json(content)

    if review_path.read_bytes() != revision:
        raise ValueError('original review changed during correction')
    verify_source()
    verify_destination()
    out.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(out, content, exclusive=True)
    return True


def _source_frame_pts(video: Path) -> list[float]:
    """Read stream-clock PTS, not OpenCV's potentially rebased POS_MSEC."""
    import subprocess
    from fractions import Fraction

    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames',
             '-show_entries', 'stream=time_base:frame=pts', '-of', 'json', str(video.resolve())],
            check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise ValueError('source-review requires ffprobe for original source PTS') from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError('ffprobe could not read original source PTS') from exc
    try:
        metadata = json.loads(result.stdout)
        time_base = Fraction(metadata['streams'][0]['time_base'])
        pts = [float(int(row['pts']) * time_base) for row in metadata['frames']]
    except (KeyError, ValueError, IndexError, TypeError, ZeroDivisionError) as exc:
        raise ValueError('original source PTS unavailable') from exc
    if not pts or any(not np.isfinite(t) for t in pts) or any(
            b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError('original source PTS unavailable or non-increasing')
    return pts


def export_source_review(video: Path, out: Path, *, at: float | None = None,
                         before: float | None = None, after: float | None = None, max_frames: int = 120,
                         frames: tuple[int, int] | None = None,
                         seed_track: Path | None = None,
                         pattern_intervals: bool = False,
                         include_frames: tuple[int, ...] = (),
                         source_validator: Callable[[str, list[float], tuple[int, int]], None] | None = None,
                         ) -> dict:
    """Export an event-independent consecutive window with strict original PTS.

    Native PNGs preserve every source pixel; HTML scales only the presentation.
    Source indices count decoded frames from zero, not an FPS-derived seek.
    An optional validator receives source hash, native PTS and dimensions before
    PNG writes; these are content-bound by the post-decode hash before return.
    """
    import math
    import shutil

    if pattern_intervals and (seed_track is not None or include_frames):
        raise ValueError('--pattern-intervals requires consecutive source frames without --seed-track')
    if frames is not None:
        if at is not None:
            raise ValueError('choose either --frames FIRST LAST or --at, not both')
        if before is not None or after is not None:
            raise ValueError('before/after time windows cannot be used with --frames')
        if (len(frames) != 2 or any(not isinstance(i, int) or i < 0 for i in frames)
                or frames[1] < frames[0]):
            raise ValueError('frames must be an inclusive nonnegative FIRST LAST range')
        first_frame, last_frame = frames
        if any(type(i) is not int or i < 0 for i in include_frames):
            raise ValueError('included source frames must be nonnegative integers')
        extras = {i for i in include_frames if not first_frame <= i <= last_frame}
        if last_frame - first_frame + 1 + len(extras) > max_frames:
            raise ValueError('frame range exceeds max_frames; shorten it or increase the cap')
        decode_first, decode_last = min((first_frame, *include_frames)), max((last_frame, *include_frames))
    else:
        if include_frames:
            raise ValueError('include_frames requires an inclusive --frames selection')
        before = .15 if before is None else before
        after = .3 if after is None else after
        if (at is None or not math.isfinite(at) or at < 0
                or not all(math.isfinite(t) and t >= 0 for t in (before, after))):
            raise ValueError('require --at with finite nonnegative times, or an inclusive --frames range')
    if max_frames < 1:
        raise ValueError('max_frames must be >= 1')
    video, out = Path(video), Path(out)
    # Exclusive creation prevents overwriting either a source or a prior review.
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        source_hash = _sha256(video)
        pts = _source_frame_pts(video)
        track_payload = Path(seed_track).read_bytes() if seed_track is not None else None
        track_report = json.loads(track_payload) if track_payload is not None else None
        seed_context = None
        rows = []
        first_pts = last_pts = None
        with VideoReader(video) as reader:
            if source_validator is not None:
                source_validator(source_hash, pts, (reader.info.width, reader.info.height))

            def selected(index):
                if not 0 <= index < len(pts):
                    return False
                if frames is not None:
                    return first_frame <= index <= last_frame or index in extras
                return at - before - 1e-9 <= pts[index] - pts[0] <= at + after + 1e-9

            seed_request = _seed_context_request(
                track_report, source_hash, pts, reader.info.width, reader.info.height, selected)
            for idx, reader_t, frame in reader.frames():
                if idx >= len(pts):
                    raise ValueError("decoded frame count differs from source PTS metadata")
                t = pts[idx]
                if first_pts is None:
                    first_pts = t
                last_pts = t
                session_t = t - first_pts
                if seed_request is not None and idx == seed_request['frame_idx']:
                    seed_context = _write_seed_context(out, frame, seed_request)
                if frames is None and abs(reader_t - session_t) > .002:
                    raise ValueError(f"source/session decoder clocks disagree at frame {idx}")
                if frames is not None:
                    if idx > decode_last:
                        break
                    if idx < decode_first or not (first_frame <= idx <= last_frame or idx in extras):
                        continue
                elif session_t > at + after + 1e-9:
                    break
                elif session_t < at - before - 1e-9:
                    continue
                if len(rows) >= max_frames:
                    raise ValueError('window exceeds max_frames; shorten it or increase the cap')
                filename = f'frame_{idx:08d}.png'
                if not cv2.imwrite(str(out / filename), frame):
                    raise OSError(f'could not write source frame {idx}')
                rows.append({'frame_idx': idx, 'source_pts_s': t,
                             't': session_t,
                             'offset_s': (session_t - at if at is not None else None),
                             'image': filename, 'image_sha256': _sha256(out / filename)})
            else:
                if last_pts is None or idx + 1 != len(pts):
                    raise ValueError('decoded frame count differs from source PTS metadata')
        if first_pts is None:
            raise ValueError('decoded source has no frames')
        if frames is not None:
            if last_frame >= len(pts):
                raise ValueError(f'frame range ends at {last_frame}, but source has {len(pts)} frames')
            if len(rows) != last_frame - first_frame + 1 + len(extras):
                raise ValueError('decoded source ended before all selected frames')
            middle = first_frame + (last_frame - first_frame + 1) // 2
            at = next(row['t'] for row in rows if row['frame_idx'] == middle)
            for row in rows:
                row['offset_s'] = row['t'] - at
        elif not 0 <= at <= last_pts - first_pts + 1e-9:
            raise ValueError('target is outside decoded source PTS bounds')
        if not rows:
            raise ValueError('no source frame in window; increase before/after')
        if _sha256(video) != source_hash:
            raise ValueError('source changed during export')
        nearest_frame = min(rows, key=lambda r: abs(r['offset_s']))['frame_idx']
        manifest = {'schema_version': 1, 'source_sha256': source_hash,
                    'clock': 'session_seconds_zero_at_first_source_pts',
                    'timestamp_mode': 'ffprobe_frame_pts_no_fallback',
                    'source_pts_offset_s': first_pts,
                    'frame_index': 'zero_based_decoded_source', 'nearest_frame_idx': nearest_frame,
                    'target_t': at, 'target_source_pts_s': at + first_pts, 'before_s': before, 'after_s': after,
                    'width': reader.info.width, 'height': reader.info.height,
                    'frames': rows}
        if frames is not None:
            manifest.update(selection_mode='inclusive_decoded_frame_range',
                            requested_frames=[first_frame, last_frame], before_s=None, after_s=None)
            if extras:
                manifest['included_frames'] = sorted(extras)
        else:
            manifest['selection_mode'] = 'session_time_window'
        overlay = None
        if seed_track is not None:
            overlay = _validated_seed_overlay(Path(seed_track), manifest, out, payload=track_payload)
            if seed_context is not None and any('foreground_preview' in row for row in overlay['frames']):
                # Presentation context is not model evidence: old saved annotations must
                # retain identical canonical overlay provenance when imported here.
                manifest['seed_context'] = dict(seed_context, source_sha256=source_hash,
                                               tracker_report_sha256=overlay['tracker_report_sha256'])
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        if pattern_intervals:
            _write_pattern_interval_page(out, manifest)
        else:
            _write_source_review_page(out, manifest, overlay)
        return manifest
    except BaseException:
        shutil.rmtree(out)
        raise


def pattern_interval_page_data(manifest: dict) -> dict:
    """Return the portable review binding and the exact rows it digests."""
    from hashlib import sha256

    rows = manifest['frames']
    native_frames = [{key: row[key] for key in ('frame_idx', 'source_pts_s', 't',
                                               'image', 'image_sha256')} for row in rows]
    native_digest = sha256(json.dumps(native_frames, separators=(',', ':')).encode()).hexdigest()
    binding = {key: manifest[key] for key in ('source_sha256', 'clock', 'timestamp_mode',
                                             'source_pts_offset_s', 'frame_index', 'width', 'height')}
    binding.update(first_frame_idx=rows[0]['frame_idx'], last_frame_idx=rows[-1]['frame_idx'],
                   native_frames_sha256=native_digest)
    return {'binding': binding, 'frames': native_frames}


def _write_pattern_interval_page(out: Path, manifest: dict) -> None:
    page_data = pattern_interval_page_data(manifest)
    template = Path(__file__).with_name('pattern_interval_review.html').read_text()
    page = template.replace('<!--PAGE-DATA-->', json.dumps(page_data).replace('<', '\\u003c'))
    (out / 'index.html').write_text(page)


def _write_source_review_page(out: Path, manifest: dict, overlay: dict | None = None) -> None:
    """Render the native player against manifest-relative shared or local images."""
    rows = manifest['frames']
    nearest_frame = manifest['nearest_frame_idx']
    at, first_pts = manifest['target_t'], manifest['source_pts_offset_s']
    cards = ''.join(
        f'<figure id="frame-{r["frame_idx"]}"><figcaption>'
        f'{"Nearest frame · " if r["frame_idx"] == nearest_frame else ""}'
        f'Frame {r["frame_idx"]} · source '
        f'{r["source_pts_s"]:.6f}s · session {r["t"]:.6f}s · '
        f'offset {r["offset_s"]:+.6f}s</figcaption>'
        f'<a href="{r["image"]}"><img src="{r["image"]}" '
        f'alt="Source frame {r["frame_idx"]}" loading="lazy"></a></figure>' for r in rows)
    template = Path(__file__).with_name('source_review.html').read_text()
    frame_description = ('selected frames' if manifest.get('included_frames') else 'consecutive frames')
    summary = (f'<p>Session {at:.6f}s · source PTS {at + first_pts:.6f}s · '
               f'{len(rows)} {frame_description}</p>')
    page = (template.replace('<!--SUMMARY-->', summary)
            .replace('<!--NEAREST-->',
                     f'<a href="#frame-{nearest_frame}">Jump to nearest frame</a>')
            .replace('<!--CARDS-->', cards)
            .replace('<!--MANIFEST-->', json.dumps(manifest))
            .replace('<!--SEED-OVERLAY-->', json.dumps(overlay).replace('<', '\\u003c')))
    (out / 'index.html').write_text(page)
    # Embed the manifest so file:// users need neither a server nor a JSON fetch.
    pixel_manifest = dict(manifest, frames=[dict(row, image_sha256=(row.get('image_sha256')
                                           or _sha256(out / row['image'])))
                                           for row in rows])
    pixel_page = Path(__file__).with_name('prop_pixel_review.html').read_text()
    (out / 'prop-pixels.html').write_text(pixel_page.replace(
        '<!--MANIFEST-->', json.dumps(pixel_manifest).replace('<', '\\u003c')))


def _native_box(bounds, within):
    if (not isinstance(bounds, list) or len(bounds) != 4 or
            not all(type(n) is int for n in bounds) or
            not (within[0] <= bounds[0] < bounds[2] <= within[2] and
                 within[1] <= bounds[1] < bounds[3] <= within[3])):
        raise ValueError('invalid component bounds')
    return bounds


def _nonnegative_measurement(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('invalid component measurement')
    return value


def _rejection_overlay(diagnostic: dict, width: int, height: int) -> dict:
    """Keep bounded drawing geometry and human-readable checks in the gallery."""
    try:
        search = diagnostic['search_box_px']
        if search is not None:
            _native_box(search, [0, 0, width, height])
        total, examples = diagnostic['total'], diagnostic['examples']
        if (type(total) is not int or total < 0 or not isinstance(examples, list) or
                len(examples) > min(total, 3) or bool(total) != bool(examples) or
                (search is None and total)):
            raise ValueError('invalid rejected component count')
        limits = diagnostic['thresholds']
        regions = []
        for item in examples:
            bounds = _native_box(item['box_px'], search)
            area = item['area_px']
            if type(area) is not int or not 0 < area <= (bounds[2]-bounds[0])*(bounds[3]-bounds[1]):
                raise ValueError('invalid rejected component area')
            edges = item['touches_search_edges']
            if not isinstance(edges, list) or any(k not in ('top', 'right', 'bottom', 'left') for k in edges):
                raise ValueError('invalid search edge')
            descriptions = {
                'touches_search_edge': 'Touches the search boundary (' + ', '.join(edges) + ').',
                'area_below_minimum': f"Area below {_nonnegative_measurement(limits['minimum_area_px']):,.1f} px² minimum.",
                'area_above_maximum': f"Area above {_nonnegative_measurement(limits['maximum_area_px']):,.1f} px² maximum.",
                'side_above_maximum': f"Longest side exceeds {_nonnegative_measurement(limits['maximum_side_px']):,.1f} px.",
                'prediction_distance_above_maximum':
                    f"Center is {_nonnegative_measurement(item['prediction_distance_px']):,.1f} px from the prediction "
                    f"(limit {_nonnegative_measurement(limits['maximum_prediction_distance_px']):,.1f} px).",
            }
            reasons = item['reasons']
            if not isinstance(reasons, list) or not reasons or len(reasons) > len(descriptions):
                raise ValueError('invalid rejection reasons')
            regions.append(dict(box_px=bounds, area_px=area,
                                explanation=' '.join(descriptions[key] for key in reasons)))
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('invalid rejected component diagnostic') from exc
    return dict(search_box_px=search, total=total, examples=regions)


def _foreground_overlay(preview, search):
    """Validate the preview before displaying or exporting its source-pixel geometry."""
    try:
        status, total, proposals = preview['status'], preview['total'], preview['proposals']
        if (status not in ('proposals', 'no_viable_proposal', 'insufficient_background', 'empty_search')
                or type(total) is not int or total < 0 or not isinstance(proposals, list)
                or len(proposals) != min(3, total) or (status == 'proposals') != bool(total)
                or (status == 'empty_search') != (search is None)):
            raise ValueError('invalid foreground preview status or count')
        checked = []
        for item in proposals:
            bounds = _native_box(item['box_px'], search)
            center, area = item['center_px'], item['area_px']
            if (not isinstance(center, list) or len(center) != 2
                    or not bounds[0] <= _nonnegative_measurement(center[0]) < bounds[2]
                    or not bounds[1] <= _nonnegative_measurement(center[1]) < bounds[3]
                    or type(area) is not int or not 0 < area <= (bounds[2]-bounds[0])*(bounds[3]-bounds[1])
                    or item['segmentation'] != 'fixed_seed_foreground_annulus'):
                raise ValueError('invalid foreground preview geometry')
            checked.append(dict(box_px=bounds, center_px=center, area_px=area,
                                prediction_distance_px=_nonnegative_measurement(item['prediction_distance_px']),
                                segmentation=item['segmentation']))
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('invalid foreground preview') from exc
    return dict(status=status, total=total, proposals=checked)


def _seed_context_request(report, source_hash, pts, width, height, selected):
    """Request an explicit source or detector seed; incomplete legacy evidence stays absent."""
    try:
        if (not isinstance(report, dict)
                or report.get('source_sha256') != source_hash
                or report.get('width') != width or report.get('height') != height
                or report.get('source_pts_offset_s') != pts[0]
                or report.get('clock') != 'session_seconds_zero_at_first_source_pts'
                or report.get('timestamp_mode') != 'ffprobe_frame_pts_no_fallback'):
            return None
        seed = report['seed']
        index = seed['frame_idx']
        if type(index) is not int or not 0 <= index < len(pts):
            return None
        for key in ('x', 'y', 'w', 'h', 't'):
            if type(seed.get(key)) not in (int, float) or not math.isfinite(seed[key]):
                return None
        if not (0 <= seed['x'] <= 1 and 0 <= seed['y'] <= 1
                and 0 < seed['w'] <= 1 and 0 < seed['h'] <= 1):
            return None
        if report.get('seed_origin') == 'source_region':
            box = _native_box(report['seed_box_px'], [0, 0, width, height])
            origin = 'source_region'
        elif report.get('seed_origin') is None and type(report.get('seed_row')) is int and report['seed_row'] >= 0:
            digest = report.get('detections_sha256')
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in '0123456789abcdef' for c in digest)):
                return None
            # Normalized center/size -> enclosing half-open native box, clipped to the image.
            box = [max(0, math.floor((seed['x']-seed['w']/2)*width)),
                   max(0, math.floor((seed['y']-seed['h']/2)*height)),
                   min(width, math.ceil((seed['x']+seed['w']/2)*width)),
                   min(height, math.ceil((seed['y']+seed['h']/2)*height))]
            _native_box(box, [0, 0, width, height])
            origin = 'detector_box_enclosing_clipped'
        else:
            return None
        left, top, right, bottom = box
        if right-left < 8 or bottom-top < 8:
            return None
        expected = dict(t=pts[index]-pts[0])
        if origin == 'source_region':
            expected.update(x=(left+right)/(2*width), y=(top+bottom)/(2*height),
                            w=(right-left)/width, h=(bottom-top)/height)
        if any(type(seed.get(key)) not in (int, float) or not math.isfinite(seed[key])
               or abs(seed[key]-value) > 1e-6 for key, value in expected.items()):
            return None
        row = report['frames'][0]
        if not isinstance(row, dict) or any(not isinstance(r, dict) for r in report['frames']):
            return None
        digest = row['frame_rgb_sha256']
        center = row.get('center_px')
        if (row.get('status') != 'seed' or row.get('frame_idx') != index
                or not isinstance(center, list) or len(center) != 2
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       or abs(value-claimed) > 1e-6
                       for value, claimed in zip(center, (seed['x']*width, seed['y']*height)))
                or type(row.get('t')) not in (int, float) or not math.isfinite(row['t'])
                or abs(row['t']-expected['t']) > 1e-6
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)
                or not any(type(r.get('frame_idx')) is int and r['frame_idx'] >= index
                           and selected(r['frame_idx']) and 'foreground_preview' in r
                           and r.get('status') == 'abstained_no_pixel_component'
                           for r in report['frames'])):
            return None
        return dict(frame_idx=index, source_pts_s=pts[index], t=expected['t'],
                    box_px=box, frame_rgb_sha256=digest, origin=origin)
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        return None


def _write_seed_context(out, frame, request):
    """Retain only the native crop during the existing sequential source decode."""
    import hashlib

    actual = hashlib.sha256(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes()).hexdigest()
    if actual != request['frame_rgb_sha256']:
        return None
    left, top, right, bottom = request['box_px']
    crop = frame[top:bottom, left:right]
    filename = f'seed_{request["frame_idx"]:08d}_crop.png'
    try:
        if not cv2.imwrite(str(out / filename), crop):
            return None
    except (cv2.error, OSError):
        return None
    return dict(request, image=filename,
                crop_rgb_sha256=hashlib.sha256(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).tobytes()).hexdigest())


def _color_conflict_overlay(value, width, height):
    """Keep a stopped identity conflict source-bounded; never supply a center."""
    try:
        pixel = value['prediction_pixel_px']
        box = _native_box(value['rejected_box_px'], [0, 0, width, height])
        reasons = value['reasons']
        allowed = {'touches_search_edge', 'area_below_minimum',
                   'area_above_maximum', 'side_above_maximum'}
        if (not isinstance(pixel, list) or len(pixel) != 2
                or any(type(v) is not int for v in pixel)
                or not box[0] <= pixel[0] < box[2] or not box[1] <= pixel[1] < box[3]
                or not isinstance(reasons, list) or not reasons
                or any(not isinstance(r, str) or r not in allowed for r in reasons)
                or len(set(reasons)) != len(reasons)):
            raise ValueError('invalid color conflict')
    except (KeyError, TypeError) as exc:
        raise ValueError('invalid color conflict') from exc
    return dict(prediction_pixel_px=pixel, rejected_box_px=box, reasons=reasons)


def _gallery_frame_rgb(source, manifest, directory, cache):
    """Read the native gallery pixels once per decoded frame index."""
    import hashlib

    idx = source['frame_idx']
    if cache is not None and idx in cache:
        return cache[idx]
    frame = cv2.imread(str(directory / source['image']), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != (manifest['height'], manifest['width']):
        raise ValueError(f'seed track source image missing or wrong dimensions at frame {idx}')
    digest = hashlib.sha256(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes()).hexdigest()
    if cache is not None:
        cache[idx] = digest
    return digest


def _merged_seed_overlay(preview, report, manifest, review_dir, rgb_cache):
    """Keep unconfirmed positions separate from the primary, permanently stopped track."""
    import re

    if (not isinstance(preview, dict) or set(preview) != {'kind', 'parent', 'frames'}
            or preview['kind'] != 'unconfirmed_foreground_track'):
        raise ValueError('invalid merged seed preview')
    parent = preview['parent']
    if not isinstance(parent, dict) or set(parent) != {'box_px', 'area_px'}:
        raise ValueError('invalid merged seed parent')
    box = _native_box(parent['box_px'], [0, 0, manifest['width'], manifest['height']])
    if (type(parent['area_px']) is not int or not 0 < parent['area_px'] <=
            (box[2]-box[0])*(box[3]-box[1])):
        raise ValueError('invalid merged seed parent area')
    primary, rows, maximum = report['frames'], preview['frames'], report.get('max_frames')
    if (len(primary) != 2 or primary[0].get('status') != 'seed'
            or primary[1].get('status') != 'abstained_no_pixel_component'
            or primary[1]['frame_idx'] != primary[0]['frame_idx']+1
            or primary[1].get('center_px') is not None
            or type(maximum) is not int or maximum < 2
            or not isinstance(rows, list) or not rows or len(rows) >= maximum):
        raise ValueError('merged seed preview requires a first-successor primary stop')
    images = {r['frame_idx']: r for r in manifest['frames']}
    previous_index, previous_t = primary[0]['frame_idx'], primary[0].get('t')
    if type(previous_t) not in (int, float) or not math.isfinite(previous_t):
        raise ValueError('invalid merged seed origin time')
    marks = []
    reasons = {'abstained_no_pixel_component', 'abstained_ambiguous_components',
               'abstained_clock_gap'}
    for position, row in enumerate(rows):
        if (not isinstance(row, dict) or not isinstance(row.get('status'), str)
                or row['status'] not in {'proposed', 'stopped'}):
            raise ValueError('invalid merged seed row status')
        stopped = row['status'] == 'stopped'
        keys = {'frame_idx', 't', 'status', 'stop_reason' if stopped else 'center_px'}
        if 'frame_rgb_sha256' in row:
            keys.add('frame_rgb_sha256')
        if set(row) != keys:
            raise ValueError('invalid merged seed row fields')
        idx, time = row['frame_idx'], row['t']
        if (type(idx) is not int or idx != previous_index+1
                or idx >= primary[0]['frame_idx']+maximum
                or type(time) not in (int, float) or not math.isfinite(time)
                or time <= previous_t or time < 0
                or (stopped and (position != len(rows)-1
                                 or not isinstance(row['stop_reason'], str)
                                 or row['stop_reason'] not in reasons))
                or (position == 0 and (stopped or time != primary[1].get('t')))):
            raise ValueError('invalid merged seed sequence')
        digest = row.get('frame_rgb_sha256')
        if digest is None:
            if not stopped or row['stop_reason'] != 'abstained_clock_gap':
                raise ValueError('merged seed row lacks RGB digest')
        elif not isinstance(digest, str) or re.fullmatch('[0-9a-f]{64}', digest) is None:
            raise ValueError('invalid merged seed RGB digest')
        if position == 0 and digest != primary[1].get('frame_rgb_sha256'):
            raise ValueError('merged seed origin RGB differs from primary stop')
        if not stopped:
            center = row['center_px']
            if (not isinstance(center, list) or len(center) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in center)
                    or not 0 <= center[0] < manifest['width']
                    or not 0 <= center[1] < manifest['height']):
                raise ValueError('invalid merged seed center')
        source = images.get(idx)
        if source is not None:
            if abs(time-source['t']) > 1e-6:
                raise ValueError(f'merged seed timestamp differs at frame {idx}')
            if digest is not None and digest != _gallery_frame_rgb(
                    source, manifest, review_dir, rgb_cache):
                raise ValueError(f'merged seed RGB digest differs at frame {idx}')
            marks.append(dict(row))
        previous_index, previous_t = idx, time
    return dict(kind=preview['kind'], parent=dict(parent), frames=marks)


def _validated_seed_overlay(path: Path, manifest: dict, review_dir: Path, *,
                            payload: bytes | None = None, rgb_cache: dict | None = None) -> dict:
    """Validate a tracker report against source frames before exposing its marks."""
    import hashlib
    allowed_status = {'seed', 'observed', 'abstained_no_pixel_component',
                      'abstained_ambiguous_components', 'abstained_clock_gap'}
    payload = path.read_bytes() if payload is None else payload
    report = json.loads(payload)
    if (not isinstance(report, dict)
            or type(report.get('schema_version')) is not int or report['schema_version'] != 1
            or report.get('purpose') != 'experimental_pixel_track_not_catch_events'
            or report.get('source_sha256') != manifest['source_sha256']
            or report.get('width') != manifest['width']
            or report.get('height') != manifest['height']
            or report.get('clock') != manifest['clock']
            or report.get('timestamp_mode') != manifest['timestamp_mode']
            or report.get('source_pts_offset_s') != manifest['source_pts_offset_s']
            or not isinstance(report.get('frames'), list)):
        raise ValueError('seed track purpose or source identity differs')
    images = {r['frame_idx']: r for r in manifest['frames']}
    seen = set()
    marks = []
    first_smaller_frame = None
    for row in report['frames']:
        if not isinstance(row, dict) or row.get('status') not in allowed_status:
            raise ValueError('seed track has unknown row status')
        idx = row.get('frame_idx')
        if type(idx) is not int or idx < 0 or idx in seen:
            raise ValueError('seed track frame indices must be unique nonnegative integers')
        if 'color_conflict' in row and (row['status'] != 'abstained_ambiguous_components'
                                        or row.get('center_px') is not None):
            raise ValueError('color conflict requires a stopped ambiguous track without a center')
        if 'rejected_components' in row and row['status'] != 'abstained_no_pixel_component':
            raise ValueError('rejected component display requires a stopped track')
        if 'foreground_preview' in row and 'rejected_components' not in row:
            raise ValueError('foreground preview requires a stopped search with diagnostic context')
        seen.add(idx)
        if row.get('area_gate') == 'causal_history_fallback':
            if row['status'] != 'observed':
                raise ValueError('size-history match requires an observed position')
            if first_smaller_frame is None or idx < first_smaller_frame:
                first_smaller_frame = idx
        source = images.get(idx)
        # Out-of-window rows are not part of this source review.
        if source is None:
            continue
        if (type(row.get('t')) not in (int, float) or not math.isfinite(row['t'])
                or abs(row['t'] - source['t']) > 1e-6):
            raise ValueError(f'seed track timestamp differs at frame {idx}')
        rgb_hash = row.get('frame_rgb_sha256')
        if rgb_hash is not None:
            actual = _gallery_frame_rgb(source, manifest, review_dir, rgb_cache)
            if rgb_hash != actual:
                raise ValueError(f'seed track RGB digest differs at frame {idx}')
        elif row['status'] != 'abstained_clock_gap':
            raise ValueError(f'seed track row lacks RGB digest at frame {idx}')
        center = row.get('center_px')
        if row['status'] in {'seed', 'observed'}:
            if (not isinstance(center, list) or len(center) != 2
                    or any(type(v) not in (int, float) or not np.isfinite(v) for v in center)
                    or not 0 <= center[0] < manifest['width']
                    or not 0 <= center[1] < manifest['height']):
                raise ValueError(f'invalid seed track center at frame {idx}')
            marks.append({'frame_idx': idx, 'status': row['status'],
                          'center': {'x': center[0] / manifest['width'],
                                     'y': center[1] / manifest['height']}})
        else:
            mark = {'frame_idx': idx, 'status': row['status'], 'center': None}
            if 'color_conflict' in row:
                mark['color_conflict'] = _color_conflict_overlay(
                    row['color_conflict'], manifest['width'], manifest['height'])
            if 'rejected_components' in row:
                mark['rejected_components'] = _rejection_overlay(
                    row['rejected_components'], manifest['width'], manifest['height'])
            if 'foreground_preview' in row:
                mark['foreground_preview'] = _foreground_overlay(
                    row['foreground_preview'], mark['rejected_components']['search_box_px'])
            marks.append(mark)
    # A gallery may start after the tracker first accepted a smaller component.
    if first_smaller_frame is not None:
        for mark in marks:
            if mark['status'] == 'observed' and mark['frame_idx'] >= first_smaller_frame:
                mark['size_history_from_frame'] = first_smaller_frame
    overlay = {'kind': 'experimental_pixel_track_overlay',
            'tracker_report_sha256': hashlib.sha256(payload).hexdigest(),
            'source_sha256': report['source_sha256'], 'width': report['width'],
            'height': report['height'], 'clock': report['clock'],
            'timestamp_mode': report['timestamp_mode'],
            'source_pts_offset_s': report['source_pts_offset_s'],
            'method': report.get('method'), 'limitations': report.get('limitations'),
            'frames': marks}
    if 'merged_seed_preview' in report:
        overlay['merged_seed_preview'] = _merged_seed_overlay(
            report['merged_seed_preview'], report, manifest, review_dir, rgb_cache)
    return overlay
