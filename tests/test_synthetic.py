import json

import cv2
import numpy as np
import pytest

from juggletrack.data.dataset import assemble_dataset
from juggletrack.data.synthetic import (
    SceneConfig, _exposure_track, _integrate_exposure, generate_scene, main, render_frame,
)
from juggletrack.detect.fake import FakeDetector
from juggletrack.pipeline.offline import load_detections_jsonl


def test_masks_are_visible_after_depth_clipping_and_foreground():
    bg = np.zeros((40, 60, 3), dtype=np.uint8)
    # First disk fully hidden by second; third clipped by the image edge;
    # foreground removes the right half of the second disk.
    _, mask, labels = render_frame(bg, {1: (.5, .5), 2: (.5, .5), 3: (0, .2)},
                                   radius=6, occluder=(.5, .3, .7, .7))
    assert {lb['instance_id'] for lb in labels} == {2, 3}
    assert not np.any(mask[:, 30:42][12:28])
    for label in labels:
        ys, xs = np.where(mask == label['instance_id'])
        assert label['area'] == len(xs)
        assert label['bbox'] == [int(xs.min()), int(ys.min()),
                                  int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1]
    assert labels[0]['bbox'][2] == 6  # visible half, not full 13-pixel disk
    assert labels[1]['bbox'][0] == 0


def test_generated_masks_labels_and_replay_agree(tmp_path):
    config = SceneConfig(width=80, height=60, frames=4, radius=3,
                         occluder=(.44, .6, .57, .8))
    source = tmp_path / 'held'
    manifest = generate_scene(source, mode='held', seed=3, config=config)
    coco = json.loads((source / 'annotations.json').read_text())
    dets = load_detections_jsonl(source / 'detections.jsonl')
    # Center held ball is completely occluded on all four frames.
    assert manifest['n_boxes'] == 8
    assert len(dets) == 8
    fake = FakeDetector(dets)
    for image in coco['images']:
        frame = cv2.imread(str(source / 'images' / image['file_name']))
        mask = cv2.imread(str(source / image['mask_file']), cv2.IMREAD_UNCHANGED)
        labels = [a for a in coco['annotations'] if a['image_id'] == image['id']]
        predictions = fake.detect(frame, image['frame_idx'], image['t'])
        assert len(predictions) == len(labels)
        for label, d in zip(labels, predictions):
            ys, xs = np.where(mask == label['instance_id'])
            assert len(xs) == label['area']
            x, y, w, h = label['bbox']
            assert (d.x * 80, d.y * 60) == pytest.approx((x + w/2, y + h/2))
            assert len(xs) <= w*h


def test_seeded_sources_are_reproducible_and_negatives_survive_assembly(tmp_path):
    config = SceneConfig(width=64, height=48, frames=3, radius=3)
    sources = []
    for name, seed in [('a', 7), ('b', 7), ('c', 8)]:
        src = tmp_path / name
        generate_scene(src, mode='negative', seed=seed, config=config)
        sources.append(src)
    assert (sources[0] / 'images/frame_000000.jpg').read_bytes() == (
        sources[1] / 'images/frame_000000.jpg').read_bytes()
    assert (sources[0] / 'images/frame_000000.jpg').read_bytes() != (
        sources[2] / 'images/frame_000000.jpg').read_bytes()
    stats = assemble_dataset([sources[0], sources[2]], tmp_path / 'dataset')
    assert stats['n_train_images'] == stats['n_val_images'] == 3
    assert stats['n_train_boxes'] == stats['n_val_boxes'] == 0
    assert not set(stats['train_sources']) & set(stats['val_sources'])
    for label in (tmp_path / 'dataset/labels').rglob('*.txt'):
        assert not label.read_text().strip()
    with pytest.raises(ValueError, match='empty output'):
        generate_scene(sources[0], mode='negative', seed=7, config=config)


def test_cascade_has_airborne_visible_balls(tmp_path):
    src = tmp_path / 'cascade'
    manifest = generate_scene(src, mode='cascade', seed=0,
                   config=SceneConfig(width=80, height=60, frames=30, fps=15, radius=2))
    coco = json.loads((src / 'annotations.json').read_text())
    assert min(a['projected_center'][1] / 60 for a in coco['annotations']) < manifest['physics']['hand_y'] - 0.15
    assert not any(a['image_id'] == 1 for a in coco['annotations'])


def test_cli_generates_scene_split_manifest(tmp_path, monkeypatch):
    out = tmp_path / 'corpus'
    monkeypatch.setattr('sys.argv', ['synthetic', '--out', str(out), '--scenes', '3',
                                    '--frames', '2', '--width', '64', '--height', '48'])
    main()
    manifest = json.loads((out / 'manifest.json').read_text())
    assert [s['mode'] for s in manifest['scenes']] == ['cascade', 'held', 'negative']
    assert len(manifest['split']['val_sources']) == 1
    assert (out / 'dataset/data.yaml').exists()


@pytest.mark.parametrize('config', [SceneConfig(fps=float('nan')), SceneConfig(radius=0),
                                    SceneConfig(occluder=(.8, 0, .2, 1)),
                                    SceneConfig(noise=-1)])
def test_invalid_controls_rejected_before_writing(tmp_path, config):
    with pytest.raises(ValueError):
        generate_scene(tmp_path / 'bad', mode='held', seed=0, config=config)
    assert not (tmp_path / 'bad').exists()


def test_persistent_ball_id_through_rethrows(tmp_path):
    from juggletrack.sim import CascadeParams

    source = tmp_path / "cascade"
    config = SceneConfig(width=80, height=60, frames=120, fps=30, radius=2)
    manifest = generate_scene(source, mode="cascade", seed=11, config=config)
    params = CascadeParams(**manifest["physics"])
    annotations = json.loads((source / "annotations.json").read_text())["annotations"]
    for throw in (0, 1, 2, 3, 4, 5):
        launch = manifest["events"]["throw_times"][throw]
        frame = round((launch + 0.35 * params.flight_s) * config.fps)
        dt = frame / config.fps - launch
        center, = [a["projected_center"] for a in annotations
                   if a["image_id"] == frame + 1 and a["instance_id"] == throw % 3 + 1]
        x0, x1 = params.hand_x(throw % 2), params.hand_x(1 - throw % 2)
        assert center == pytest.approx(((x0 + (x1 - x0) * dt / params.flight_s) * config.width,
                                       (params.hand_y - params.v0*dt + params.g*dt**2/2) * config.height))


def test_drop_video_replays_using_normal_analyze_command(tmp_path):
    from typer.testing import CliRunner

    from juggletrack.cli import app
    from juggletrack.video.reader import VideoReader

    scene = tmp_path / "drop"
    config = SceneConfig(width=128, height=96, frames=150, fps=24, radius=2, video=True)
    manifest = generate_scene(scene, mode="drop", seed=17, config=config)
    with VideoReader(scene / "scene.mp4") as reader:
        assert len(list(reader.frames())) == config.frames
    assert manifest["events"]["missed_catch_t"] < manifest["events"]["floor_impact_t"] < 150/24
    replay = CliRunner().invoke(app, ["analyze", str(scene / "scene.mp4"), "--no-overlay",
                                      "--detections", str(scene / "detections.jsonl"),
                                      "--out", str(tmp_path / "review")])
    assert replay.exit_code == 0, replay.output
    assert json.loads((tmp_path / "review/analysis.json").read_text())["arcs"]


def test_short_drop_and_odd_video_fail_before_writing(tmp_path):
    for cfg in (SceneConfig(frames=2), SceneConfig(width=125, video=True)):
        with pytest.raises(ValueError):
            generate_scene(tmp_path / "bad", mode="drop", seed=1, config=cfg)
        assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("two_tone,motion_blur", [(False, False), (True, True)])
def test_same_throw_gives_no_image_cue_before_the_missed_catch(tmp_path, two_tone, motion_blur):
    # Same-seed pairs are a control for future-frame leakage in a warning model.
    config = SceneConfig(width=80, height=60, fps=24, frames=130, radius=2,
                         two_tone=two_tone, motion_blur=motion_blur)
    for case in ("cascade", "drop"):
        manifest = generate_scene(tmp_path / case, mode=case, seed=18, config=config)
        if case == "drop":
            missed_t = manifest["events"]["missed_catch_t"]
    frames = [sorted((tmp_path / case / "images").glob("*.jpg")) for case in ("cascade", "drop")]
    changed = [i for i, (a, b) in enumerate(zip(*frames, strict=True)) if a.read_bytes() != b.read_bytes()]
    assert changed and changed[0] / config.fps >= missed_t


def test_ball_color_backdrop_changes_only_images_and_rejects_bad_box(tmp_path):
    plain = SceneConfig(width=80, height=60, fps=30, frames=30, radius=3,
                        clutter=0, noise=0)
    patched = SceneConfig(width=80, height=60, fps=30, frames=30, radius=3,
                          clutter=0, noise=0, ball_color_backdrop=(.2, .2, .8, .8))
    a = generate_scene(tmp_path / "plain", mode="cascade", seed=17, config=plain)
    b = generate_scene(tmp_path / "patched", mode="cascade", seed=17, config=patched)
    assert a["events"] == b["events"]
    labels_a = json.loads((tmp_path / "plain/annotations.json").read_text())
    labels_b = json.loads((tmp_path / "patched/annotations.json").read_text())
    assert labels_a == labels_b
    assert sorted(p.name for p in (tmp_path / "plain/masks").glob("*.png")) == sorted(
        p.name for p in (tmp_path / "patched/masks").glob("*.png"))
    for mask_a, mask_b in zip(sorted((tmp_path / "plain/masks").glob("*.png")),
                              sorted((tmp_path / "patched/masks").glob("*.png")), strict=True):
        assert np.array_equal(cv2.imread(str(mask_a), cv2.IMREAD_UNCHANGED),
                              cv2.imread(str(mask_b), cv2.IMREAD_UNCHANGED))
    assert any(x.read_bytes() != y.read_bytes() for x, y in zip(
        sorted((tmp_path / "plain/images").glob("*.jpg")),
        sorted((tmp_path / "patched/images").glob("*.jpg")), strict=True))
    with pytest.raises(ValueError, match="ball-color backdrop"):
        SceneConfig(ball_color_backdrop=(.8, .2, .2, .8)).validate()


def test_two_tone_rotates_only_the_appearance():
    background = np.zeros((40, 60, 3), dtype=np.uint8)
    positions = {1: (.5, .5)}
    solid, mask, labels = render_frame(background, positions, radius=7)
    panels = []
    for angle in (0., np.pi):
        panel, panel_mask, panel_labels = render_frame(background, positions, radius=7, panel_angles={1: angle})
        assert panel_labels == labels
        np.testing.assert_array_equal(panel_mask, mask)
        np.testing.assert_array_equal(panel[mask == 0], solid[mask == 0])
        neutral = (np.ptp(panel, axis=2) == 0) & (mask == 1)
        assert .4 < neutral.sum() / (mask == 1).sum() < .6
        panels.append(neutral)
    assert not np.any(panels[0] & panels[1])


def test_exposure_preserves_visible_sweep_occlusion_and_instance_identity():
    background = np.zeros((24, 50, 3), dtype=np.uint8)

    def render(left, right):
        return render_frame(background, {1: (left, .5), 2: (right, .5), 3: (.9, .5)},
                            radius=2, occluder=(.82, .3, 1., .7))

    a, b = render(.2, .4), render(.4, .6)
    image, mask, labels = _integrate_exposure([a, a, b, b], {2: (.7, .5), 3: (.9, .5)})
    np.testing.assert_array_equal(image, np.rint((a[0].astype(float) + b[0]) / 2))
    assert set(np.unique(mask)) == {0, 1, 2}
    assert mask[12, 20] == 2  # the two balls contributed equally
    assert _integrate_exposure([a, b, b, b], {})[1][12, 20] == 1
    first, second = labels
    assert first['bbox'] == [8, 10, 5, 5]
    assert first['projected_center'] is None
    assert second['bbox'] == [18, 10, 15, 5]
    assert second['projected_center'] == [35., 12.]
    assert all(lb['area'] == int((mask == lb['instance_id']).sum()) for lb in labels)


def test_exposure_uses_the_same_scene_clock_and_scripted_events(tmp_path):
    controls = dict(width=80, height=60, fps=30, frames=120, radius=2)
    sharp = generate_scene(tmp_path / 'sharp', mode='drop', seed=12, config=SceneConfig(**controls))
    exposed = generate_scene(tmp_path / 'exposed', mode='drop', seed=12,
                             config=SceneConfig(**controls, two_tone=True, motion_blur=True))
    assert exposed['events'] == sharp['events']
    assert exposed['physics'] == sharp['physics']
    assert exposed['exposure']['duration_s'] == pytest.approx(1/30)
    labels = [json.loads((tmp_path / case / 'annotations.json').read_text()) for case in ('sharp', 'exposed')]
    assert labels[0]['images'] == labels[1]['images']
    assert any(a['bbox'][2] > 5 or a['bbox'][3] > 5 for a in labels[1]['annotations'])


@pytest.mark.parametrize('mode', ['held', 'cascade', 'negative'])
@pytest.mark.parametrize('blur', [False, True])
def test_exposure_tracks_do_not_change_images_masks_or_counts(tmp_path, mode, blur):
    controls = dict(width=80, height=60, frames=12, radius=2, motion_blur=blur)
    plain = generate_scene(tmp_path / 'plain', mode=mode, seed=9,
                           config=SceneConfig(**controls))
    tracked = generate_scene(tmp_path / 'tracked', mode=mode, seed=9,
                             config=SceneConfig(**controls, exposure_tracks=True))
    assert plain['n_boxes'] == tracked['n_boxes']
    for path in ['annotations.json', 'detections.jsonl',
                 'images/frame_000011.jpg', 'masks/frame_000011.png']:
        assert (tmp_path / 'plain' / path).read_bytes() == (tmp_path / 'tracked' / path).read_bytes()
    tracks = json.loads((tmp_path / 'tracked/exposure_tracks.json').read_text())['frames']
    assert len(tracks) == controls['frames']
    assert tracks[0]['start_t'] == tracks[0]['end_t'] == 0
    for row in tracks:
        assert row['start_t'] <= row['end_t']
        for ball in row['instances']:
            assert ball['sample_union_visible_area'] >= ball['assigned_mask_area']
            assert len(ball['samples']) == (4 if blur and row['image_id'] > 1 else 1)
    if mode == 'negative':
        assert all(row['instances'] == [] for row in tracks)
    if mode == 'held':
        assert tracked['exposure_tracks']['n_instances'] == 36
        # Held means carrying slowly, not zero image velocity.
        ball = tracks[-1]['instances'][0]
        if blur:
            assert ball['end']['visible_centroid'][0] > ball['start']['visible_centroid'][0]


def test_exposure_track_hidden_endpoints_are_not_invented(tmp_path):
    generate_scene(tmp_path, mode='held', seed=0, config=SceneConfig(
        width=100, height=80, frames=2, radius=2, fps=1,
        motion_blur=True, exposure_tracks=True, occluder=(.4, .6, .58, .8)))
    track = json.loads((tmp_path / 'exposure_tracks.json').read_text())['frames'][1]
    first = track['instances'][0]
    assert first['start']['visible_area'] > 0
    assert first['end']['visible_area'] == 0
    assert first['end']['visible_centroid'] is None
    assert first['end']['visible_bbox'] is None
    assert first['last_visible_sample'] is not None
    assert first['last_visible_sample']['t'] < track['end_t']


def test_exposure_tracks_preserve_contributors_that_lose_mask_arbitration():
    background = np.zeros((20, 20, 3), dtype=np.uint8)
    first = render_frame(background, {1: (.5, .5)}, radius=2)
    second = render_frame(background, {2: (.5, .5)}, radius=2)
    samples = [first, second, second, second]
    _, mask, _ = _integrate_exposure(samples, {})
    track = _exposure_track(
        samples=samples, steps=[1, 3, 5, 7], boundaries=[first, second],
        boundary_steps=[0, 8], positions_at=lambda _: {1: (.5, .5), 2: (.5, .5)},
        sample_fps=8, image_id=1, assigned_mask=mask)
    ball = track['instances'][0]
    assert ball['sample_union_visible_area'] == 13
    assert ball['assigned_mask_area'] == 0
    assert ball['start']['visible_centroid'] == [10., 10.]
    assert ball['end']['visible_centroid'] is None
    assert ball['first_visible_sample']['t'] == ball['last_visible_sample']['t'] == .125


def test_two_tone_ball_keeps_its_orientation_while_settled(tmp_path):
    scene = tmp_path / 'drop'
    generate_scene(scene, mode='drop', seed=17, config=SceneConfig(
        width=96, height=64, frames=160, fps=24, radius=3, two_tone=True, motion_blur=True))
    labels = json.loads((scene / 'annotations.json').read_text())['annotations']
    bbox, = [a['bbox'] for a in labels if a['image_id'] == 160 and a['projected_center'][1] > 56]
    x, y, w, h = bbox
    patches = []
    for idx in range(145, 160):
        frame = cv2.imread(str(scene / 'images' / f'frame_{idx:06d}.jpg'))
        patches.append(frame[y:y+h, x:x+w])
    assert all(np.array_equal(patches[0], patch) for patch in patches[1:])


@pytest.mark.parametrize('rgb', [(0, 0, 0), (231, 47, 19)])
def test_rgb_cli_preserves_geometry_and_records_color(tmp_path, monkeypatch, rgb):
    for name, extra in [('default', []), ('override', ['--ball-rgb', *map(str, rgb)])]:
        monkeypatch.setattr('sys.argv', [
            'synthetic', '--out', str(tmp_path / name), '--scenes', '2',
            '--modes', 'held', 'negative', '--width', '80', '--height', '60',
            '--frames', '3', '--seed', '17', *extra])
        main()
    for scene in ['scene_0000', 'scene_0001']:
        left = tmp_path / 'default' / 'sources' / scene
        right = tmp_path / 'override' / 'sources' / scene
        before = json.loads((left / 'manifest.json').read_text())
        after = json.loads((right / 'manifest.json').read_text())
        assert 'ball_rgb' not in before['config']
        assert after['config'].pop('ball_rgb') == list(rgb)
        assert before == after
        for file in ['annotations.json', 'detections.jsonl', 'masks/frame_000000.png']:
            assert (left / file).read_bytes() == (right / file).read_bytes()
        images_equal = (left / 'images/frame_000000.jpg').read_bytes() == (
            right / 'images/frame_000000.jpg').read_bytes()
        assert images_equal == (scene == 'scene_0001')
        if scene == 'scene_0000':
            frame = cv2.imread(str(right / 'images/frame_000000.jpg'))
            mask = cv2.imread(str(right / 'masks/frame_000000.png'), cv2.IMREAD_UNCHANGED)
            mean_bgr = frame[mask > 0].mean(axis=0)
            if rgb == (0, 0, 0):
                assert mean_bgr.max() < 35
            else:
                assert mean_bgr[2] > mean_bgr[1] > mean_bgr[0]


@pytest.mark.parametrize('channels', [['256', '0', '0'], ['-1', '0', '0'],
                                     ['1.5', '0', '0'], ['1', '2'], ['1', '2', '3', '4']])
def test_invalid_rgb_cli_rejected_before_writes(tmp_path, monkeypatch, channels):
    out = tmp_path / 'invalid'
    monkeypatch.setattr('sys.argv', ['synthetic', '--out', str(out), '--ball-rgb', *channels])
    with pytest.raises(SystemExit):
        main()
    assert not out.exists()


@pytest.mark.parametrize('rgb', [(0, 0), (1, 2, 3, 4), (0., 2, 3), (False, 2, 3),
                                 (-1, 2, 3), (0, 2, 256)])
def test_invalid_rgb_config_rejected_before_writes(tmp_path, rgb):
    out = tmp_path / 'invalid'
    with pytest.raises(ValueError, match='ball RGB'):
        generate_scene(out, mode='held', seed=0, config=SceneConfig(ball_rgb=rgb))
    assert not out.exists()


@pytest.mark.parametrize('two_tone', [False, True])
def test_rgb_changes_all_ball_base_colors_only(two_tone):
    bg = np.full((60, 80, 3), 100, dtype=np.uint8)
    positions = {1: (.2, .5), 2: (.5, .5), 3: (.8, .5)}
    kwargs = {'radius': 6, 'panel_angles': {i: 0 for i in positions} if two_tone else None}
    black, mask, labels = render_frame(bg, positions, ball_color_bgr=(0, 0, 0), **kwargs)
    red, red_mask, red_labels = render_frame(bg, positions, ball_color_bgr=(19, 47, 231), **kwargs)
    assert np.array_equal(mask, red_mask)
    assert labels == red_labels
    assert np.array_equal(black[mask == 0], red[mask == 0])
    for ball in positions:
        changed = np.any(black != red, axis=2) & (mask == ball)
        assert changed.any()
        assert np.all(red[changed, 2] > red[changed, 1])
        assert np.all(red[changed, 1] > red[changed, 0])
        if two_tone:
            white = (mask == ball) & ~changed
            assert white.any()
            assert np.all(black[white, 0] > 0)


@pytest.mark.parametrize('mode', ['cascade', 'drop', 'drop-continue', 'held', 'negative'])
def test_rgb_preserves_blur_sampling_and_mode_semantics(tmp_path, mode):
    controls = dict(width=80, height=60, frames=90, radius=2,
                    motion_blur=True, two_tone=True, exposure_tracks=True)
    before = generate_scene(tmp_path / 'before', mode=mode, seed=17,
                            config=SceneConfig(**controls))
    after = generate_scene(tmp_path / 'after', mode=mode, seed=17,
                           config=SceneConfig(**controls, ball_rgb=(0, 0, 0)))
    after['config'].pop('ball_rgb')
    assert before == after
    for file in ['annotations.json', 'detections.jsonl', 'exposure_tracks.json']:
        assert (tmp_path / 'before' / file).read_bytes() == (tmp_path / 'after' / file).read_bytes()
    for path in (tmp_path / 'before' / 'masks').iterdir():
        assert path.read_bytes() == (tmp_path / 'after' / 'masks' / path.name).read_bytes()


def test_rgb_backdrop_uses_overridden_bgr_shade(tmp_path):
    from juggletrack.data.synthetic import _background

    config = SceneConfig(width=80, height=60, clutter=0, noise=0,
                         ball_color_backdrop=(.2, .2, .8, .8))
    bg = _background(config, np.random.default_rng(0), ball_color_bgr=(20, 60, 200))
    assert tuple(bg[30, 40]) == (9, 27, 90)
