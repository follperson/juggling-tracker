"""Observe candidate lifecycle without allowing it to alter the live decisions."""
import json

from typer.testing import CliRunner

from juggletrack.cli import app
from juggletrack.pipeline.provisional_drop import ProvisionalDrops
from tests.helpers import cli_words


def candidate(t=1.0, x=0.5, arc_id=1):
    return dict(estimated_event_t=t, x=x, local_arc_id=arc_id, signals=['floor_descent', 'bounce'],
                support=dict(t_start=0.5, t_end=1.1, n_points=5))


def observe(p, seq, t, candidates, confirmations=(), phase='feed'):
    p.observe(dict(sequence=seq, candidates=candidates), confirmations,
              position=dict(state_t=t, frame_idx=seq * 5, clock_mode='file_pts', source_pts_s=t+1),
              phase=phase)


def test_actual_observation_time_persistence_retraction_and_unstable_arc_ids():
    p = ProvisionalDrops()
    observe(p, 1, 1.2, [candidate()])
    observe(p, 1, 1.23, [candidate()])  # intervening frame is not another analysis
    observe(p, 2, 1.5, [candidate(1.05, arc_id=99)])
    observe(p, 3, 1.7, [])
    transitions = p.report['transitions']
    assert [r['action'] for r in transitions] == ['start', 'update', 'retract']
    assert transitions[0]['state_t'] == 1.2 and transitions[0]['source_pts_s'] == 2.2
    assert transitions[0]['candidate']['estimated_event_t'] == 1.0
    assert transitions[1]['persistent']
    assert transitions[1]['candidate']['local_arc_id'] == 99
    assert p.report['episodes'][0]['observations'] == 2


def test_ambiguous_alignment_retracts_and_never_claims_ball_identity():
    p = ProvisionalDrops()
    observe(p, 1, 1.2, [candidate()])
    observe(p, 2, 1.4, [candidate(1.02), candidate(1.03, arc_id=2)])
    assert p.report['transitions'][1]['reason'] == 'ambiguous_alignment'
    assert len(p.report['episodes']) == 3
    observe(p, 3, 1.6, [], confirmations=(1.02,), phase='finalize')
    assert p.report['transitions'][-3]['action'] == 'unmatched_confirmation'
    assert p.report['transitions'][-3]['alignment'] == 'ambiguous'
    assert [r['action'] for r in p.report['transitions'][-2:]] == ['expire', 'expire']


def test_finalize_confirms_without_starting_new_warning():
    p = ProvisionalDrops()
    observe(p, 1, 1.2, [candidate()])
    observe(p, 2, 1.4, [candidate(), candidate(4)], confirmations=(1.0, 4), phase='finalize')
    assert len(p.report['episodes']) == 1
    assert p.report['episodes'][0]['status'] == 'confirm'
    assert p.report['transitions'][1]['finalized_only']
    assert p.report['transitions'][-1]['action'] == 'unmatched_confirmation'


def test_confirmed_candidate_does_not_start_again_from_aging_window():
    p = ProvisionalDrops()
    observe(p, 1, 1.2, [candidate()], confirmations=(1.,))
    observe(p, 2, 1.4, [candidate()], confirmations=(1.,))
    assert [r['action'] for r in p.report['transitions']] == ['start', 'confirm']


def test_cli_requires_timeline():
    result = CliRunner().invoke(app, ['live', '0', '--provisional-drops'])
    assert result.exit_code == 2 and 'requires --drop-timeline' in cli_words(result.output)


def test_actual_cli_preserves_feed_and_final_counts(tmp_path):
    from juggletrack.sim import simulate_cascade
    from tests.helpers import write_test_video
    sim = simulate_cascade(n_throws=10, drop_at_throw=7, fps=30, seed=2)
    video = tmp_path / 'source.mp4'
    write_test_video(video, n_frames=max(d.frame_idx for d in sim.detections) + 1, fps=30)
    detections = tmp_path / 'detections.jsonl'
    detections.write_text(''.join(d.model_dump_json() + '\n' for d in sim.detections))
    reports = []
    for experimental in (False, True):
        path = tmp_path / f'{experimental}.json'
        result = CliRunner().invoke(app, ['live', str(video), '--detections', str(detections),
            '--no-display', '--drop-timeline', str(path)] + (['--provisional-drops'] if experimental else []))
        assert result.exit_code == 0, result.output
        reports.append(json.loads(path.read_text()))
    a, b = reports
    assert a['confirmations'] == b['confirmations']
    assert a['hud_drop_changes'] == b['hud_drop_changes']
    assert a['final_drops_total'] == b['final_drops_total'] > 0
    assert 'provisional' not in a
    assert b['provisional']['snapshots'] and b['provisional']['episodes']
    assert any(r['action'] == 'start' for r in b['provisional']['transitions'])
