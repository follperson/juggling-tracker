"""Generate paired scenes and run rendered-occlusion identity controls privately."""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

from juggletrack.data.synthetic import SceneConfig, generate_scene
from juggletrack.eval.synthetic_occlusion import score_synthetic_occlusion


def run(out: Path, seeds: list[int]):
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a new or empty private output directory")
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for seed in seeds:
        root = out / f"seed{seed}"
        center_x = .5
        for kind in ("clean", "occluded"):
            scene_manifest = generate_scene(root / kind, mode="cascade", seed=seed, config=SceneConfig(
                width=160, height=120, fps=30, frames=150, radius=3, video=True,
                occluder=(center_x-.04, .30, center_x+.04, .78) if kind == "occluded" else None))
            center_x = scene_manifest["physics"]["center_x"]
        clean, masked = root / "clean", root / "occluded"
        scene = json.loads((masked / "manifest.json").read_text())
        coco = json.loads((masked / "annotations.json").read_text())
        source = dict(source_sha256=scene["video_sha256"], width=160, height=120,
                      clock="session_seconds_zero_at_first_source_pts")
        oracle = dict(schema_version=1, purpose="review_identities_not_catch_events",
                      meta=dict(source_video=source), points=[])
        for a in coco["annotations"]:
            i = a["image_id"] - 1
            x, y, w, h = a["bbox"]
            oracle["points"].append(dict(frame_idx=i, t=i/30, track_id=a["instance_id"],
                                         x=(x+w/2)/160, y=(y+h/2)/120))
        oracle_path = root / "oracle.json"
        oracle_path.write_text(json.dumps(oracle))
        reference = score_synthetic_occlusion(clean, masked, oracle_path)
        eligible = [r for r in reference["intervals"] if r["status"] == "same_ball"]
        full_by_frame = {}
        for a in coco["annotations"]:
            if a["area"] == 29:  # Complete radius-three disc.
                full_by_frame.setdefault(a["image_id"]-1, []).append(a["instance_id"])
        target = next((r for r in eligible if any(
            ball != r["ball_id"] for ball in full_by_frame.get(r["post"]["frame_idx"], []))), None)
        if target is None:
            raise ValueError("seed has no eligible gap with a post-gap competing prop")
        switched = copy.deepcopy(oracle)
        post = target["post"]["frame_idx"]
        competitor = next(p["track_id"] for p in switched["points"]
                          if p["frame_idx"] == post and p["track_id"] != target["ball_id"]
                          and p["track_id"] in full_by_frame[post])
        for p in switched["points"]:
            if p["frame_idx"] == post:
                if p["track_id"] == target["ball_id"]:
                    p["track_id"] = competitor
                elif p["track_id"] == competitor:
                    p["track_id"] = target["ball_id"]
        (root / "switched.json").write_text(json.dumps(switched))
        paths = {"oracle": oracle_path, "switched": root / "switched.json"}
        for method in ("motion", "nearest"):
            for gap in (.2, .6):
                name = f"{method}-{gap}"
                paths[name] = root / f"{name}.json"
                subprocess.run([sys.executable, "-m", "juggletrack", "tracks",
                                str(masked / "detections.jsonl"), "--video", str(masked / "scene.mp4"),
                                "--method", method, "--max-gap-s", str(gap),
                                "--out", str(paths[name])], check=True)
        counts = {}
        for name, path in paths.items():
            report = score_synthetic_occlusion(clean, masked, path)
            (root / f"{name}-score.json").write_text(json.dumps(report, indent=2) + "\n")
            counts[name] = report["counts"]
            if name == "switched":
                assert any(r["ball_id"] == target["ball_id"] and r.get("post") == target["post"]
                           and r["status"] == "identity_switch" for r in report["intervals"])
        summaries.append(dict(seed=seed, counts=counts, switched_control=dict(
            ball_id=target["ball_id"], competitor_id=competitor, post=target["post"])))
    summary = dict(metric="paired_rendered_occlusion_identity", seeds=summaries,
                   proposal_origin="renderer_visible_bbox_not_learned_detector",
                   controls="oracle persistent IDs; two IDs exchanged on one post-gap source frame",
                   settings=dict(frames=150, fps=30, width=160, height=120, radius=3,
                                 occluder="[scene center_x minus .04, .30, center_x plus .04, .78]", radius_px=3),
                   limitations="Synthetic association diagnostic; no human hand or real-video evidence")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 18, 19])
    args = parser.parse_args()
    run(args.out, args.seeds)
