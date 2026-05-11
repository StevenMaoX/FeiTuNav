import argparse
from pathlib import Path
from typing import Any, Dict, List

from .frame_sampler import VideoFrameSampler
from .image_source import build_image_source
from .pose_clients import Moge2Client, Pi3Client, export_camera_matrices
from .utils import ensure_dir, image_rgb_to_base64, load_json, write_json
from .video_generator import VideoGenerator
from .video_judge import QwenVideoJudge, VideoQualityFilter
from .visualize import render_pose_summary


DEFAULT_PROMPT = (
    "Generate a realistic future navigation video conditioned on the given starting image.\n\n"
    "Primary instruction:\n{instruction}\n\n"
    "Viewpoint constraints:\n"
    "- Keep a first-person onboard camera perspective.\n"
    "- Preserve the scene layout and object identities from the input frame.\n"
    "- Use smooth physically plausible motion and avoid impossible camera jumps.\n"
    "- Do not add new objects or remove existing objects.\n"
)


class FirstFramePosePipeline:
    def __init__(self, config: Dict[str, Any], project_dir: Path):
        self.config = config
        self.project_dir = project_dir
        self.output_dir = self._resolve_output_dir(config.get("output_dir", "outputs/runs"))
        self.num_samples = max(1, int(config.get("num_samples", 2)))
        self.instruction = str(config.get("instruction", "")).strip()
        if not self.instruction:
            raise ValueError("config.instruction is required")
        self.video_prompt_template = str(config.get("video_prompt_template", DEFAULT_PROMPT))
        self.video_negative_prompt = str(config.get("video_negative_prompt", "")).strip()
        self.scale_image_source = str(config.get("scale_image_source", "video_first_frame")).strip().lower()

        self.image_source = build_image_source(config.get("image_source", {}), project_dir)
        self.video_generator = VideoGenerator(config.get("video_sampling", {}), project_dir)
        self.quality_filter = VideoQualityFilter(config.get("video_quality_filter", {}))
        self.video_judge = QwenVideoJudge(config.get("video_judge", {}))
        frame_cfg = config.get("frame_sampling", {})
        self.frame_sampler = VideoFrameSampler(
            num_frames=int(frame_cfg.get("num_frames", 8)),
            save_debug_frames=bool(frame_cfg.get("save_debug_frames", False)),
            debug_dir=str(self._resolve_output_dir(frame_cfg.get("debug_dir", "outputs/frames"))),
        )
        self.pi3 = Pi3Client(config.get("pi3", {}))
        self.moge2 = Moge2Client(config.get("moge2", {}))

    def run(self) -> List[Path]:
        ensure_dir(self.output_dir)
        packet = self.image_source.capture()
        start_image_b64 = image_rgb_to_base64(packet.image_rgb, ext=".png")
        prompt = self._compose_video_prompt()

        print(f"[finalReal] image source: {packet.source_type} {packet.source_uri}")
        print(f"[finalReal] generating {self.num_samples} future video(s)")
        videos = self.video_generator.generate(start_image_b64, prompt, self.num_samples)
        if not videos:
            raise RuntimeError("video generation returned no videos")

        videos = self._select_videos(videos)
        print(f"[finalReal] selected {len(videos)} video(s): {[Path(v).name for v in videos]}")

        result_paths: List[Path] = []
        for idx, video_path in enumerate(videos, start=1):
            prefix = f"candidate_{idx:03d}"
            frames = self.frame_sampler.sample(video_path)
            if len(frames) < 2:
                raise RuntimeError(f"too few sampled frames from {video_path}: {len(frames)}")

            print(f"[finalReal] PI3 decode: {Path(video_path).name}, sampled_frames={len(frames)}")
            pi3_json = self.pi3.decode(video_path=video_path, frames_rgb=frames, instruction=self.instruction)
            waypoints, yaws, scale_hint = self.pi3.waypoints_from_response(pi3_json)
            if len(waypoints) < 2:
                raise RuntimeError(f"PI3 did not return usable waypoints/camera poses for {video_path}")
            if pi3_json.get("scale_hint") is None and scale_hint is not None:
                pi3_json["scale_hint"] = scale_hint
            if pi3_json.get("yaw_deg") is None:
                pi3_json["yaw_deg"] = yaws
            if pi3_json.get("waypoints_norm") is None:
                pi3_json["waypoints_norm"] = waypoints

            scale_image = self._choose_scale_image(start_image_rgb=packet.image_rgb, sampled_frames=frames)
            print(f"[finalReal] MoGe2 scale: {Path(video_path).name}")
            moge_json = self.moge2.estimate(
                waypoints_norm=waypoints,
                instruction=self.instruction,
                image_rgb=scale_image,
                scale_hint=scale_hint,
                pi3_depth_npz_b64=pi3_json.get("pi3_depth_npz_b64"),
            )

            result = {
                "source_image": {
                    "type": packet.source_type,
                    "uri": packet.source_uri,
                },
                "instruction": self.instruction,
                "video_path": str(Path(video_path).resolve()),
                "sampled_frame_count": len(frames),
                "pi3": {
                    "endpoint": self.pi3.endpoint,
                    "json": pi3_json,
                },
                "moge2": {
                    "endpoint": self.moge2.endpoint,
                    "json": moge_json,
                },
                "waypoints_used_for_moge2": waypoints,
            }
            raw_path = self.output_dir / f"{prefix}_pi3_moge2_raw.json"
            write_json(raw_path, result)
            export_camera_matrices(result, self.output_dir / f"{prefix}_export", prefix)
            if bool(self.config.get("visualize", True)):
                render_pose_summary(result, self.output_dir / f"{prefix}_pose_summary.png")
            result_paths.append(raw_path)
        return result_paths

    def _select_videos(self, videos: List[str]) -> List[str]:
        ranked = self.quality_filter.rank(videos)
        if self.quality_filter.enabled:
            preview = ", ".join(f"{Path(p).name}:{score:.2f}({reason})" for p, score, reason in ranked)
            print(f"[finalReal] quality rank: {preview}")
            selected = [p for p, score, _ in ranked if score >= self.quality_filter.min_quality_score]
            if not selected:
                selected = [p for p, _, _ in ranked]
        else:
            selected = [p for p, _, _ in ranked]
        return self.video_judge.rank(selected, self.instruction)

    def _compose_video_prompt(self) -> str:
        prompt = self.video_prompt_template.replace("{instruction}", self.instruction)
        if self.video_negative_prompt:
            prompt = f"{prompt}\nNegative constraints: {self.video_negative_prompt}"
        return prompt.strip()

    def _choose_scale_image(self, start_image_rgb: Any, sampled_frames: List[Any]) -> Any:
        if self.scale_image_source == "start_frame":
            return start_image_rgb
        if self.scale_image_source == "video_last_frame" and sampled_frames:
            return sampled_frames[-1]
        return sampled_frames[0] if sampled_frames else start_image_rgb

    def _resolve_output_dir(self, value: Any) -> Path:
        path = Path(str(value))
        if not path.is_absolute():
            path = self.project_dir / path
        return path.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run first-frame -> future video -> Qwen judge -> PI3+MoGe2 pose pipeline.")
    parser.add_argument("--config", default="configs/pipeline.example.json", help="Pipeline JSON config")
    parser.add_argument("--instruction", default="", help="Override instruction in config")
    parser.add_argument("--image", default="", help="Override image_source.path for image_file mode")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (project_dir / config_path).resolve()
    config = load_json(config_path)
    if args.instruction:
        config["instruction"] = args.instruction
    if args.image:
        image_source = dict(config.get("image_source", {}))
        image_source["type"] = "image_file"
        image_source["path"] = args.image
        config["image_source"] = image_source

    pipeline = FirstFramePosePipeline(config, project_dir)
    result_paths = pipeline.run()
    print("[finalReal] result json:")
    for path in result_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
