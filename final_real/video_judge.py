import base64
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from .utils import extract_json_object


class VideoQualityFilter:
    def __init__(self, config: Dict[str, Any]):
        self.enabled = bool(config.get("enabled", True))
        self.min_frames = max(4, int(config.get("min_frames", 12)))
        self.max_eval_frames = max(8, int(config.get("max_eval_frames", 48)))
        self.min_motion_mean = float(config.get("min_motion_mean", 1.2))
        self.max_motion_cv = float(config.get("max_motion_cv", 1.8))
        self.max_jump_ratio = float(config.get("max_jump_ratio", 6.0))
        self.min_quality_score = float(config.get("min_quality_score", 0.15))

    def rank(self, video_paths: List[str]) -> List[Tuple[str, float, str]]:
        if not self.enabled:
            return [(p, 0.0, "disabled") for p in video_paths]
        scored = [(p, *self.score(p)) for p in video_paths]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def score(self, video_path: str) -> Tuple[float, str]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return -1.0, "open_failed"
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            frames_gray: List[np.ndarray] = []
            while len(frames_gray) < self.max_eval_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
                frames_gray.append(gray)
        finally:
            cap.release()

        if total_frames <= 0:
            total_frames = len(frames_gray)
        if total_frames < self.min_frames or len(frames_gray) < 2:
            return -1.0, "too_short"

        diffs = [float(np.mean(cv2.absdiff(frames_gray[i], frames_gray[i - 1]))) for i in range(1, len(frames_gray))]
        if not diffs:
            return -1.0, "no_motion_data"
        motion_mean = float(np.mean(diffs))
        motion_std = float(np.std(diffs))
        motion_cv = motion_std / max(motion_mean, 1e-6)
        jump_ratio = float(np.max(diffs)) / max(motion_mean, 1e-6)
        motion_score = float(np.clip((motion_mean - self.min_motion_mean) / 6.0, 0.0, 1.0))
        smooth_score = 1.0 - float(np.clip(motion_cv / max(self.max_motion_cv, 1e-6), 0.0, 1.0))
        jump_score = 1.0 - float(np.clip(jump_ratio / max(self.max_jump_ratio, 1e-6), 0.0, 1.0))
        score = 0.5 * motion_score + 0.35 * smooth_score + 0.15 * jump_score
        if motion_mean < self.min_motion_mean * 0.5:
            return score, "motion_too_small"
        if motion_cv > self.max_motion_cv * 1.3:
            return score, "speed_unstable"
        if jump_ratio > self.max_jump_ratio * 1.2:
            return score, "jump_detected"
        return score, "ok"


class QwenVideoJudge:
    """Qwen/DashScope video judge.

    Default mode sends sampled video frames as image data URIs. That avoids any
    need for OSS/public URLs and keeps this project independent from any simulator.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", True))
        self.select_top_k = max(1, int(self.config.get("select_top_k", 1)))
        self.require_pass = bool(self.config.get("require_pass", True))
        self.video_fps = max(1, int(self.config.get("video_fps", 2)))
        self.max_frames = max(1, int(self.config.get("max_frames", 16)))
        self.local_video_mode = str(self.config.get("local_video_mode", "frame_list")).strip().lower()
        self.api_key = str(self.config.get("dashscope_api_key", "") or os.getenv("DASHSCOPE_API_KEY", "")).strip()
        self.model = str(self.config.get("model", self.config.get("model_override", "qwen-vl-max-latest"))).strip()
        self.max_tokens = max(256, int(self.config.get("max_tokens", 1200)))
        self.temperature = float(self.config.get("temperature", 0.0))
        self.timeout_sec = max(1.0, float(self.config.get("timeout_sec", 180.0)))
        self.log_prompt = bool(self.config.get("log_prompt", False))
        weights = self.config.get("weights", {})
        if not isinstance(weights, dict):
            weights = {}
        self.w_tp = float(weights.get("task_performance", 1.4))
        self.w_as = float(weights.get("action_safety", 0.8))
        self.w_sc = float(weights.get("scene_consistency", 0.8))

    def rank(self, video_paths: List[str], instruction: str) -> List[str]:
        if not self.enabled or not video_paths:
            return video_paths[: self.select_top_k]
        if not self.api_key:
            print("[QwenVideoJudge] missing DASHSCOPE_API_KEY, fallback to prefilter order")
            return video_paths[: self.select_top_k]

        id_to_path: Dict[str, str] = {}
        candidate_ids: List[str] = []
        media_items: List[Any] = []
        evidence_lines: List[str] = []
        for idx, path in enumerate(video_paths, start=1):
            cid = f"candidate_{idx:03d}"
            candidate_ids.append(cid)
            id_to_path[cid] = path
            media = self._video_media(path)
            if media:
                media_items.append(media)
            evidence_lines.append(f"- {cid}: local_path={Path(path).resolve()}, mode={self.local_video_mode}")

        if not media_items:
            return video_paths[: self.select_top_k]

        prompt = self._build_prompt(candidate_ids, instruction)
        prompt = f"{prompt}\n\nCandidate mapping:\n" + "\n".join(evidence_lines)
        if self.log_prompt:
            print(f"[QwenVideoJudge] prompt >>>\n{prompt}\n<<<")

        try:
            text = self._call_dashscope(prompt, media_items)
            obj = extract_json_object(text)
            if obj is None:
                print("[QwenVideoJudge] failed to parse JSON, fallback to prefilter order")
                return video_paths[: self.select_top_k]
            return self._rank_from_response(obj, candidate_ids, id_to_path)
        except Exception as exc:
            print(f"[QwenVideoJudge] judge failed: {exc}")
            return video_paths[: self.select_top_k]

    def _build_prompt(self, candidate_ids: List[str], instruction: str) -> str:
        return (
            "You are a video quality ranking arbitrator and task verification expert.\n"
            f"You will review candidate navigation videos {candidate_ids}.\n"
            "All videos start from the same initial frame and are evaluated against the same instruction.\n"
            "Evaluate whether the generated future video preserves scene geometry, follows the navigation intent, "
            "has physically plausible first-person camera motion, and avoids impossible scene jumps.\n\n"
            f"Current instruction:\n{instruction}\n\n"
            "Return JSON only with this schema:\n"
            "{\n"
            "  \"scores\": [\n"
            "    {\"candidate_id\": \"candidate_001\", \"status\": \"pass\", "
            "\"task_performance\": 4.5, \"action_safety\": 4.2, "
            "\"scene_consistency\": 4.1, \"reason\": \"short explanation\"}\n"
            "  ],\n"
            "  \"best_candidate_id\": \"candidate_001\"\n"
            "}"
        )

    def _video_media(self, video_path: str) -> Any:
        if not Path(video_path).exists():
            return None
        if self.local_video_mode == "base64":
            return self._as_video_data_uri(video_path)
        if self.local_video_mode == "file_uri":
            return self._as_file_uri(video_path)
        return self._as_frame_data_uris(video_path, self.max_frames)

    def _call_dashscope(self, prompt: str, media_items: List[Any]) -> str:
        try:
            import dashscope
            from dashscope import MultiModalConversation
        except Exception as exc:
            raise RuntimeError("dashscope SDK is not installed; run: pip install dashscope") from exc

        dashscope.api_key = self.api_key
        content: List[Dict[str, Any]] = []
        for media in media_items:
            if isinstance(media, list):
                for frame_uri in media:
                    content.append({"image": frame_uri})
            else:
                item = {"video": media, "fps": self.video_fps}
                if self.local_video_mode != "frame_list":
                    item["max_frames"] = self.max_frames
                content.append(item)
        content.append({"text": prompt})

        kwargs = {
            "model": self.model,
            "api_key": self.api_key,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        executor = ThreadPoolExecutor(max_workers=1)
        start = time.time()
        try:
            future = executor.submit(MultiModalConversation.call, **kwargs)
            try:
                response = future.result(timeout=self.timeout_sec)
            except FutureTimeoutError as exc:
                future.cancel()
                raise TimeoutError(f"DashScope judge timed out after {self.timeout_sec:.0f}s") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        status_code = getattr(response, "status_code", None)
        if status_code is not None:
            try:
                if int(status_code) >= 400:
                    msg = getattr(response, "message", "") or getattr(response, "code", "") or "unknown error"
                    raise RuntimeError(f"DashScope judge failed ({status_code}): {msg}")
            except ValueError:
                pass
        text = self._extract_text(response)
        if not text:
            raise RuntimeError(f"DashScope judge returned empty text after {time.time() - start:.1f}s")
        return text

    def _rank_from_response(self, obj: Dict[str, Any], candidate_ids: List[str], id_to_path: Dict[str, str]) -> List[str]:
        raw_scores = obj.get("scores", [])
        if not isinstance(raw_scores, list):
            raw_scores = []
        score_map: Dict[str, Dict[str, Any]] = {}
        for item in raw_scores:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("candidate_id", "")).strip()
            if cid not in id_to_path:
                continue
            status = str(item.get("status", "fail")).strip().lower()
            is_pass = status.startswith("pass")
            tp = float(item.get("task_performance", 0.0))
            action_safety = float(item.get("action_safety", 0.0))
            scene_consistency = float(item.get("scene_consistency", 0.0))
            w_sum = self.w_tp + self.w_as + self.w_sc
            weighted = (self.w_tp * tp + self.w_as * action_safety + self.w_sc * scene_consistency) / max(w_sum, 1e-6)
            score_map[cid] = {"pass": is_pass, "weighted": weighted}

        for cid in candidate_ids:
            score_map.setdefault(cid, {"pass": False, "weighted": -1.0})
        best = str(obj.get("best_candidate_id", "")).strip()
        if best in score_map:
            score_map[best]["weighted"] = float(score_map[best]["weighted"]) + 1e-3

        ranked = sorted(candidate_ids, key=lambda cid: (1 if score_map[cid]["pass"] else 0, score_map[cid]["weighted"]), reverse=True)
        if self.require_pass:
            passed = [cid for cid in ranked if score_map[cid]["pass"]]
            chosen = (passed if passed else ranked)[: self.select_top_k]
        else:
            chosen = ranked[: self.select_top_k]
        preview = ", ".join(f"{cid}:{score_map[cid]['weighted']:.2f}({'pass' if score_map[cid]['pass'] else 'fail'})" for cid in ranked)
        print(f"[QwenVideoJudge] rank: {preview}")
        return [id_to_path[cid] for cid in chosen]

    @staticmethod
    def _as_file_uri(video_path: str) -> str:
        return "file://" + str(Path(video_path).resolve()).replace("\\", "/")

    @staticmethod
    def _as_video_data_uri(video_path: str) -> str:
        encoded = base64.b64encode(Path(video_path).read_bytes()).decode("ascii")
        return f"data:video/mp4;base64,{encoded}"

    @staticmethod
    def _as_frame_data_uris(video_path: str, max_frames: int) -> List[str]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            indices = sorted(set(np.linspace(0, max(0, total - 1), max(1, int(max_frames)), dtype=int).tolist())) if total > 0 else list(range(max_frames))
            out: List[str] = []
            for idx in indices:
                if total > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    out.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"))
            return out
        finally:
            cap.release()

    @staticmethod
    def _extract_text(response: Any) -> str:
        def read(obj: Any, key: str, default: Any = None) -> Any:
            return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

        output = read(response, "output")
        choices = read(output, "choices")
        if isinstance(choices, list) and choices:
            message = read(choices[0], "message")
            content = read(message, "content")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                texts = [read(x, "text", "") for x in content]
                texts = [x.strip() for x in texts if isinstance(x, str) and x.strip()]
                if texts:
                    return "\n".join(texts)
        for key in ("message", "text"):
            value = read(response, key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""
