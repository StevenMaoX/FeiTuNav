import base64
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from .utils import ensure_dir, now_ms_seed


class VideoGenerator:
    """Image-to-video service wrapper used by the real-frame pipeline."""

    def __init__(self, config: Dict[str, Any], base_dir: Path):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", True))
        self.provider = str(self.config.get("provider", "lightx2v_server")).strip().lower()
        self.base_url = str(self.config.get("base_url", "")).rstrip("/")
        self.endpoint = str(self.config.get("endpoint", "/v1/tasks/video"))
        self.model = str(self.config.get("model", ""))
        self.api_key = str(self.config.get("api_key", "") or os.getenv("VIDEO_API_KEY", "")).strip()
        self.timeout_sec = float(self.config.get("timeout_sec", 180.0))
        output_dir = Path(str(self.config.get("output_dir", "outputs/videos")))
        self.output_dir = output_dir if output_dir.is_absolute() else base_dir / output_dir
        self.mock_video_paths = self.config.get("mock_video_paths", [])
        self.extra_body = self.config.get("extra_body", {})
        self.parameters = self.config.get("parameters", {})
        self.poll_interval_sec = float(self.config.get("poll_interval_sec", 3.0))
        self.poll_timeout_sec = float(self.config.get("poll_timeout_sec", 900.0))
        self.submit_mode = str(self.config.get("submit_mode", "form")).strip().lower()
        self.status_url_template = str(self.config.get("task_status_url_template", "{base_url}/v1/tasks/{task_id}/status"))
        self.result_url_template = str(self.config.get("result_url_template", "{base_url}/v1/tasks/{task_id}/result"))
        self.save_result_path_template = str(self.config.get("save_result_path_template", "final_real_{seed}_{idx}.mp4"))
        self.ngrok_skip_browser_warning = bool(self.config.get("ngrok_skip_browser_warning", False))
        self.last_video_records: List[Dict[str, str]] = []

    def generate(self, image_b64: str, prompt: str, num_samples: int) -> List[str]:
        if not self.enabled:
            return []
        ensure_dir(self.output_dir)
        self.last_video_records = []

        mock_hits = self._resolve_mock_videos(num_samples)
        if mock_hits:
            for path in mock_hits:
                self._record(path, "")
            return mock_hits

        if not self.base_url:
            raise RuntimeError("video generator missing base_url")
        if self.provider in ("lightx2v", "lightx2v_server", "wan_lightx2v"):
            return self._generate_lightx2v(image_b64, prompt, num_samples)
        if self.provider in ("openai_compatible", "openai"):
            return self._generate_openai_compatible(image_b64, prompt, num_samples)
        if self.provider in ("dashscope", "dashscope_image2video"):
            return self._generate_dashscope(image_b64, prompt, num_samples)
        raise ValueError(f"unsupported video provider: {self.provider}")

    def get_source_url(self, local_path: str) -> str:
        target = os.path.normpath(local_path)
        for item in reversed(self.last_video_records):
            if os.path.normpath(item.get("local_path", "")) == target:
                return str(item.get("source_url", ""))
        return ""

    def _generate_lightx2v(self, image_b64: str, prompt: str, num_samples: int) -> List[str]:
        out: List[str] = []
        for idx in range(num_samples):
            seed = now_ms_seed(idx)
            task_id = self._lightx2v_create(image_b64, prompt, seed, idx)
            self._wait_task(task_id)
            path = self.output_dir / f"dream_{seed}_{idx}.mp4"
            result_url = self.result_url_template.format(base_url=self.base_url, task_id=task_id)
            self._download(result_url, path)
            out.append(str(path))
            self._record(str(path), result_url)
        return out

    def _lightx2v_create(self, image_b64: str, prompt: str, seed: int, idx: int) -> str:
        endpoint = self.endpoint or "/v1/tasks/video"
        if self.submit_mode == "form":
            url = self._join_url(self.base_url, endpoint.rstrip("/") + "/form")
            image_bytes = base64.b64decode(image_b64)
            files = {"image_file": (f"final_real_{seed}_{idx}.png", image_bytes, "image/png")}
            data = self._lightx2v_form(prompt, seed, idx)
            resp = requests.post(url, data=data, files=files, headers=self._headers(False), timeout=self.timeout_sec)
        else:
            url = self._join_url(self.base_url, endpoint)
            body = self._lightx2v_json(image_b64, prompt, seed, idx)
            resp = requests.post(url, json=body, headers=self._headers(True), timeout=self.timeout_sec)
        data = self._json(resp)
        if resp.status_code >= 400:
            raise RuntimeError(f"LightX2V create failed {resp.status_code}: {resp.text[:500]}")
        task_id = self._dig(data, ["data", "task_id"]) or data.get("task_id")
        if not task_id:
            raise RuntimeError(f"LightX2V did not return task_id: {data}")
        return str(task_id)

    def _lightx2v_form(self, prompt: str, seed: int, idx: int) -> Dict[str, str]:
        params = self.parameters if isinstance(self.parameters, dict) else {}
        return {
            "prompt": prompt,
            "save_result_path": self._format_save_path(seed, idx),
            "use_prompt_enhancer": str(bool(params.get("use_prompt_enhancer", self.config.get("use_prompt_enhancer", False)))).lower(),
            "negative_prompt": str(self.config.get("negative_prompt", "")),
            "num_fragments": str(int(params.get("num_fragments", self.config.get("num_fragments", 1)))),
            "infer_steps": str(int(params.get("infer_steps", self.config.get("infer_steps", 5)))),
            "target_video_length": str(int(params.get("target_video_length", self.config.get("target_video_length", 81)))),
            "seed": str(seed),
            "video_duration": str(int(params.get("video_duration", self.config.get("video_duration", 5)))),
            "target_fps": str(int(params.get("target_fps", self.config.get("target_fps", 16)))),
        }

    def _lightx2v_json(self, image_b64: str, prompt: str, seed: int, idx: int) -> Dict[str, Any]:
        params = self.parameters if isinstance(self.parameters, dict) else {}
        body: Dict[str, Any] = {
            "prompt": prompt,
            "image_path": image_b64,
            "save_result_path": self._format_save_path(seed, idx),
            "use_prompt_enhancer": bool(params.get("use_prompt_enhancer", self.config.get("use_prompt_enhancer", False))),
            "negative_prompt": str(self.config.get("negative_prompt", "")),
            "num_fragments": int(params.get("num_fragments", self.config.get("num_fragments", 1))),
            "infer_steps": int(params.get("infer_steps", self.config.get("infer_steps", 5))),
            "target_video_length": int(params.get("target_video_length", self.config.get("target_video_length", 81))),
            "seed": seed,
            "video_duration": int(params.get("video_duration", self.config.get("video_duration", 5))),
            "target_fps": int(params.get("target_fps", self.config.get("target_fps", 16))),
        }
        if isinstance(self.extra_body, dict):
            body.update(self.extra_body)
        return body

    def _generate_openai_compatible(self, image_b64: str, prompt: str, num_samples: int) -> List[str]:
        out: List[str] = []
        for idx in range(num_samples):
            seed = now_ms_seed(idx)
            body = dict(self.extra_body) if isinstance(self.extra_body, dict) else {}
            body[str(self.config.get("model_field", "model"))] = self.model
            body[str(self.config.get("prompt_field", "prompt"))] = prompt
            body[str(self.config.get("image_field", "image"))] = image_b64
            body[str(self.config.get("seed_field", "seed"))] = seed
            resp = requests.post(self._join_url(self.base_url, self.endpoint), json=body, headers=self._headers(True), timeout=self.timeout_sec)
            resp.raise_for_status()
            path, source_url = self._save_video_item(resp.json(), seed, idx)
            out.append(path)
            self._record(path, source_url)
        return out

    def _generate_dashscope(self, image_b64: str, prompt: str, num_samples: int) -> List[str]:
        out: List[str] = []
        for idx in range(num_samples):
            seed = now_ms_seed(idx)
            body = {
                "model": self.model,
                "input": {"img_url": f"data:image/png;base64,{image_b64}", "prompt": prompt},
                "parameters": dict(self.parameters) if isinstance(self.parameters, dict) else {},
            }
            body["parameters"]["seed"] = seed
            headers = self._headers(True)
            headers["X-DashScope-Async"] = str(self.config.get("async_header_value", "enable"))
            resp = requests.post(self._join_url(self.base_url, self.endpoint), json=body, headers=headers, timeout=self.timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            task_id = self._dig(data, ["output", "task_id"]) or self._dig(data, ["data", "task_id"]) or data.get("task_id")
            task_data = self._wait_task(str(task_id)) if task_id else data
            video_url = self._extract_video_url(task_data) or self._extract_video_url(data)
            if not video_url:
                raise RuntimeError(f"DashScope did not return video url: {task_data}")
            path = self.output_dir / f"dream_{seed}_{idx}.mp4"
            self._download(video_url, path)
            out.append(str(path))
            self._record(str(path), video_url)
        return out

    def _wait_task(self, task_id: str) -> Dict[str, Any]:
        status_url = self.status_url_template.format(base_url=self.base_url, task_id=task_id)
        start = time.time()
        while True:
            if time.time() - start > self.poll_timeout_sec:
                raise TimeoutError(f"video task timed out: {task_id}")
            resp = requests.get(status_url, headers=self._headers(False), timeout=self.timeout_sec)
            data = self._json(resp)
            if resp.status_code >= 400:
                raise RuntimeError(f"task polling failed {resp.status_code}: {resp.text[:500]}")
            status = str(self._dig(data, ["output", "task_status"]) or data.get("status") or data.get("task_status") or "").upper()
            if status in ("COMPLETED", "SUCCEEDED", "SUCCESS"):
                return data
            if status in ("FAILED", "CANCELLED", "CANCELED", "EXPIRED"):
                raise RuntimeError(f"video task failed: {task_id}, status={status}, data={data}")
            time.sleep(self.poll_interval_sec)

    def _download(self, url: str, path: Path) -> None:
        ensure_dir(path.parent)
        resp = requests.get(url, headers=self._headers(False), timeout=self.timeout_sec, stream=True)
        if resp.status_code >= 400:
            raise RuntimeError(f"video download failed {resp.status_code}: {resp.text[:500]}")
        with path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    def _save_video_item(self, data: Dict[str, Any], seed: int, idx: int) -> Tuple[str, str]:
        items = []
        for key in ("data", "videos", "results"):
            value = data.get(key)
            if isinstance(value, list):
                items.extend([x for x in value if isinstance(x, dict)])
        if not items and isinstance(data.get("video"), dict):
            items.append(data["video"])
        if not items and any(k in data for k in ("url", "b64_json", "base64")):
            items.append(data)
        if not items:
            raise RuntimeError(f"no video item in response: {data}")

        path = self.output_dir / f"dream_{seed}_{idx}.mp4"
        item = items[0]
        if "url" in item:
            self._download(str(item["url"]), path)
            return str(path), str(item["url"])
        encoded = item.get("b64_json") or item.get("base64")
        if encoded:
            ensure_dir(path.parent)
            path.write_bytes(base64.b64decode(str(encoded)))
            return str(path), ""
        raise RuntimeError(f"unsupported video response item: {item}")

    def _resolve_mock_videos(self, num_samples: int) -> List[str]:
        if not isinstance(self.mock_video_paths, list):
            return []
        out = []
        for raw in self.mock_video_paths:
            path = Path(str(raw))
            if path.exists():
                out.append(str(path.resolve()))
        return out[: max(1, int(num_samples))]

    def _record(self, local_path: str, source_url: str) -> None:
        self.last_video_records.append({"local_path": os.path.normpath(local_path), "source_url": source_url or ""})

    def _format_save_path(self, seed: int, idx: int) -> str:
        try:
            return self.save_result_path_template.format(seed=seed, idx=idx)
        except Exception:
            return f"final_real_{seed}_{idx}.mp4"

    def _headers(self, content_type: bool = True) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if content_type:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.ngrok_skip_browser_warning:
            headers["ngrok-skip-browser-warning"] = "1"
        return headers

    @staticmethod
    def _extract_video_url(data: Dict[str, Any]) -> str:
        for path in (["output", "video_url"], ["output", "results", "video_url"], ["data", "video_url"], ["url"]):
            value = VideoGenerator._dig(data, path)
            if isinstance(value, str) and value:
                return value
        output = data.get("output", {})
        if isinstance(output, dict) and isinstance(output.get("results"), list):
            for item in output["results"]:
                if isinstance(item, dict):
                    for key in ("video_url", "url", "output_url"):
                        if isinstance(item.get(key), str):
                            return item[key]
        return ""

    @staticmethod
    def _join_url(base: str, endpoint: str) -> str:
        if endpoint.startswith("http://") or endpoint.startswith("https://"):
            return endpoint
        return base.rstrip("/") + "/" + endpoint.lstrip("/")

    @staticmethod
    def _json(resp: requests.Response) -> Dict[str, Any]:
        try:
            data = resp.json()
            return data if isinstance(data, dict) else {"raw": data}
        except Exception:
            return {"raw_text": resp.text}

    @staticmethod
    def _dig(obj: Any, path: List[str]) -> Any:
        cur = obj
        for key in path:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(key)
        return cur
