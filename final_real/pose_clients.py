import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from .utils import finite_float, image_rgb_to_base64


class Pi3Client:
    def __init__(self, config: Dict[str, Any]):
        self.config = config or {}
        self.endpoint = str(self.config.get("endpoint", "")).strip()
        self.api_key = str(self.config.get("api_key", "")).strip()
        self.timeout_sec = float(self.config.get("timeout_sec", 60.0))
        self.target_waypoints = int(self.config.get("target_waypoints", self.config.get("default_waypoints", 6)))
        self.return_fields = self.config.get(
            "return_fields",
            ["waypoints_norm", "yaw_deg", "camera_poses", "scale_hint", "pi3_depth_npz_b64"],
        )
        self.remote_accept_raw_pose = bool(self.config.get("remote_accept_raw_pose", True))
        self.pose_stride = max(1, int(self.config.get("pose_stride", 1)))
        self.pose_min_translation = float(self.config.get("pose_min_translation", 0.02))
        self.normalize_pose_waypoints = bool(self.config.get("normalize_pose_waypoints", False))
        self.max_waypoints_from_pose = max(2, int(self.config.get("max_waypoints_from_pose", self.target_waypoints)))
        self.ngrok_skip_browser_warning = bool(self.config.get("ngrok_skip_browser_warning", False))

    def decode(self, video_path: str, frames_rgb: List[np.ndarray], instruction: str) -> Dict[str, Any]:
        if not self.endpoint:
            raise RuntimeError("pi3.endpoint is required")
        body: Dict[str, Any] = {
            "instruction": instruction,
            "video_path": str(video_path),
            "frames_b64": [image_rgb_to_base64(frame, ext=".jpg") for frame in frames_rgb],
            "target_waypoints": self.target_waypoints,
            "return_fields": self.return_fields,
        }
        if self.config.get("save_point_cloud", False):
            body["save_point_cloud"] = True
            if self.config.get("point_cloud_filename"):
                body["point_cloud_filename"] = str(self.config.get("point_cloud_filename"))

        resp = requests.post(self.endpoint, json=body, headers=self._headers(), timeout=self.timeout_sec)
        data = self._safe_json(resp)
        if resp.status_code >= 400:
            raise RuntimeError(f"pi3 request failed {resp.status_code}: {resp.text[:500]}")
        if not isinstance(data, dict):
            raise RuntimeError("pi3 response is not a JSON object")
        return data

    def waypoints_from_response(self, data: Dict[str, Any]) -> Tuple[List[List[float]], List[float], Optional[float]]:
        if self.remote_accept_raw_pose:
            poses = camera_poses_array(data)
            if poses is not None:
                waypoints, yaws, scale_hint = camera_poses_to_waypoints(
                    poses,
                    pose_stride=self.pose_stride,
                    pose_min_translation=self.pose_min_translation,
                    normalize=self.normalize_pose_waypoints,
                    max_waypoints=self.max_waypoints_from_pose,
                )
                if len(waypoints) >= 2:
                    return waypoints, yaws, scale_hint
        waypoints = normalize_waypoints(data.get("waypoints_norm", []))
        yaws = normalize_yaws(data.get("yaw_deg", []), len(waypoints))
        scale_hint = data.get("scale_hint")
        return waypoints, yaws, finite_float(scale_hint, 0.0) if scale_hint is not None else None

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.ngrok_skip_browser_warning:
            headers["ngrok-skip-browser-warning"] = "1"
        return headers

    @staticmethod
    def _safe_json(resp: requests.Response) -> Dict[str, Any]:
        try:
            obj = resp.json()
            return obj if isinstance(obj, dict) else {"raw": obj}
        except Exception:
            return {"raw_text": resp.text}


class Moge2Client:
    def __init__(self, config: Dict[str, Any]):
        self.config = config or {}
        self.endpoint = str(self.config.get("endpoint", "")).strip()
        self.api_key = str(self.config.get("api_key", "")).strip()
        self.timeout_sec = float(self.config.get("timeout_sec", 30.0))
        self.send_image_b64 = bool(self.config.get("send_image_b64", True))
        self.send_desired_distance = bool(self.config.get("send_desired_distance", True))
        self.send_instruction = bool(self.config.get("send_instruction", True))
        self.ngrok_skip_browser_warning = bool(self.config.get("ngrok_skip_browser_warning", False))

    def estimate(
        self,
        waypoints_norm: List[List[float]],
        instruction: str,
        image_rgb: Optional[np.ndarray] = None,
        scale_hint: Optional[float] = None,
        pi3_depth_npz_b64: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.endpoint:
            raise RuntimeError("moge2.endpoint is required")
        body: Dict[str, Any] = {"waypoints_norm": waypoints_norm}
        if self.send_desired_distance:
            body["desired_distance_m"] = estimate_desired_distance(waypoints_norm)
        if self.send_instruction and instruction:
            body["instruction"] = instruction
        if scale_hint is not None and scale_hint > 0:
            body["scale_hint"] = float(scale_hint)
        if pi3_depth_npz_b64:
            body["pi3_depth_npz_b64"] = pi3_depth_npz_b64
        if self.send_image_b64 and image_rgb is not None:
            body["image_b64"] = image_rgb_to_base64(image_rgb, ext=".png")

        resp = requests.post(self.endpoint, json=body, headers=self._headers(), timeout=self.timeout_sec)
        data = self._safe_json(resp)
        if resp.status_code >= 400:
            raise RuntimeError(f"moge2 request failed {resp.status_code}: {resp.text[:500]}")
        return data

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.ngrok_skip_browser_warning:
            headers["ngrok-skip-browser-warning"] = "1"
        return headers

    @staticmethod
    def _safe_json(resp: requests.Response) -> Dict[str, Any]:
        try:
            obj = resp.json()
            return obj if isinstance(obj, dict) else {"raw": obj}
        except Exception:
            return {"raw_text": resp.text}


def camera_poses_array(data: Dict[str, Any]) -> Optional[np.ndarray]:
    value = data.get("camera_poses")
    if value is None and isinstance(data.get("output"), dict):
        value = data["output"].get("camera_poses")
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 3 or arr.shape[1:] != (4, 4) or arr.shape[0] < 2:
            return None
        return arr
    except Exception:
        return None


def camera_poses_to_waypoints(
    poses: np.ndarray,
    pose_stride: int = 1,
    pose_min_translation: float = 0.02,
    normalize: bool = False,
    max_waypoints: int = 8,
) -> Tuple[List[List[float]], List[float], Optional[float]]:
    # PI3 returns OpenCV C2W camera poses. Convert camera centers to a local
    # navigation frame: x=forward, y=right, z=up, with the first frame as origin.
    r0 = poses[0, :3, :3]
    t0 = poses[0, :3, 3]
    cam0_rdf = (poses[:, :3, 3] - t0) @ r0
    xyz = np.column_stack([cam0_rdf[:, 2], cam0_rdf[:, 0], -cam0_rdf[:, 1]])
    xyz = xyz[:: max(1, int(pose_stride))]
    if xyz.shape[0] < 2:
        return [], [], None

    filtered = [xyz[0]]
    for point in xyz[1:]:
        if np.linalg.norm(point - filtered[-1]) >= pose_min_translation:
            filtered.append(point)
    if len(filtered) < 2:
        filtered = [xyz[0], xyz[-1]]
    local = np.asarray(filtered, dtype=float)
    local = local - local[0]

    total_path_len = float(np.sum(np.linalg.norm(np.diff(local, axis=0), axis=1)))
    scale_hint = total_path_len if total_path_len > 1e-6 else None
    if normalize:
        end_norm = float(np.linalg.norm(local[-1]))
        local = local / max(end_norm, 1e-6)

    local = resample_points(local, max_waypoints)
    yaws: List[float] = []
    for idx in range(local.shape[0] - 1):
        dxy = local[idx + 1, :2] - local[idx, :2]
        yaws.append(float(math.degrees(math.atan2(float(dxy[1]), max(1e-6, float(dxy[0]))))))
    yaws.append(yaws[-1] if yaws else 0.0)
    waypoints = [[float(x), float(y), float(z)] for x, y, z in local]
    waypoints[0] = [0.0, 0.0, 0.0]
    return waypoints, yaws, scale_hint


def resample_points(points: np.ndarray, target_n: int) -> np.ndarray:
    target_n = max(2, int(target_n))
    if points.shape[0] == target_n:
        return points
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-9:
        return np.repeat(points[:1], target_n, axis=0)
    sample_pos = np.linspace(0.0, total, target_n)
    out = np.zeros((target_n, 3), dtype=float)
    for dim in range(3):
        out[:, dim] = np.interp(sample_pos, cum, points[:, dim])
    return out


def normalize_waypoints(value: Any) -> List[List[float]]:
    out: List[List[float]] = []
    if not isinstance(value, list):
        return out
    for point in value:
        if isinstance(point, list) and len(point) >= 3:
            try:
                out.append([float(point[0]), float(point[1]), float(point[2])])
            except Exception:
                pass
    if out:
        out[0] = [0.0, 0.0, 0.0]
    return out


def normalize_yaws(value: Any, expected: int) -> List[float]:
    out: List[float] = []
    if isinstance(value, list):
        for item in value:
            try:
                out.append(float(item))
            except Exception:
                pass
    if len(out) < expected:
        out.extend([0.0] * (expected - len(out)))
    return out[:expected]


def estimate_desired_distance(waypoints_norm: Any) -> float:
    if not isinstance(waypoints_norm, list) or len(waypoints_norm) < 2:
        return 1.0
    try:
        arr = np.asarray(waypoints_norm, dtype=float)
        d = float(np.linalg.norm(arr[-1] - arr[0]))
        return d if np.isfinite(d) and d > 1e-6 else 1.0
    except Exception:
        return 1.0


def export_camera_matrices(result_json: Dict[str, Any], output_dir: Path, prefix: str) -> None:
    pi3_json = result_json.get("pi3", {}).get("json", {})
    poses = camera_poses_array(pi3_json if isinstance(pi3_json, dict) else {})
    if poses is None:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{prefix}_camera_matrices.json"
    txt_path = output_dir / f"{prefix}_camera_matrices.txt"
    csv_path = output_dir / f"{prefix}_camera_matrices.csv"
    json_path.write_text(
        __import__("json").dumps({"camera_poses": poses.tolist()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with txt_path.open("w", encoding="utf-8") as f:
        for idx, mat in enumerate(poses):
            f.write(f"frame {idx}\n")
            for row in mat:
                f.write(" ".join(f"{float(x):.9f}" for x in row) + "\n")
            f.write("\n")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", *[f"m{i}{j}" for i in range(4) for j in range(4)]])
        for idx, mat in enumerate(poses):
            writer.writerow([idx, *[float(x) for x in mat.reshape(-1)]])
