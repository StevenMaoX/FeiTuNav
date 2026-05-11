from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import requests


@dataclass
class FramePacket:
    image_rgb: np.ndarray
    source_type: str
    source_uri: str
    depth_m: Optional[np.ndarray] = None
    intrinsics: Dict[str, float] = field(default_factory=dict)


class ImageSource:
    """First-frame capture interface.

    This interface is intentionally small: any real robot, camera SDK, HTTP
    snapshot service, or plain file adapter only needs to return one RGB frame.
    """

    def capture(self) -> FramePacket:
        raise NotImplementedError


class FileImageSource(ImageSource):
    def __init__(self, path: str, base_dir: Path):
        p = Path(path)
        self.path = p if p.is_absolute() else (base_dir / p)

    def capture(self) -> FramePacket:
        image_bgr = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"cannot read image: {self.path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        return FramePacket(image_rgb=image_rgb, source_type="image_file", source_uri=str(self.path.resolve()))


class OpenCVCameraSource(ImageSource):
    def __init__(self, device_index: int = 0, warmup_frames: int = 5):
        self.device_index = int(device_index)
        self.warmup_frames = max(0, int(warmup_frames))

    def capture(self) -> FramePacket:
        cap = cv2.VideoCapture(self.device_index)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera device: {self.device_index}")
        try:
            frame = None
            for _ in range(self.warmup_frames + 1):
                ok, frame = cap.read()
                if not ok:
                    frame = None
            if frame is None:
                raise RuntimeError(f"cannot capture frame from camera: {self.device_index}")
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return FramePacket(image_rgb=image_rgb, source_type="opencv_camera", source_uri=str(self.device_index))
        finally:
            cap.release()


class RealSenseD435Source(ImageSource):
    """Capture the first RGB frame from an Intel RealSense D435/D435i camera.

    The current pipeline only needs RGB for image-to-video generation. Depth is
    optionally captured and aligned to color for future real-robot extensions.
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        warmup_frames: int = 30,
        serial_number: str = "",
        enable_depth: bool = True,
        align_depth_to_color: bool = True,
    ):
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.warmup_frames = max(0, int(warmup_frames))
        self.serial_number = str(serial_number or "").strip()
        self.enable_depth = bool(enable_depth)
        self.align_depth_to_color = bool(align_depth_to_color)

    def capture(self) -> FramePacket:
        try:
            import pyrealsense2 as rs
        except Exception as exc:
            raise RuntimeError("pyrealsense2 is required for image_source.type='realsense_d435'") from exc

        pipeline = rs.pipeline()
        config = rs.config()
        if self.serial_number:
            config.enable_device(self.serial_number)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        if self.enable_depth:
            config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)

        profile = pipeline.start(config)
        align = rs.align(rs.stream.color) if self.enable_depth and self.align_depth_to_color else None
        try:
            frames = None
            for _ in range(self.warmup_frames + 1):
                frames = pipeline.wait_for_frames()
                if align is not None:
                    frames = align.process(frames)
            if frames is None:
                raise RuntimeError("RealSense returned no frames")

            color_frame = frames.get_color_frame()
            if not color_frame:
                raise RuntimeError("RealSense color frame is empty")
            color_bgr = np.asanyarray(color_frame.get_data())
            image_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

            depth_m = None
            if self.enable_depth:
                depth_frame = frames.get_depth_frame()
                if depth_frame:
                    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
                    depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * float(depth_scale)

            intrinsics: Dict[str, float] = {}
            try:
                color_profile = color_frame.profile.as_video_stream_profile()
                intr = color_profile.get_intrinsics()
                intrinsics = {
                    "width": float(intr.width),
                    "height": float(intr.height),
                    "fx": float(intr.fx),
                    "fy": float(intr.fy),
                    "ppx": float(intr.ppx),
                    "ppy": float(intr.ppy),
                }
            except Exception:
                intrinsics = {}

            source_uri = self.serial_number or "default"
            return FramePacket(
                image_rgb=image_rgb,
                source_type="realsense_d435",
                source_uri=source_uri,
                depth_m=depth_m,
                intrinsics=intrinsics,
            )
        finally:
            pipeline.stop()


class HTTPSnapshotSource(ImageSource):
    def __init__(self, url: str, timeout_sec: float = 10.0, headers: Dict[str, str] | None = None):
        self.url = url
        self.timeout_sec = float(timeout_sec)
        self.headers = headers or {}

    def capture(self) -> FramePacket:
        resp = requests.get(self.url, headers=self.headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        arr = np.frombuffer(resp.content, dtype=np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"HTTP response is not a decodable image: {self.url}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        return FramePacket(image_rgb=image_rgb, source_type="http_snapshot", source_uri=self.url)


def build_image_source(config: Dict[str, Any], base_dir: Path) -> ImageSource:
    source_type = str(config.get("type", "image_file")).strip().lower()
    if source_type == "image_file":
        return FileImageSource(str(config.get("path", "")), base_dir)
    if source_type == "opencv_camera":
        return OpenCVCameraSource(
            device_index=int(config.get("device_index", 0)),
            warmup_frames=int(config.get("warmup_frames", 5)),
        )
    if source_type in ("realsense_d435", "realsense", "d435"):
        return RealSenseD435Source(
            width=int(config.get("width", 640)),
            height=int(config.get("height", 480)),
            fps=int(config.get("fps", 30)),
            warmup_frames=int(config.get("warmup_frames", 30)),
            serial_number=str(config.get("serial_number", "")),
            enable_depth=bool(config.get("enable_depth", True)),
            align_depth_to_color=bool(config.get("align_depth_to_color", True)),
        )
    if source_type == "http_snapshot":
        headers = config.get("headers", {})
        if not isinstance(headers, dict):
            headers = {}
        return HTTPSnapshotSource(
            url=str(config.get("url", "")),
            timeout_sec=float(config.get("timeout_sec", 10.0)),
            headers={str(k): str(v) for k, v in headers.items()},
        )
    raise ValueError(f"unsupported image source type: {source_type}")
