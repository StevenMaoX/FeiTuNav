from pathlib import Path
from typing import List

import cv2
import numpy as np

from .utils import ensure_dir


class VideoFrameSampler:
    def __init__(self, num_frames: int = 8, save_debug_frames: bool = False, debug_dir: str = "outputs/frames"):
        self.num_frames = max(2, int(num_frames))
        self.save_debug_frames = bool(save_debug_frames)
        self.debug_dir = Path(debug_dir)

    def sample(self, video_path: str, num_frames: int | None = None) -> List[np.ndarray]:
        k = max(2, int(num_frames or self.num_frames))
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total > 0:
                indices = sorted(set(np.linspace(0, max(0, total - 1), k, dtype=int).tolist()))
            else:
                indices = list(range(k))
            frames_rgb: List[np.ndarray] = []
            for idx in indices:
                if total > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame_bgr = cap.read()
                if ok and frame_bgr is not None:
                    frames_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            if self.save_debug_frames:
                self._save_debug(video_path, frames_rgb)
            return frames_rgb
        finally:
            cap.release()

    def _save_debug(self, video_path: str, frames_rgb: List[np.ndarray]) -> None:
        out_dir = ensure_dir(self.debug_dir / Path(video_path).stem)
        for idx, frame_rgb in enumerate(frames_rgb):
            cv2.imwrite(str(out_dir / f"sampled_{idx:02d}.jpg"), cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
