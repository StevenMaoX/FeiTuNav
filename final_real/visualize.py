from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .pose_clients import camera_poses_array, normalize_waypoints


def render_pose_summary(result_json: Dict[str, Any], output_path: Path) -> Optional[Path]:
    pi3_json = result_json.get("pi3", {}).get("json", {})
    moge_json = result_json.get("moge2", {}).get("json", {})
    if not isinstance(pi3_json, dict):
        return None
    poses = camera_poses_array(pi3_json)
    if poses is None:
        return None

    xyz = poses[:, :3, 3]
    forward = poses[:, :3, 2]
    waypoints = normalize_waypoints(result_json.get("waypoints_used_for_moge2", []))
    scale = 1.0
    if isinstance(moge_json, dict) and moge_json.get("scale") is not None:
        try:
            scale = float(moge_json.get("scale"))
        except Exception:
            scale = 1.0
    waypoints_metric = None
    if len(waypoints) >= 2:
        waypoints_metric = np.asarray(waypoints, dtype=float) * scale + xyz[0]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 8), dpi=140)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    idx = np.arange(xyz.shape[0])
    ax3d.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color="#1f77b4", linewidth=1.5)
    ax3d.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=idx, cmap="viridis", s=28, label="PI3 camera centers")
    step = max(1, xyz.shape[0] // 12)
    ax3d.quiver(
        xyz[::step, 0],
        xyz[::step, 1],
        xyz[::step, 2],
        forward[::step, 0],
        forward[::step, 1],
        forward[::step, 2],
        length=0.08,
        normalize=True,
        color="#d62728",
        label="camera forward",
    )
    if waypoints_metric is not None:
        ax3d.plot(waypoints_metric[:, 0], waypoints_metric[:, 1], waypoints_metric[:, 2], "-^", color="#ff7f0e", label="MoGe2-scaled waypoints")
    ax3d.set_title("PI3 Camera Poses")
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Y")
    ax3d.set_zlabel("Z")
    ax3d.legend(fontsize=8)

    ax = fig.add_subplot(1, 2, 2)
    ax.plot(xyz[:, 0], xyz[:, 1], "-o", color="#1f77b4", markersize=3, label="camera path")
    if waypoints_metric is not None:
        ax.plot(waypoints_metric[:, 0], waypoints_metric[:, 1], "-^", color="#ff7f0e", markersize=4, label="scaled waypoints")
    ax.set_title("Top View")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.axis("equal")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle(f"MoGe2 scale={scale:.4f}")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
