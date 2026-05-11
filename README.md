# finalReal

`finalReal` 是从当前 `navDreamer0/src/airsim` 工程里裁出来的真实接口版流程，只保留：

1. 获取首帧图像
2. 基于首帧生成未来视频
3. 用 Qwen/VL 对候选视频做质量与任务一致性评价
4. 对选中视频抽帧，请求 PI3 得到相机位姿/轨迹
5. 请求 MoGe2 估计尺度，并保存 PI3 + MoGe2 原始结果

不包含飞控、EgoPlanner、碰撞检测、AirSim 目标检测、无人机执行 waypoint 等模块。

## 目录

```text
finalReal/
  configs/pipeline.example.json     # 可运行配置模板，不含真实密钥
  final_real/
    image_source.py                 # 替代 AirSim 图像获取接口
    video_generator.py              # 未来视频生成接口，支持 LightX2V/DashScope/OpenAI-compatible/mock
    video_judge.py                  # Qwen/DashScope 视频评价
    pose_clients.py                 # PI3 + MoGe2 HTTP 客户端与位姿转 waypoint
    frame_sampler.py                # 视频均匀抽帧
    pipeline.py                     # 主流程
    visualize.py                    # 简单位姿可视化
  scripts/run_pipeline.py           # 命令行入口
```

## AirSim 替换说明

原工程中 `VisualTargetDetector.capture_rgbd(client)` 依赖 AirSim `simGetImages` 获取 RGB/Depth。本项目改成 `ImageSource.capture()`：

- `image_file`：从本地图片读取首帧，适合离线测试。
- `opencv_camera`：通过 OpenCV 打开真实摄像头，例如 USB 相机。
- `realsense_d435`：通过 Intel RealSense SDK 打开 D435/D435i，预热若干帧后读取一张 RGB 首帧；可选同步读取并对齐深度图。
- `http_snapshot`：从真实机器人/相机服务拉取 JPEG/PNG 快照。

原工程中 `calculate_target_position`、`detect_visual_target`、`rotate_drone`、`planner.get_drone_pose()`、`plan_to_position()` 都已移除。这里不再计算 AirSim 世界坐标，也不执行轨迹，只输出生成视频对应的 PI3 相机位姿和 MoGe2 尺度结果。

如果后续要接真实机器人，只需要新增一个 `ImageSource` 子类，例如读取 ROS topic、RTSP 截帧、相机 SDK 等，然后在 `build_image_source()` 里注册即可。接口只需要返回一张 RGB 首帧。

当前 D435 配置示例：

```json
"image_source": {
  "type": "realsense_d435",
  "width": 640,
  "height": 480,
  "fps": 30,
  "warmup_frames": 30,
  "serial_number": "",
  "enable_depth": true,
  "align_depth_to_color": true
}
```

`serial_number` 留空时使用默认连接的 RealSense。`enable_depth` 打开后会同步拿深度并对齐到彩色帧，但当前“首帧图到未来视频”主链路只把 RGB 图送给视频生成和 MoGe2。

## 安装

```bash
cd finalReal
pip install -r requirements.txt
```

使用 D435 时还需要本机已安装 Intel RealSense 运行环境，并且 Python 包 `pyrealsense2` 可用。`requirements.txt` 已包含 `pyrealsense2`。

如果使用 Qwen 视频评价，需要安装 `dashscope` 并设置：

```bash
set DASHSCOPE_API_KEY=你的DashScopeKey
```

配置里也可以写 `video_judge.dashscope_api_key`，但建议用环境变量。

## 配置

复制配置模板：

```bash
copy configs\pipeline.example.json configs\pipeline.local.json
```

需要重点修改：

- `instruction`：导航/运动意图。
- `image_source`：首帧来源。
- `video_sampling.base_url`：LightX2V 或其他视频生成服务地址。
- `pi3.endpoint`：PI3 服务 `/decode` 地址。
- `moge2.endpoint`：MoGe2 服务 `/scale` 地址。
- `video_sampling.mock_video_paths`：如果只想测试 PI3/MoGe2，可以先填已有 mp4，跳过真实视频生成。

## 运行

```bash
cd finalReal
python scripts\run_pipeline.py --config configs\pipeline.local.json
```

也可以临时覆盖首帧和指令：

```bash
python scripts\run_pipeline.py --config configs\pipeline.local.json --image E:\path\first_frame.png --instruction "move forward and stop before the target"
```

输出默认在 `outputs/runs/`：

- `candidate_001_pi3_moge2_raw.json`：PI3/MoGe2 原始返回与本流程使用的 waypoint。
- `candidate_001_pose_summary.png`：PI3 相机中心、朝向、MoGe2 缩放 waypoint 的可视化。
- `candidate_001_export/*camera_matrices*`：相机矩阵 JSON/TXT/CSV。

## PI3/MoGe2 接口约定

PI3 请求体：

```json
{
  "instruction": "...",
  "video_path": "...",
  "frames_b64": ["..."],
  "target_waypoints": 8,
  "return_fields": ["waypoints_norm", "yaw_deg", "camera_poses", "scale_hint", "pi3_depth_npz_b64"]
}
```

PI3 最好返回 `camera_poses: [N,4,4]`。如果返回的是 OpenCV C2W，相机坐标约定为 `x=right, y=down, z=forward`，本项目会转换成局部导航坐标 `x=forward, y=right, z=up`。

MoGe2 请求体：

```json
{
  "waypoints_norm": [[0, 0, 0], [1, 0, 0]],
  "desired_distance_m": 1.0,
  "instruction": "...",
  "scale_hint": 1.2,
  "pi3_depth_npz_b64": "...",
  "image_b64": "..."
}
```

MoGe2 期望返回：

```json
{
  "scale": 1.0,
  "confidence": 0.7,
  "reason": "..."
}
```

`scale_image_source` 控制发给 MoGe2 的图像：

- `video_first_frame`：默认，使用生成视频抽样的第一帧。
- `video_last_frame`：使用生成视频抽样的最后一帧。
- `start_frame`：使用真实首帧。
