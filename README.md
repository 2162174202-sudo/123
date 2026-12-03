# 双目视频离线识别与 PiPER 仿真

使用正面、侧面两台双目摄像头的录制文件，完成四视角三维重建、抓握识别和 MuJoCo 机械臂同步回放。默认追踪右手，以 10 Hz 识别，机械臂控制时间步为 20 ms。

## 管线

1. 根据 CSV 中的字节偏移读取 MJPEG 帧，按同一录制主机的接收时间戳对齐两路视频。
2. 将拼接帧拆为左右眼，分别用 MediaPipe Pose 检测肩和腕。
3. 用配套标定把四个视角统一到正面左眼坐标系，通过线性三角化初始化和稳健重投影最小二乘拟合三维位置。
4. 在手腕附近裁剪局部图像识别手指，根据四指弯曲程度与归一化指尖距离计算抓握度。
5. 以初始肩腕相对位置为零点，执行 1∶1 映射、突跳限速、工作空间限幅和平滑。
6. 使用 mink 和 DAQP 求解机械臂逆运动学，MuJoCo 推进物理仿真。

四视角结果通过检查时优先使用，观测不足时采用原有单组双目和融合回退。缺少有效观测时保持上一目标。

## 安装

已验证 macOS、Python 3.10。依赖版本见 requirements.txt。

    conda create -n stereo-teleop python=3.10
    conda activate stereo-teleop
    python -m pip install -r requirements.txt

## 模型与录像

从团队共享的原始“视觉算法.zip”复制以下资源至仓库根目录。

    models/
      mediapipe/
        pose_landmarker_lite.task
        hand_landmarker.task
      agilex_piper/
        assets/                      # PiPER 网格
    recordings/
      dual-20261202-225729/
        front.mjpg
        front.csv
        side.mjpg
        side.csv
        front_calib.npz
        side_calib.npz
        rig_calib_adjusted.npz
        session.json

每个 .mjpg 是原始 JPEG 帧的连续拼接。CSV 字段为 frame、timestamp_ns、offset_bytes、size_bytes，时间戳为同一主机单调时钟的纳秒数。

双目标定须对应录制分辨率和左右眼顺序。组间标定包含配套标定文件的 SHA256，读取时会校验。更换相机位置或镜头设置后需重新标定。

PiPER 模型来源及许可证见 models/agilex_piper/README.md 和 LICENSE。

## 运行

以下命令均在仓库根目录执行。

### 识别并生成控制轨迹

    python offline_optimized.py

也可以指定输入和输出目录。

    python offline_optimized.py --session recordings/dual-20261202-225729 --output offline_optimized

输出 offline_optimized/trajectory.json 和 tracking.mp4，完整录像按 10 Hz 处理。

### 完整仿真与视频导出

macOS 通过 mjpython 打开 MuJoCo 窗口。

    mjpython simulate_optimized.py

输出 simulation.mp4 和 simulation_metrics.json。运行期间可打开 http://localhost:8092 查看四视角预览。

### 同步循环播放

    mjpython synchronized_replay.py

MuJoCo 与浏览器四视角画面同步循环。仿真采用侧视角，黄色地面箭头长 10 厘米。关闭 MuJoCo 窗口结束播放。此入口读取已有的识别视频和轨迹。

### 位移测量

    python measure_motion.py
    python measure_robot.py

前者输出 motion_measurements/trajectory.json，包含原始估计、限速后的肩腕相对向量和前伸量。后者用已生成的控制轨迹推进物理仿真，输出 motion_robot.json 中的夹爪实际位置。

同步播放会自动读取存在的手部测量数据。前伸采用手腕相对肩膀朝正面相机靠近的距离，机械臂对应基座 +X，参考位置为 X=0.30 米。统计人体动作引起的位移时需排除启动归位过程。

## 文件

| 文件 | 用途 |
| --- | --- |
| offline_optimized.py | 离线识别与轨迹生成 |
| multiview.py | 四视角重建与稳健重投影拟合 |
| optimized_stereo.py | 局部手部识别和双目组件 |
| dual_stereo.py | 几何、组间标定校验和位移映射 |
| stereo_calibrate.py | 标定读取及左右画面拆分 |
| stereo_to_piper_mujoco.py | 原始双目控制和预览组件 |
| webcam_to_piper_mujoco.py | 场景构建与共享参数 |
| simulate_optimized.py | 单次仿真及导出 |
| synchronized_replay.py | 同步循环回放 |
| measure_motion.py / measure_robot.py | 手部和夹爪位移测量 |

离线优化入口为 offline_optimized.py。直接运行 optimized_stereo.py 会进入原有实时双目控制入口。

## 验证和局限

对 2026-12-02 的 60 秒录像采样 600 个时刻。原版获得 208 个可用目标，优化版获得 586 个，其中 547 个采用四视角重建。优化版四视角重投影误差中位数约 4.46 像素，相邻目标位移第 95 百分位约 3.0 厘米。

覆盖率衡量可输出目标的时刻比例。实际三维精度仍需要真实标注评估。51.2 秒附近的单组双目回退曾出现明显深度尖峰，分析时应结合 source 与重投影误差。工作空间边界会限制机械臂位移。

这次改进已在上述录像上验证，实时四摄像头性能和其他场景的泛化仍需测试。
