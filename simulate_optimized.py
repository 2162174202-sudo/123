"""Replay the extracted control trajectory on a fixed simulation timeline."""
from pathlib import Path
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["VECLIB_MAXIMUM_THREADS"]="1"
import json,time
import argparse
import webbrowser
import cv2
import numpy as np
import mujoco
import mujoco.viewer
import mink
import stereo_to_piper_mujoco as app
root=Path(__file__).resolve().parent
output=root/"offline_optimized"
parser = argparse.ArgumentParser(description="Replay the optimized trajectory with MuJoCo")
parser.add_argument("--output", type=Path, default=output)
args = parser.parse_args()
output = args.output.resolve()
records=json.loads((output/"trajectory.json").read_text())
model=app.build_piper_model(str(root/"models/agilex_piper/scene_grasp.xml"))
ik=app.build_piper_model(str(root/"models/agilex_piper/scene.xml"))
data=mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model,data,0)
data.ctrl[6]=app.GRIPPER_MAX_OPEN
mujoco.mj_forward(model,data)
configuration=mink.Configuration(ik)
configuration.update(data.qpos[:ik.nq])
ee=mink.FrameTask(frame_name="pinch_site",frame_type="site",position_cost=1.,orientation_cost=.08,lm_damping=1e-3)
posture=mink.PostureTask(ik,cost=1e-3)
posture.set_target_from_configuration(configuration)
tasks=[ee,mink.DampingTask(ik,cost=1e-2),posture]
limits=[mink.ConfigurationLimit(ik)]
state=app.StereoTeleopState()
server=app.start_preview_server(state,8092)
cap=cv2.VideoCapture(str(output/"tracking.mp4"))
if not cap.isOpened():
    raise FileNotFoundError(f"无法读取识别视频，请先运行 offline_optimized.py: {output / 'tracking.mp4'}")
video=cv2.VideoWriter(str(output/"simulation.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),25.,(640,480))
if not video.isOpened():raise RuntimeError("Simulation video writer failed")
dt=.02
steps=round(dt/model.opt.timestep)
last_index=-1
metrics=[]
print("Starting recorded offline simulation, preview http://localhost:8092",flush=True)
try:
 with mujoco.viewer.launch_passive(model,data) as viewer, mujoco.Renderer(model,height=480,width=640) as renderer:
  viewer.cam.lookat[:]=[.25,0,.14]
  viewer.cam.distance=.95
  viewer.cam.azimuth=135
  viewer.cam.elevation=-25
  for k in range(len(records)*5):
   started=time.monotonic()
   if not viewer.is_running():
    print("Viewer closed before completion",flush=True)
    break
   index=k//5
   record=records[index]
   target=np.array(record["target"])
   if index!=last_index:
    ok,frame=cap.read()
    with state.lock:
     state.preview_jpeg=cv2.imencode(".jpg",frame)[1].tobytes() if ok else None
    last_index=index
   ee.set_target(mink.SE3.from_rotation_and_translation(
       rotation=mink.SO3.from_matrix(app.R_GRASP_DOWN),translation=target))
   for _ in range(6):
    velocity=mink.solve_ik(configuration,tasks,dt=dt,solver="daqp",damping=1e-3,limits=limits)
    configuration.integrate_inplace(velocity,dt)
   data.ctrl[:6]=configuration.q[:6]
   data.ctrl[6]=(1-record["grasp"])*app.GRIPPER_MAX_OPEN
   data.mocap_pos[model.body("target_mocap").mocapid[0]]=target
   for _ in range(steps):mujoco.mj_step(model,data)
   viewer.sync()
   if k%2==0:
    renderer.update_scene(data,camera=viewer.cam)
    video.write(cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR))
   error=float(np.linalg.norm(data.site_xpos[model.site("pinch_site").id]-target))
   if k%5==0:metrics.append(dict(time=k*dt,target=target.tolist(),error_m=error,grasp=record["grasp"],source=record["source"]))
   if k%500==0:print(f"Simulation {k*dt:.0f}/60 s, target error {error*1000:.1f} mm",flush=True)
   time.sleep(max(0,dt-(time.monotonic()-started)))
finally:
 with state.lock:state.stop_requested=True
 server.shutdown();cap.release();video.release()
 (output/"simulation_metrics.json").write_text(json.dumps(metrics))
 print("Simulation saved",len(metrics),"trajectory samples",flush=True)
