"""Replay the extracted control trajectory on a fixed simulation timeline."""
from pathlib import Path
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["VECLIB_MAXIMUM_THREADS"]="1"
import json,time
import argparse
import webbrowser
import itertools
import subprocess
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
measurement_path = root / "motion_measurements/trajectory.json"
measurements = json.loads(measurement_path.read_text()) if measurement_path.exists() else None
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
dt=.02
steps=round(dt/model.opt.timestep)
last_index=-1
webbrowser.open("http://localhost:8092/index.html")
print("Starting recorded offline simulation, preview http://localhost:8092",flush=True)
try:
 with mujoco.viewer.launch_passive(model,data) as viewer:
  viewer.cam.lookat[:]=[.28,0,.15]
  viewer.cam.distance=.80
  viewer.cam.azimuth=90
  viewer.cam.elevation=-12
  with viewer.lock():
   reference = viewer.user_scn.geoms[0]
   mujoco.mjv_initGeom(reference,mujoco.mjtGeom.mjGEOM_ARROW,
                      np.zeros(3),np.zeros(3),np.eye(3).ravel(),
                      np.array([1.,.8,.1,1.],dtype=np.float32))
   mujoco.mjv_connector(reference,mujoco.mjtGeom.mjGEOM_ARROW,.004,
                        np.array([.20,.15,.015]),np.array([.30,.15,.015]))
   viewer.user_scn.ngeom=1
  for total_step in itertools.count():
   k = total_step % (len(records) * 5)
   if k == 0:
    mujoco.mj_resetDataKeyframe(model,data,0)
    data.ctrl[6]=app.GRIPPER_MAX_OPEN
    mujoco.mj_forward(model,data)
    configuration.update(data.qpos[:ik.nq])
    posture.set_target_from_configuration(configuration)
    cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    last_index=-1
   started=time.monotonic()
   if not viewer.is_running():
    print("Viewer closed before completion",flush=True)
    break
   index=k//5
   record=records[index]
   target=np.array(record["target"])
   refresh_preview = index != last_index
   if refresh_preview:
    ok,frame=cap.read()
    if ok:
     cv2.putText(frame,f"Replay {index / 10:.1f} / 60.0 s",(16,frame.shape[0]-16),
                 cv2.FONT_HERSHEY_SIMPLEX,.7,(80,255,120),2)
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
   if refresh_preview and ok:
    sample = measurements[index] if measurements is not None else {}
    hand=sample.get("human_forward_m")
    hand_text=f"{hand*100:+.1f} cm" if hand is not None and sample["source"]=="MULTIVIEW" else "unavailable or unreliable"
    forward=(data.site_xpos[model.site("pinch_site").id][0]-.30)*100
    cv2.rectangle(frame,(0,frame.shape[0]-95),(frame.shape[1],frame.shape[0]),(15,15,15),-1)
    cv2.putText(frame,f"Replay {index/10:.1f}s | Hand forward: {hand_text} | Robot actual: {forward:+.1f} cm",
                (16,frame.shape[0]-57),cv2.FONT_HERSHEY_SIMPLEX,.68,(80,255,120),2)
    cv2.putText(frame,"Robot side view: yellow ground arrow = 10 cm forward",
                (16,frame.shape[0]-22),cv2.FONT_HERSHEY_SIMPLEX,.65,(50,210,255),2)
    with state.lock:
     state.preview_jpeg=cv2.imencode(".jpg",frame)[1].tobytes()
   viewer.sync()
   error=float(np.linalg.norm(data.site_xpos[model.site("pinch_site").id]-target))
   if k%500==0:print(f"Simulation {k*dt:.0f}/60 s, target error {error*1000:.1f} mm",flush=True)
   time.sleep(max(0,dt-(time.monotonic()-started)))
finally:
 with state.lock:state.stop_requested=True
 server.shutdown();cap.release()
 print("Synchronized replay stopped",flush=True)
