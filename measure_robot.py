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

records=json.loads((output/"trajectory.json").read_text())
samples=[]
for k in range(len(records)*5):
    record=records[k//5]
    target=np.array(record["target"])
    ee.set_target(mink.SE3.from_rotation_and_translation(
        rotation=mink.SO3.from_matrix(app.R_GRASP_DOWN),translation=target))
    for _ in range(6):
        velocity=mink.solve_ik(configuration,tasks,dt=.02,solver="daqp",damping=1e-3,limits=limits)
        configuration.integrate_inplace(velocity,.02)
    data.ctrl[:6]=configuration.q[:6]
    data.ctrl[6]=(1-record["grasp"])*app.GRIPPER_MAX_OPEN
    for _ in range(round(.02/model.opt.timestep)):
        mujoco.mj_step(model,data)
    if k%5==0:
        position=data.site_xpos[model.site("pinch_site").id].copy()
        samples.append({"time":record["time"],"target":target.tolist(),"actual":position.tolist()})
(root/"motion_robot.json").write_text(json.dumps(samples))
print("Robot end-effector positions saved",len(samples),flush=True)
