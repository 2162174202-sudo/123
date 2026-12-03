import os
import tempfile
import argparse
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "stereo-teleop-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "stereo-teleop-cache"))
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["VECLIB_MAXIMUM_THREADS"]="1"
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import time
import sys
import cv2
import numpy as np
cv2.setNumThreads(1)
import optimized_stereo as app
from multiview import reconstruct
from stereo_calibrate import load_calibration, split_stereo_frame
from dual_stereo import load_side_rotation, fuse_arm_observations, map_arm_target

ROOT=Path(__file__).resolve().parent
SESSION=ROOT/"recordings/dual-20261202-225729"
OUTPUT=ROOT/"motion_measurements"
OUTPUT.mkdir(exist_ok=True)

class Recording:
    def __init__(self, name, calibration):
        self.rows=list(csv.DictReader((SESSION/(name+".csv")).open()))
        self.times=np.array([int(r["timestamp_ns"])/1e9 for r in self.rows])
        self.file=(SESSION/(name+".mjpg")).open("rb")
        self.size=tuple(map(int,calibration["image_size"]))
        self.swap=bool(calibration.get("sbs_swap",False))
        assert int(self.rows[-1]["offset_bytes"])+int(self.rows[-1]["size_bytes"])==os.fstat(self.file.fileno()).st_size
    def read(self, t):
        i=int(np.argmin(np.abs(self.times-t)))
        row=self.rows[i]
        self.file.seek(int(row["offset_bytes"]))
        raw=self.file.read(int(row["size_bytes"]))
        frame=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if frame is None: raise ValueError(f"Unreadable recorded frame {i}")
        return (*split_stereo_frame(frame,self.size,self.swap),float(self.times[i]))

def prepare():
    calibrations=[load_calibration(SESSION/(n+"_calib.npz")) for n in ("front","side")]
    rotation=load_side_rotation(SESSION/"rig_calib_adjusted.npz",SESSION/"front_calib.npz",SESSION/"side_calib.npz")
    recordings=[Recording(n,c) for n,c in zip(("front","side"),calibrations)]
    times=np.arange(0,min(r.times[-1] for r in recordings),.1)
    rig=np.load(SESSION/"rig_calib_adjusted.npz")
    filtered_relative=None
    records=[]; neutral=None; target=app.ROBOT_HOME_POS.copy(); grasp=0.; last_grasp=None
    writer=None
    try:
        with ExitStack() as stack, ThreadPoolExecutor(max_workers=2) as pool:
            detectors=[app.StereoPairVision(stack,c,"right") for c in calibrations]
            for index,t in enumerate(times):
                futures=[pool.submit(detector.detect,recording.read(t)) for detector,recording in zip(detectors,recordings)]
                observations=[f.result() for f in futures]
                reconstructed=reconstruct(observations,calibrations,rotation,rig["side_to_front_t"].reshape(3),t)
                reprojection_error=None
                if reconstructed is not None:
                    relative,depth,reprojection_error=reconstructed
                    source="MULTIVIEW"
                else:
                    relative,source=fuse_arm_observations(observations[0].arm,observations[1].arm,rotation,.05)
                    if relative is not None and np.linalg.norm(relative)>.85:
                        relative,source=None,"WAIT"
                measured_relative = None if relative is None else relative.copy()
                if relative is not None:
                    if filtered_relative is None:
                        filtered_relative=relative.copy()
                    change=relative-filtered_relative
                    distance=np.linalg.norm(change)
                    filtered_relative+=change*min(1.,.15/max(distance,1e-9))
                    relative=filtered_relative.copy()
                if relative is not None:
                    if neutral is None: neutral=relative.copy()
                    raw=map_arm_target(relative,neutral,app.ROBOT_HOME_POS,app.WS_MIN,app.WS_MAX,1.)
                    target+=.3*(raw-target)
                available=[o for o in observations if o.grasp_samples]
                if available:
                    newest=max(o.timestamp for o in available)
                    values=[g for o in available if newest-o.timestamp<=.05 for g in o.grasp_samples]
                    alpha=1. if last_grasp is None else -np.expm1(-min(newest-last_grasp,.25)/.1)
                    grasp+=float(alpha*(np.mean(values)-grasp))
                    last_grasp=newest
                if reconstructed is None:
                    depth=next((o.arm.wrist_depth for o in observations if o.arm is not None),0.)
                records.append({"time":float(t),"target":target.tolist(),"grasp":grasp,"source":source,"depth":depth,"reprojection_px":reprojection_error,
                    "measured_relative":None if measured_relative is None else measured_relative.tolist(),
                    "filtered_relative":None if relative is None else relative.tolist(),
                    "neutral":None if neutral is None else neutral.tolist(),
                    "human_forward_m":None if measured_relative is None or neutral is None else float(neutral[2]-measured_relative[2]),
                    "mapped_forward_m":None if relative is None or neutral is None else float(neutral[2]-relative[2])})
                if index%20==0: print(f"Processed {index+1}/{len(times)} frames; video={t:.1f}s source={source} grasp={grasp:.2f}",flush=True)
    finally:
        if writer is not None: writer.release()
        for r in recordings:r.file.close()
    (OUTPUT/"trajectory.json").write_text(json.dumps(records))
    print("PREPROCESS COMPLETE",len(records),"tracked",sum(r["source"] in ("FRONT","SIDE","FRONT+SIDE","MULTIVIEW") for r in records),flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process synchronized recorded stereo views at 10 Hz")
    parser.add_argument("--session", type=Path, default=SESSION)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    SESSION = args.session.resolve()
    OUTPUT = args.output.resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prepare()
