import numpy as np
import cv2
from scipy.optimize import least_squares

def reconstruct(observations, calibrations, rotation, translation, timestamp):
    cameras=[]
    side_r=rotation.T
    side_t=-side_r@translation
    for group,(obs,c) in enumerate(zip(observations,calibrations)):
        base_r,base_t=(np.eye(3),np.zeros(3)) if group==0 else (side_r,side_t)
        for eye,view in enumerate(obs.views):
            r,t=(base_r,base_t) if eye==0 else (c["R"]@base_r,c["R"]@base_t+c["T"].reshape(3))
            cameras.append((group,view[1],c["K1" if eye==0 else "K2"],c["D1" if eye==0 else "D2"],r,t,c["image_size"]))
    points=[]; errors=[]
    for index in (12,16):
        rows=[]; used=[]
        for group,pose,k,d,r,t,size in cameras:
            if pose is None or pose[index].visibility<.5:continue
            lm=pose[index]
            if not (0<=lm.x<=1 and 0<=lm.y<=1):continue
            pixel=np.array([lm.x,lm.y])*size
            ray=cv2.undistortPoints(pixel.reshape(1,1,2),k,d).reshape(2)
            projection=np.column_stack((r,t))
            rows.extend([ray[0]*projection[2]-projection[0],ray[1]*projection[2]-projection[1]])
            used.append((group,pixel,k,d,r,t))
        if len(used)<3 or len(set(v[0] for v in used))<2:return None
        _,_,vt=np.linalg.svd(np.asarray(rows))
        if abs(vt[-1,3])<1e-8:return None
        initial=vt[-1,:3]/vt[-1,3]
        def residual(x):
            residuals=[]
            for _,pixel,k,d,r,t in used:
                projected=cv2.projectPoints(x.reshape(1,3),cv2.Rodrigues(r)[0],t,k,d)[0].reshape(2)
                residuals.extend(projected-pixel)
            return np.array(residuals)
        fit=least_squares(residual,initial,loss='soft_l1',f_scale=3.,max_nfev=25)
        reprojection=np.linalg.norm(residual(fit.x).reshape(-1,2),axis=1)
        if np.median(reprojection)>12 or np.max(reprojection)>30:return None
        if any((r@fit.x+t)[2]<.2 for _,_,_,_,r,t in used):return None
        points.append(fit.x);errors.append(float(np.median(reprojection)))
    relative=points[1]-points[0]
    if not .08<np.linalg.norm(relative)<.85:return None
    return relative,float(points[1][2]),float(np.mean(errors))
