"""Metric, z-up world. Camera convention: OpenCV world-to-camera rotation & center."""
import numpy as np
from scipy.spatial.transform import Rotation

CORNERS = np.array([[i,j,k] for i in (-.5,.5) for j in (-.5,.5) for k in (-.5,.5)])
def cuboid(q):
    # q = center(m), log(length,width,height in m), yaw(rad)
    c,s=np.cos(q[6]),np.sin(q[6])
    R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    return (CORNERS*np.exp(q[3:6])) @ R.T + q[:3]

def camera_project(points, pose, K, distortion=(0.,0.)):
    # pose: camera center and axis-angle world->camera. K=[fx,fy,cx,cy]
    p=(np.asarray(points)-pose[:3]) @ Rotation.from_rotvec(pose[3:6]).as_matrix().T
    z=p[:,2]; xy=p[:,:2]/np.maximum(z[:,None],1e-3)
    r2=(xy**2).sum(1); k1,k2=distortion
    xy=xy*(1+k1*r2[:,None]+k2*r2[:,None]**2)
    return xy*np.asarray(K[:2])+np.asarray(K[2:]), z

def look_at(center, target):
    z=np.asarray(target)-center; z=z/np.linalg.norm(z)
    x=np.cross(z,[0,0,1.]); x=x/np.linalg.norm(x)
    y=np.cross(z,x)
    return np.r_[center,Rotation.from_matrix(np.stack([x,y,z])).as_rotvec()]

def similarity_2d(points, logscale, yaw, shift):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.exp(logscale)*np.asarray(points)@np.array([[c,s],[-s,c]])+shift

def jacobian(fun,x,step=1e-5):
    x=np.asarray(x,dtype=float); eye=np.eye(len(x))*step
    return np.stack([(fun(x+d)-fun(x-d))/(2*step) for d in eye],axis=1)
