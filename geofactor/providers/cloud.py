"""External geometry adapters: pack original image-coordinate point/depth output; no implicit scale."""
import numpy as np
from scipy.spatial.transform import Rotation

def poses_from_c2w(c2w):
    c2w=np.asarray(c2w); R=c2w[:,:3,:3].transpose(0,2,1)
    return np.c_[c2w[:,:3,3],Rotation.from_matrix(R).as_rotvec()]

def robust_box(points,yaw,trim=.02):
    # Known yaw or candidate yaw from floorplan. Visible point extent is a LOWER bound, not full box.
    c,s=np.cos(yaw),np.sin(yaw); R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    local=np.asarray(points)@R
    low,high=np.quantile(local,[trim,1-trim],axis=0)
    return np.r_[((low+high)/2)@R.T,np.log(np.maximum(high-low,.05)),yaw]

def fit_similarity_2d(src,dst):
    # Metric correspondence points, Umeyama, no reflections.
    X=np.asarray(src); Y=np.asarray(dst); a=X.mean(0); b=Y.mean(0)
    XX=X-a; YY=Y-b; U,S,Vt=np.linalg.svd(YY.T@XX/len(X))
    D=np.eye(2); D[-1,-1]=np.linalg.det(U@Vt)
    R=U@D@Vt; scale=np.sum(S*np.diag(D))/np.mean(np.sum(XX**2,axis=1))
    return scale,R,b-scale*(R@a)
