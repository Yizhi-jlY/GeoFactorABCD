"""Variable projection multi-view geometry loss. NumPy reference; no learned model.
Projection matrices in calibrated pinhole original pixels; known pose track only.
"""
import numpy as np
from scipy.spatial.transform import Rotation
def matrix(pose,K):
    fx,fy,cx,cy=K; A=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
    R=Rotation.from_rotvec(np.asarray(pose)[3:]).as_matrix()
    return A@np.c_[R,-R@np.asarray(pose)[:3]]
def triangulate(points,P,w=None,condition=1e-6):
    """Minimize ||(p_x P3-P1)X_h||^2 etc with homogeneous SVD, return observable estimate or None.
    Need >=2 separated rays; positive depth and nondegenerate scale.
    """
    points=np.asarray(points,float);P=np.asarray(P,float)
    if len(points)<2:return None
    w=np.ones(len(points)) if w is None else np.asarray(w)
    A=np.stack([points[:,0,None]*P[:,2]-P[:,0],points[:,1,None]*P[:,2]-P[:,1]],axis=1)
    A=A*np.sqrt(w[:,None,None]);A=A.reshape(-1,4)
    _,s,vh=np.linalg.svd(A,full_matrices=False)
    if s[-2]<=condition*s[0] or abs(vh[-1,3])<=condition:return None
    X=vh[-1,:3]/vh[-1,3]
    z=P[:,2]@np.r_[X,1.]
    return X if (z>1e-5).all() else None
def project(P,X):
    X=np.r_[X,1.];p=np.asarray(P)@X
    return p[:,:2]/p[:,2,None]
def multiview_residual(points,P):
    X=triangulate(points,P)
    return None if X is None else float(np.mean(np.linalg.norm(project(P,X)-points,axis=1)))
