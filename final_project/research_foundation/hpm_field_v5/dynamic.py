"""Optical-flow particles and a relative planar articulation hypothesis."""
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Pivot:
    x: float
    y: float
    rotation_difference: float
    rigid_residual_px: float


def rigid_fit(start, end, reliability, *, robust=True):
    """Fit y=R x+t in 2D with cycle confidence and residual reweighting."""
    good = np.isfinite(start).all(1) & np.isfinite(end).all(1) & (reliability>0)
    x, y, initial = start[good], end[good], reliability[good].astype(float)
    if len(x) < 4:
        return None
    weights = initial.copy()
    for _ in range(4 if robust else 1):
        weights /= weights.sum()
        a, b = weights @ x, weights @ y
        centered_x, centered_y = x-a, y-b
        if (weights @ (centered_x**2).sum(1)) < 1:
            return None
        dot = weights @ (centered_x*centered_y).sum(1)
        cross = weights @ (centered_x[:,0]*centered_y[:,1]-centered_x[:,1]*centered_y[:,0])
        angle = math.atan2(float(cross),float(dot))
        s, c = math.sin(angle), math.cos(angle)
        rotation = np.array([[c,-s],[s,c]])
        shift = b-rotation@a
        residual = np.linalg.norm(x@rotation.T+shift-y,axis=1)
        weights = initial*np.minimum(1.,2./np.maximum(residual,1e-6))
    return rotation, shift, angle, float(np.median(residual))


def relative_pivot(start, end, membership, reliability, *, minimum_rotation=.12, robust=True):
    """Estimate the shared current joint of two neighboring particle groups.

    If R_a p+t_a and R_b p+t_b agree at the joint, solve their difference
    for p. Return the later-frame pivot. Low excitation is unobserved.
    """
    fits = [
        rigid_fit(start,end,reliability*(membership==group),robust=robust)
        for group in (0,1)
    ]
    if any(fit is None for fit in fits):
        return None
    a,b = fits
    delta = abs(math.atan2(math.sin(a[2]-b[2]),math.cos(a[2]-b[2])))
    residual = max(a[3],b[3])
    if delta < minimum_rotation or residual > 3.:
        return None
    prior = np.linalg.solve(a[0]-b[0], b[1]-a[1])
    current = a[0]@prior+a[1]
    if not ((current>=0)&(current<128)).all():
        return None
    return Pivot(float(current[0]),float(current[1]),delta,residual)


def particles(previous,next_frame,sites=None):
    """Return cycle-checked particles. Sites are in the previous image plane."""
    if sites is None:
        sites=np.array([(x,y) for y in range(12,117,8) for x in range(12,117,8)],dtype=np.float32)
    source=np.asarray(sites,dtype=np.float32).reshape(-1,1,2)
    params=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,20,.03))
    target,forward,_=cv2.calcOpticalFlowPyrLK(previous,next_frame,source,None,**params)
    if target is None:
        return source[:,0],np.full_like(source[:,0],np.nan),np.zeros(len(source),dtype=np.float32)
    back,reverse,_=cv2.calcOpticalFlowPyrLK(next_frame,previous,target,None,**params)
    if back is None:
        return source[:,0],np.full_like(source[:,0],np.nan),np.zeros(len(source),dtype=np.float32)
    cycle=np.linalg.norm((back-source)[:,0],axis=1)
    end=target[:,0]
    h,w=next_frame.shape
    valid=(forward.ravel()>0)&(reverse.ravel()>0)&np.isfinite(cycle)&(cycle<1.5)
    valid &= (end[:,0]>=0)&(end[:,0]<w)&(end[:,1]>=0)&(end[:,1]<h)
    return source[:,0],end,np.where(valid,np.exp(-cycle**2/2),0).astype(np.float32)


def motion_grid(previous,next_frame,interval,size=4):
    """Pool camera-relative velocity on a fixed grid and attach track coverage."""
    start,end,reliability=particles(previous,next_frame)
    velocity=(end-start)/(128*interval)
    valid=reliability>0
    # Median translation over all accepted pixels is a simple nuisance cue.
    global_velocity=np.median(velocity[valid],axis=0) if valid.any() else np.zeros(2)
    values=np.zeros((size,size,5),dtype=np.float32)
    for row in range(size):
        for col in range(size):
            in_cell=(start[:,0]//(128//size)==col)&(start[:,1]//(128//size)==row)
            chosen=in_cell&valid
            if chosen.any():
                speeds=velocity[chosen]-global_velocity
                values[row,col,:2]=np.average(speeds,axis=0,weights=reliability[chosen])
                values[row,col,2]=np.mean(np.linalg.norm(speeds,axis=-1))
                values[row,col,3]=chosen.sum()/in_cell.sum()
                values[row,col,4]=np.mean(reliability[chosen])
    return values.ravel()
