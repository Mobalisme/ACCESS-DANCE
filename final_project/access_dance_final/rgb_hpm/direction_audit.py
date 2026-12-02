"""Audit the body frame and inspect directional/occlusion cases in the frozen clip."""
import argparse
from pathlib import Path

import numpy as np

from frozen_data import DEFAULT_PROJECT, frozen, legacy_imports, read_csv, save_csv, save_json


CASES={"V3_12":1245,"V3_13":1254,"V3_30":2328,"V3_31":2380,"V3_43":3532,"V3_44":3544}


def body_basis(world):
    """Return camera-coordinate rows [performer right, up, forward]."""
    from joint_geometry import divide, norm, pose_valid, measured
    xyz=world[..., :3]
    shoulder=(xyz[:,11]+xyz[:,12])/2
    pelvis=(xyz[:,23]+xyz[:,24])/2
    shoulderline=xyz[:,12]-xyz[:,11]
    side=divide(shoulderline,norm(shoulderline))
    torso=shoulder-pelvis
    vertical=torso-(torso*side).sum(-1,keepdims=True)*side
    up=divide(vertical,norm(vertical))
    basis=np.stack((side,up,np.cross(side,up)),1)
    good=pose_valid(world)[:,[11,12,23,24]].all(1) & np.isfinite(basis).all((1,2))
    return measured(basis,good), measured(torso,good), measured(shoulderline,good), good


def directions(points):
    horizontal=np.linalg.norm(points[..., [0,2]],axis=-1)
    az=np.where(horizontal>1e-6,np.degrees(np.arctan2(points[...,0],points[...,2])),np.nan)
    elevation=np.where(np.linalg.norm(points,axis=-1)>1e-6,np.degrees(np.arctan2(points[...,1],horizontal)),np.nan)
    return az,elevation


def horizontal_sector(azimuth):
    """Eight equal angular sectors, folded by side. A descriptive pose attribute."""
    if not np.isfinite(azimuth):
        return "unobserved"
    angle=abs(azimuth)
    if angle<22.5:
        return "forward"
    if angle<67.5:
        return "forward_diagonal"
    if angle<112.5:
        return "side"
    if angle<157.5:
        return "backward_diagonal"
    return "backward"


def audit_checks(world, ts):
    from joint_geometry import analyze
    from experiment import MIRROR
    b,_,_,good=body_basis(world)
    basis=b[good]
    error=float(np.max(np.abs(basis@basis.swapaxes(-1,-2)-np.eye(3))))
    det=float(np.min(np.linalg.det(basis)))
    assert error<1e-8 and abs(det-1)<1e-8
    angle=.8
    r=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
    turned=world.copy()
    turned[:,:,:3]=world[:,:,:3]@r.T+[.5,.8,-.3]
    rotated,_,_,other=body_basis(turned)
    np.testing.assert_array_equal(good,other)
    np.testing.assert_allclose(rotated[good],basis@r.T,atol=1e-10)
    plane=np.full_like(world,np.nan)
    groups=np.zeros(len(ts))
    a=analyze(world,plane,ts,groups)
    c=analyze(turned,plane,ts,groups)
    for side in a:
        for key in ("upper_unit_body","forearm_unit_body","wrist_body_sw","elbow_angle_deg"):
            np.testing.assert_allclose(a[side][key],c[side][key],atol=1e-6,equal_nan=True)
    mirror = world[:,MIRROR].copy()
    mirror[...,0] *= -1
    mirrored=analyze(mirror,plane,ts,groups)
    sign=np.array([-1.,1.,1.])
    for s,t in (("left","right"),("right","left")):
        np.testing.assert_allclose(a[s]["wrist_body_sw"]*sign,mirrored[t]["wrist_body_sw"],atol=1e-7,equal_nan=True)
    seed=np.full((1,33,4),np.nan)
    # Facing the camera with Y up and negative Z nearer.
    for k,pos in {11:(1,1,0),12:(-1,1,0),23:(1,0,0),24:(-1,0,0)}.items():
        seed[0,k]=[*pos,1]
    axes=body_basis(seed)[0][0]
    np.testing.assert_allclose(axes,[[-1,0,0],[0,1,0],[0,0,-1]])
    bearing=np.radians([0,45,-90,-135,180])
    known=np.column_stack((np.sin(bearing),np.zeros(len(bearing)),np.cos(bearing)))
    azimuth,_=directions(known)
    assert [horizontal_sector(v) for v in azimuth] == [
        "forward","forward_diagonal","side","backward_diagonal","backward"]
    assert horizontal_sector(directions(np.array([0.,1.,0.]))[0]) == "unobserved"
    return dict(usable_frames=int(good.sum()), evaluated_frames=len(good), max_orthogonality_error=error,
                min_determinant=det, rigid_rotation_test=True, left_right_reflection_test=True, frontal_sign_test=True,
                horizontal_sector_fixture_test=True,
                sign_scope="Convention and rotation checks do not provide physical ground truth.")


def q(value,digits=4):
    return round(float(value),digits) if np.isfinite(value) else None


def projected_span(a,b,scale):
    ra=np.linalg.norm(b-a,axis=-1)
    return np.where(scale>1e-6,ra/np.maximum(scale,1e-6),np.nan)


def run(project,rgb_file,poses,out):
    legacy_imports(project)
    from joint_geometry import SIDES, analyze, pose_valid
    from experiment import source_data
    rows,_,clocks,fps,_=frozen(project)
    _,_,_,_,frame_ids,raw,quality=source_data(project)
    full=np.concatenate((raw,quality[...,None]),-1)
    with np.load(rgb_file,allow_pickle=False) as data:
        plane,vis3=data["plane"],data["visual_world"]
    with np.load(project/"research_foundation/motion_labels_v3/reextracted_pose.npz",allow_pickle=False) as data:
        re_frames,re_world=data["frames"],data["world"]
    re_index={int(f):i for i,f in enumerate(re_frames)}
    selected=full[np.searchsorted(frame_ids,clocks)]
    checks=audit_checks(selected.reshape(-1,33,4),np.arange(clocks.size)/fps)
    pred=read_csv(poses/"predictions.csv")
    results, frame_rows=[], []
    for i,row in enumerate(rows):
        key=row["segment_id"]
        if row["study_id"] not in {"02","03","04","09"}:
            continue
        start,stop=int(row["start_frame"]),int(row["stop_frame_exclusive"])
        seq=full[np.searchsorted(frame_ids,np.arange(start,stop))]
        times=np.arange(start,stop)/fps
        basis,torso,shoulder,_=body_basis(seq)
        metrics=analyze(seq,np.full_like(seq,np.nan),times,np.zeros(len(seq)))
        reseq=re_world[[re_index[f] for f in range(start,stop)]]
        re_metrics=analyze(reseq,np.full_like(reseq,np.nan),times,np.zeros(len(seq)))
        valid2=pose_valid(plane[i])
        hand2=plane[i][:,[15,16],:2]
        width=np.linalg.norm(plane[i,:,11,:2]-plane[i,:,12,:2],axis=-1)
        dist2=projected_span(hand2[:,0],hand2[:,1],width)
        dist2=np.where(valid2[:,[11,12,15,16]].all(1),dist2,np.nan)
        centerside=np.array([metrics[s]["wrist_body_sw"][:,0] for s in SIDES]).T
        crosses=np.isfinite(centerside).all(1)&(centerside[:,0]>0)&(centerside[:,1]<0)
        useful_fore=[]
        arms={}
        for side in SIDES:
            m=metrics[side]
            can=np.isfinite(m["wrist_body_sw"]).all(1)
            at=np.flatnonzero(can)
            delta=m["wrist_body_sw"][at[-1]]-m["wrist_body_sw"][at[0]] if len(at)>=2 else np.full(3,np.nan)
            usable=len(at)
            if np.isfinite(delta).all():
                useful_fore.append(delta)
            arms[side]=dict(usable_wrist_frames=usable, displacement_right_up_forward_sw=[q(v) for v in delta])
            rw=re_metrics[side]["wrist_body_sw"]
            valid_r=np.flatnonzero(np.isfinite(rw).all(1))
            rd=rw[valid_r[-1]]-rw[valid_r[0]] if len(valid_r)>=2 else np.full(3,np.nan)
            arms[side].update(reextracted_valid_wrist_frames=len(valid_r),
                              reextracted_displacement_right_up_forward_sw=[q(v) for v in rd])
            az,el=directions(m["wrist_body_sw"])
            velocities={name:np.diff(m[name+"_body_sw"],axis=0,prepend=np.full((1,3),np.nan))*fps
                        for name in ("elbow","wrist")}
            elbow_id,wrist_id=(13,15) if side=="left" else (14,16)
            for j in range(len(seq)):
                frame_rows.append(dict(segment=key,frame=start+j,time_s=float(times[j]),side=side,
                    azimuth_deg=q(az[j]),horizontal_sector=horizontal_sector(az[j]),elevation_deg=q(el[j]),
                    elbow_angle_deg=q(m["elbow_angle_deg"][j]),
                    elbow_rate_deg_s=q(m["elbow_velocity_deg_s"][j]),wrist_body_sw=[q(x) for x in m["wrist_body_sw"][j]],
                    elbow_body_sw=[q(x) for x in m["elbow_body_sw"][j]],upper_body_direction=[q(x) for x in m["upper_unit_body"][j]],
                    forearm_body_direction=[q(x) for x in m["forearm_unit_body"][j]],camera_torso_vector=[q(x) for x in torso[j]],
                    camera_elbow_xyz=[q(x) for x in seq[j,elbow_id,:3]],camera_wrist_xyz=[q(x) for x in seq[j,wrist_id,:3]],
                    elbow_body_speed_vector=[q(x) for x in velocities["elbow"][j]],
                    wrist_body_speed_vector=[q(x) for x in velocities["wrist"][j]],
                    camera_shoulder_axis=[q(x) for x in shoulder[j]], camera_basis=[[q(x) for x in v] for v in basis[j]],
                    visibility=[q(x) for x in m["visibility"][j]]))
        best=max(useful_fore,key=np.linalg.norm) if useful_fore else np.full(3,np.nan)
        dominant=("front" if best[2]>0 else "back") if abs(best[2])>abs(best[0]) else "lateral" if np.isfinite(best[0]) else "unobserved"
        record=dict(segment_id=key,action=row["study_label"],group=row["choreography_group"],frames=stop-start,
                    min_interwrist_2d_shoulder_widths=q(np.min(dist2[np.isfinite(dist2)])) if np.isfinite(dist2).any() else None,
                    opposite_side_wrists_frames=int(crosses.sum()),dominant_displacement=dominant,
                    dominant_displacement_sector=horizontal_sector(directions(best)[0]),**arms)
        if key in CASES:
            j=int(np.argmin(abs(clocks[i]-CASES[key])))
            f=int(clocks[i,j])
            record.update(same_frame=f, two_dimensional_wrist_visibility=[q(x) for x in plane[i,j,[15,16],3]],
                          train_wrist_visibility=[q(x) for x in seq[f-start,[15,16],3]],
                          reextracted_wrist_visibility=[q(x) for x in vis3[i,j,[15,16],3]],
                          pose_d_predictions=[r["prediction"] for r in pred if r["model"]=="d_full" and r["segment_id"]==key])
        results.append(record)
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/"body_checks.json",checks)
    save_json(out/"cases.json",results)
    serial=["wrist_body_sw","elbow_body_sw","elbow_body_speed_vector","wrist_body_speed_vector","upper_body_direction","forearm_body_direction",
            "camera_torso_vector","camera_shoulder_axis","camera_basis","camera_elbow_xyz","camera_wrist_xyz","visibility"]
    import json
    for r in frame_rows:
        for k in serial:
            r[k]=json.dumps(r[k])
    save_csv(out/"direction_frames.csv",frame_rows)
    print(checks)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=DEFAULT_PROJECT)
    parser.add_argument("--rgb",type=Path,required=True)
    parser.add_argument("--pose-results",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    run(a.project,a.rgb,a.pose_results,a.out)
