"""Deterministic orthographic seated mannequin pilot. All coordinates and radii in metres."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from schema import JOINTS,SIZE


def frame(actor,action,t):
    rng=np.random.default_rng(750+actor)
    width=rng.uniform(.34,.46)
    length=rng.uniform(.245,.32)
    shirt=rng.integers(45,195,3).tolist()
    skin=[199,151,110]
    a=np.sin(t)
    points=np.zeros((8,3))
    pieces=[]
    def sphere(pos,r,color,body,owners=()):
        pieces.append(dict(center=np.asarray(pos).tolist(),radius=float(r),color=color,body=body,owners=list(owners)))
    def tube(start,end,r,color,body,owners=()):
        for pos in np.linspace(start,end,max(2,int(np.linalg.norm(np.array(end)-start)/(r*.65)))):
            sphere(pos,r,color,body,owners)
    lean=.16*a if action=='Side Lean' else .018*a
    twist=.22*a if action=='Torso Twist' else 0.
    for side,sgn in [(0,1),(1,-1)]:
        sh=np.array([sgn*width/2+lean,-.28,sgn*twist])
        hip=np.array([sgn*.145,.25,0.])
        u,v=[sgn*.22,.8,-.32],[sgn*.1,.62,-.70]
        if action=='Side Reach': u,v=[sgn, .24*a,0],[sgn,-.22*a,-.15]
        if action=='Forward Reach': u,v=[sgn*.25,.24+a*.24,-1],[sgn*.12,.22*a,-1]
        if action=='Clap': u,v=[sgn*.45,.5,-.72],[-sgn*(.6+.39*a),-.45,-.44]
        if action=='Arm Cross': u,v=[-sgn*.5,.5,-.6],[-sgn,-.35+side*.28,-.4]
        if action=='Arm Circle': u,v=[sgn*np.cos(t),np.sin(t),-.5],[sgn*np.cos(t+.3),np.sin(t+.3),-.55]
        if action=='Elbow Flexion': u,v=[sgn*.2,1,0],[sgn*.25,a,-.6]
        elbow=sh+length*np.array(u)/np.linalg.norm(u)
        wrist=elbow+length*.88*np.array(v)/np.linalg.norm(v)
        points[[side,side+2,side+4,side+6]]=[sh,elbow,wrist,hip]
        tube(sh,elbow,.062,shirt,True,(side,side+2))
        tube(elbow,wrist,.047,skin,True,(side+2,side+4))
        sphere(wrist,.055,skin,True,(side+4,))
        knee=hip+np.array([.02*sgn,.06,-.33])
        tube(hip,knee,.078,[52,65,78],True,(side+6,))
        tube(knee,knee+[0,.32,.025],.055,[52,65,78],True)
        # Rear wheel in the vertical YZ plane.
        for phi in np.linspace(0,2*np.pi,44,endpoint=False):
            sphere([sgn*.265,.39+.24*np.sin(phi),.035+.24*np.cos(phi)],.024,[50,57,64],False)
    for s in np.linspace(0,1,8):
        p=(1-s)*points[6:8].mean(0)+s*points[:2].mean(0)
        tube(p+[-.11,0,0],p+[.11,0,0],.107,shirt,True)
    sphere(points[:2].mean(0)+[0,-.19,-.015],.115,skin,True)
    tube([-.22,.29,.09],[.22,.29,.09],.065,[64,75,85],False)
    yaw=.13+actor*.065+.08*np.sin(t)
    rot=np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])
    shift=[0,0,2.4]
    for part in pieces: part['center']=(rot@part['center']+shift).tolist()
    return points@rot.T+shift,pieces,rot.tolist(),shirt


def make(out):
    out.mkdir(parents=True,exist_ok=False)
    for sub in ['rgb','mask','depth','scene']: (out/sub).mkdir()
    records=[]
    yy,xx=np.mgrid[:SIZE,:SIZE]
    actions=['Side Reach','Forward Reach','Clap','Elbow Flexion','Side Lean','Torso Twist','Arm Cross','Arm Circle']
    for actor in range(4):
        train=actor<3
        for action in (actions[:6] if train else actions[6:]):
            for phase in range(4):
                t=phase*np.pi/2+.22*actor
                xyz,pieces,rotation,shirt=frame(actor,action,t)
                scale=76.+actor*1.8
                cx,cy=63.5,61.5
                xy=xyz[:,:2]*scale+[cx,cy]
                z=np.full((SIZE,SIZE),np.inf)
                owner=np.full((SIZE,SIZE),-1,int)
                foreground=np.zeros_like(z,bool)
                rgb=np.zeros((SIZE,SIZE,3),np.uint8)
                rgb[:]=[40+actor*10,54+phase*5,72+actor*8]
                for i,part in enumerate(pieces):
                    x,y,zc=part['center']
                    radius=part['radius']
                    dx=(xx-cx)/scale-x
                    dy=(yy-cy)/scale-y
                    radicand=radius**2-dx**2-dy**2
                    dz=np.sqrt(np.maximum(radicand,0))
                    front=zc-dz
                    use=(radicand>=0)&(front<z)
                    z[use]=front[use]
                    owner[use]=i
                    foreground[use]=part['body']
                    shade=np.clip(.7+.25*dz[use]/radius-.12*dy[use]/radius,.45,1.)
                    rgb[use]=(shade[:,None]*part['color']).astype('uint8')
                joints=[]
                for j,(x,y) in enumerate(xy):
                    ix,iy=np.rint([x,y]).astype(int)
                    seen=(0<=ix<SIZE and 0<=iy<SIZE and owner[iy,ix]>=0 and j in pieces[owner[iy,ix]]['owners'])
                    joints.append(dict(x=x,y=y,state='visible' if seen else 'occluded',confidence=float(seen)))
                n=len(records)
                stem=f'{n:03d}'
                Image.fromarray(rgb).save(out/f'rgb/{stem}.png')
                Image.fromarray(foreground.astype('uint8')*255).save(out/f'mask/{stem}.png')
                np.save(out/f'depth/{stem}.npy',np.where(np.isfinite(z),z,np.nan).astype('float32'))
                # Unity importer uses camera-space X right, Y up, Z forward.
                scene=dict(parts=[dict(x=p['center'][0],y=-p['center'][1],z=p['center'][2],radius=p['radius'],
                    r=p['color'][0],g=p['color'][1],b=p['color'][2]) for p in pieces],scale=scale,cx=cx,cy=cy)
                (out/f'scene/{stem}.json').write_text(json.dumps(scene))
                records.append(dict(image=f'rgb/{stem}.png',source_from_input=[[1,0,0],[0,1,0]],source_size=[SIZE,SIZE],
                    joints=joints,joints_camera_m=xyz.tolist(),mask=f'mask/{stem}.png',depth_m=f'depth/{stem}.npy',
                    camera=dict(projection='orthographic',pixels_per_metre=scale,cx=cx,cy=cy,world_to_camera_rotation=rotation,
                                translation_m=[0,0,2.4],axes='X right, Y down, Z forward'),
                    actor=actor,choreography=action,action=action,frame=n,split='train' if train else 'synthetic_test',
                    label_source='synthetic_geometry',group=f'actor{actor}_{action}'))
    (out/'manifest.json').write_text(json.dumps(dict(records=records,joint_order=JOINTS),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    make(p.parse_args().out)
