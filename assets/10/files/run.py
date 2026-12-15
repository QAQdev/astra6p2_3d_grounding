"""Run from any working directory: python3 path/to/代码/run.py."""
import csv,json,tempfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import reconstruct as recon
from reconstruct import ROOT,decode,img,unit,project,calibrate
from bowl import head_rims,circle
from rotation import rotation_track,exp
from features import palm_track
from multiview import bundle,getprofiles,signed_distance
from mounts import refine_cameras
from contour import refine
from stereo import contact_stereo
from arm import solve_arm

def fk(model,q_deg):
    """Space-frame product of exponentials. Return TCP, approach, closing."""
    R=np.eye(3);t=np.zeros(3)
    for axis,q in zip(np.asarray(model['axes']),np.radians(q_deg)):
        point,direction=axis[:3],axis[3:]
        rot=exp(direction*q)
        t+=R@(point-rot@point)
        R=R@rot
    return (R@model['tip0']+t,R@model['approach0'],R@model['closing0'])

def overlay(f,P,rad,cams,head):
    orig=Image.open(recon.WORK/f'f{f:03d}.jpg').convert('RGB')
    for j,(k,(x,y)) in enumerate(zip([head,cams[0][f],cams[1][f]],[(0,0),(1032,0),(1032,290)])):
        panel=Image.fromarray(img(f,j)).convert('RGBA')
        layer=Image.new('RGBA',panel.size);d=ImageDraw.Draw(layer)
        t=np.linspace(0,2*np.pi,181);pts=circle(P[f],rad,t)
        depth=(pts-k[0])@k[1][2];px=project(pts,k)
        for i in range(len(t)-1):
            near=depth[i]<=np.median(depth)
            if depth[i]>.025 and (near or i%5<3):
                d.line([tuple(px[i]),tuple(px[i+1])],fill=(61,255,130,245 if near else 180),width=2)
        d.rectangle((6,panel.height-24,111,panel.height-6),fill=(15,22,26,210))
        d.text((11,panel.height-22),f'f {f:03d}  {f/24:.3f} s',fill='white')
        orig.paste(Image.alpha_composite(panel,layer).convert('RGB'),(x,y))
    orig.save(ROOT/'叠图'/f'frame_{f:03d}.png')

def first_run(mask,start):
    for f in range(start,len(mask)-2):
        if mask[f:f+3].all():return f
    raise ValueError('three-frame threshold not reached')

def dump(name,value):
    (ROOT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def run():
    decode()
    ks,params=calibrate()
    E=head_rims();M=np.array([palm_track(j) for j in (1,2)])
    rs=np.array([rotation_track(j,ks[j]) for j in (1,2)])
    obs=getprofiles()
    P,tips,cams,rad,h,cl,ap=bundle(ks,E,M,rs,obs)
    P,shape=refine(P,E,rad,h,ks[0])
    P=contact_stereo(P,ks,rad,h)
    tips,cams=refine_cameras(ks,rs,tips,cams,P)
    n=unit(np.c_[P[:,3:],np.ones(252)])
    alpha=np.degrees(np.arccos(np.clip(n[:,2],-1,1)));beta=np.degrees(np.arctan2(n[:,0],n[:,2]))
    low=P[:,2]-h*n[:,2]-.042*np.linalg.norm(n[:,:2],axis=1)
    lift=first_run(low>.005,0);lowered=first_run(low<=.005,100)
    events={key:{'frame':f,'interval':interval} for key,f,interval in [
        ('lift',lift,[lift-1,lift+1]),('shared_start',129,[127,131]),
        ('giver_release',143,[142,144]),('lowered',lowered,[lowered-1,lowered+1])]}
    dump('events.json',events)
    joints=[];pos=[];chain={};peaks=[]
    for j in range(2):
        q,p,model=solve_arm(j,ks,M[j],rs[j],tips[j],ap[j],cl[j]);q=np.degrees(q)
        key=f'a{j+1}';chain[key]=model;joints.append(q);pos.append(p)
        speed=np.linalg.norm((p[4:]-p[:-4])*6,axis=1);f=speed.argmax()+2
        peaks.append((int(f),float(speed.max())))
        check=np.array([fk(model,row)[0] for row in q])
        assert np.max(np.abs(check-p))<1e-8
    headers=['frame']+[f'a{a}_q{i}' for a in (1,2) for i in range(1,8)]
    headers+=[f'{a}_{c}' for a in ['a1','a2','bowl'] for c in 'xyz']+['alpha_deg','beta_deg']
    data=np.column_stack([*joints,*pos,P[:,:3],alpha,beta])
    assert data.shape==(252,25) and np.isfinite(data).all()
    with (ROOT/'trajectory.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(headers)
        for i,row in enumerate(data):w.writerow([i,*[f'{v:.8f}' for v in row]])
    dump('chain.json',chain)
    (ROOT/'叠图').mkdir(exist_ok=True)
    for f in (lift,93,129,143,lowered):overlay(f,P,rad,cams,ks[0])
    # Compare sampled wrist glaze-boundary points with the final forward projection.
    errors=[]
    for j in range(2):
        err=[]
        for f in range(252):
            if len(obs[j][f]):
                poly=project(circle(P[f],rad),cams[j][f])
                err.extend(np.abs(signed_distance(obs[j][f],poly)))
        errors.append(np.percentile(err,[50,90]).round(2).tolist())
    print('WRIST LIP MEDIAN/P90 PIXELS',errors)
    f=125;q=joints[1][f].copy();p,a,c=fk(chain['a2'],q)
    q[0]+=10;q[2]-=10
    alt=fk(chain['a2'],q)
    print('Q1/Q3 10 DEG OPPOSING at 125:',round(np.linalg.norm(alt[0]-p)*1000,2),'mm,',
          round(np.degrees(np.arccos(np.clip(a@alt[1],-1,1))),2),'deg approach')
    print('HEIGHTS mm', {i:round(low[i]*1000,2) for i in [lift-1,lift,lift+1,lift+2,lowered-1,lowered,lowered+1,lowered+2]})
    print('PEAKS',peaks,'BETA',beta.argmax(),beta.max(),beta.argmin(),beta.min(),'CROSSING',np.where(np.diff(np.sign(beta[142:159])))[0]+142)
    print('LIP radius/height',rad,h,'stripe radius/depth',shape)
    print('EVENTS',events)
if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='.rebuild-',dir=ROOT) as tmp:
        recon.WORK=Path(tmp)
        run()
