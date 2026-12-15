"""从原视频生成完整提交。运行命令见 README.md。"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from geometry import unit
from arm import forward
from measure import measure,decode
from bowl import fitbowls,prepare
from refine_bowl import refine
from wrist import rotations
from upperfit import upper_observations
from nearview import trace
from solve_arm import solve
from kinematics import fk,dimensions
from figures import figures

HEADER='frame,q1_deg,q2_deg,q3_deg,q4_deg,q5_deg,q6_deg,q7_deg,tip_x,tip_y,tip_z,rim_x,rim_y,rim_z,tilt_deg,tilt_x_deg'.split(',')
def crossing(z):
    hit=z>.005
    ids=np.flatnonzero(hit[:-2]&hit[1:-1]&hit[2:])
    if not len(ids):raise ValueError('没有连续三帧满足阈值')
    return int(ids[0])
def lift_event(p,n):
    H=p[0,2]
    def low(r):return p[:,2]-H*n[:,2]-r*np.linalg.norm(n[:,:2],axis=1)
    z=low(.040)
    t=crossing(z)
    # 用外部视角约 2 px 的高度读数误差考察阈值敏感性。
    ts=[]
    for r in [.030,.040,.050]:
        for offset in [-.004,0,.004]:
            ts.append(crossing(low(r)+offset))
    return {'lift':{'frame':t,'interval':[min(ts),max(ts)]}},z
def write_json(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def export(out,video,c,d,h,v,e,l,p,r,q,g,mount,alt):
    E,L,_,_,org,axes,closing=forward(q,g)
    tip=E[:,-1];approach=axes[:,6]
    chain=dict(axes=np.c_[org[0],axes[0]].tolist(),tip0=tip[0].tolist(),
               approach0=approach[0].tolist(),closing0=closing[0].tolist())
    write_json(out/'chain.json',chain)
    n=unit(np.c_[p[:,3:],np.ones(168)])
    tilt=np.rad2deg(np.arccos(np.clip(n[:,2],-1,1)))
    signed=np.rad2deg(np.arctan2(n[:,0],n[:,2]))
    angles=np.rad2deg(q-q[0]);rows=np.c_[angles,tip,p[:,:3],tilt,signed]
    with (out/'trajectory.csv').open('w',newline='',encoding='utf8') as dst:
        wr=csv.writer(dst);wr.writerow(HEADER)
        for i,row in enumerate(rows):wr.writerow([i,*[f'{x:.8f}' for x in row]])
    events,low=lift_event(p,n);write_json(out/'events.json',events)
    # 独立的空间指数积按提交精度回读，另取录像范围内的随机角组合。
    saved=json.loads((out/'chain.json').read_text())
    sheet=np.loadtxt(out/'trajectory.csv',delimiter=',',skiprows=1)
    assert sheet.shape==(168,16) and np.array_equal(sheet[:,0],np.arange(168)) and np.isfinite(sheet).all()
    assert np.all(sheet[0,1:8]==0) and list(saved)==['axes','tip0','approach0','closing0']
    assert np.max(np.abs(np.linalg.norm(np.array(saved['axes'])[:,3:],axis=1)-1))<1e-10
    assert abs(np.dot(saved['approach0'],saved['closing0']))<1e-10
    recovered=[fk(saved,row[1:8]) for row in sheet]
    elbows=np.array([a['elbow'] for a in recovered]);err=np.max(np.abs(np.array([a['tip'] for a in recovered])-sheet[:,8:11]))
    assert err<1e-7
    mix=np.random.default_rng(71).uniform(angles.min(0),angles.max(0),(32,7))
    ref=forward(q[0]+np.deg2rad(mix),g)
    tool,_,_,_,og,ax,cl=ref
    for j,ang in enumerate(mix):
        calc=fk(saved,ang)
        for k,target in [('tip',tool[j,-1]),('elbow',og[j,3]),('wrist',og[j,5]),('approach',ax[j,6]),('closing',cl[j])]:
            assert np.linalg.norm(calc[k]-target)<1e-7
    from audit import camera_poses,audit,sensitivity
    ctr,rot=camera_poses(axes,closing,L,g,mount)
    diffs=sensitivity(mix,ref,alt,g)
    audit(out,c,d,h,v,E,L,e,l,p,r,g,axes,closing,elbows,org,n,low,ctr,rot,alt,diffs,mix)
    figures(video,out,c,d,elbows,tip,p,r,h,ctr,rot,low,events['lift']['frame'])
    from report import write_report
    write_report(out,c,d,h,v,e,l,p,r,q,g,mount,alt,E,L,org,axes,closing,elbows,tip,angles,n,tilt,signed,events,low,dimensions(saved),err,diffs)
def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--video',type=Path,required=True)
    pa.add_argument('--out',type=Path,required=True)
    args=pa.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    from deskfit import fit_cameras
    c,d,h,v,_=fit_cameras(args.video)
    print('标定固定视角，读取逐帧端盖、掌部与碗沿观测。',flush=True)
    e,l,edge,xx=measure(args.video);far=prepare(args.video,edge,xx)
    p,r=fitbowls(c,d,edge,xx,far)
    from supports import supports
    support=supports(args.video)
    p=refine(decode(args.video),c,d,p,r,support)
    from lipfit import polish
    p,_=polish(c,d,r,p,support,args.video)
    print('拟合七轴运动链与腕相机，并计算尺寸敏感性。',flush=True)
    _,_,ref,scene=rotations(args.video,d.f);up=upper_observations(args.video)
    near=trace(decode(args.video))
    q,g,mount,alt=solve(c,d,h,e,l,p,ref,scene,up,near,r,sensitivity=True)
    export(out,args.video,c,d,h,v,e,l,p,r,q,g,mount,alt)
    print('已写出轨迹、运动链、事件、报告和四张叠图，正运动学回读通过。')
if __name__=='__main__':main()

