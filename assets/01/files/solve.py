"""Recover the three signed Panda angles from the supplied fixed-camera clip.

Usage: python solve.py video.mp4
Requires NumPy, Pillow and an ffmpeg executable on PATH.
The sparse pixel picks below were measured on this video. They initialize
bidirectional optical flow. No robot states or angle labels are input.
"""
import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Pixel coordinates (u, v) digitized on 13 frames, with '-' for occlusion.
# The five groups on each line contain:
# 1. Elbow disk, wrist bearing, top of wrist, shoulder screw, inlay end.
# 2-4. Upper arm, forearm and flange rims (two tangencies, then front arc).
# 5. Midpoint of finger pads, base screw and two upper-arm screws.
PIXEL_PICKS = """
  0 | 487,145 500,196 420,105 461,314 - | - - - | - - - | 368.7,187.7 436.3,197.3 403.3,179.3 | 379.5,311.5 414,347 - -
 35 | 496,157 467,196 394,110 460,311 - | - - - | - - - | 338.7,186.7 396.7,199.7 369.3,184 | 336,300 413.7,347 - -
 65 | 505,166 428,191 351,120 457,309 452,164 | - 471.7,234 448.3,215.3 | - - - | 303,187 354.7,202.7 330.3,192.3 | 299,291 412.3,346.7 451,267.7 460,226.3
 95 | 512,172 378,189 307,130 446,311 428,167 | 444.3,219 484,247.7 467.7,227 | 430.3,120.7 448,169 449,145.3 | 266.7,191.3 313,204.3 289.3,196.3 | 267,283.5 410.7,345.7 453.7,272 471,234
125 | 516,170 342,191 287,140 436,310 407,167 | 459.3,222 494.3,257.7 482.3,236.3 | 427.7,131 441.7,177.3 442.3,152.7 | 251.7,197.3 292.7,207.3 272,203 | 254.5,278 408,345.3 452.3,275.3 479.3,237.7
160 | 484,151 296,191 269,144 422,310 369,168 | 452.3,214.3 492.7,247 473.3,226 | 403,123.7 419,171 412.7,146.3 | 235.7,195 271.3,204.7 254,203.3 | 239,265 405.7,344.7 442.3,272 469,230.3
190 | 440,140 270,196 253,142 419,317 336,165 | 432.3,208 479.3,231.7 456,217.7 | 371.7,118.3 389.3,163.7 377.3,141.7 | 222,189.3 - - | 221.5,252 405,344.7 433.3,269.7 451.7,222
220 | 398,140 247,202 242,145 423,320 305,169 | 411,207 462.3,219 436.3,213.3 | 341.3,118 361.7,162 346.7,141.7 | 211,186.7 - - | 211.5,242 405,344.7 425.7,269 432.3,217.7
245 | 362,149 232,212 227,150 423,322 282,179 | 391.7,210.3 444.7,212 418.3,213.3 | 312,125 334.7,163 317.7,146.7 | 199,192.3 - - | 203.5,238.5 405,344.7 417,270.7 413.3,218.3
273 | 343,157 220,219 214,158 426,325 268,186 | 380.3,213.3 433.7,209.7 407,215.3 | 294.3,131.7 316.7,168.3 300.3,153.3 | 188,198 - - | 196,239.5 405,344.7 411.3,272 402.3,220.3
316 | 403,139 243,202 233,145 421,319 305,169 | 412,207 462.3,220 437.7,214 | 338.3,117 361.7,161.3 345,141 | 199.7,188.3 - - | 200.5,245.5 405,344.7 426,269.3 433.7,218
352 | 463,143 278,189 252,138 426,314 351,164 | 440,210.3 484.7,236 463.7,220 | 382,118.3 398.3,167 392.7,142 | 218.3,187 252.4,198 235,195 | 214.5,256 406.3,344.7 441,270 460.7,224.7
391 | 497,157 314,190 270,137 433,312 385.5,164.5 | 451.7,215.7 490.3,247 474.7,227.3 | 408.3,122.7 423.3,169 421,143.7 | 231.7,191.7 272.7,203.3 251.7,198.7 | 232,272 407.7,345 447.3,271 471.7,231.3
"""

def image_picks():
    anchors = {}
    for row in PIXEL_PICKS.strip().splitlines():
        frame, *groups = row.split("|")
        points = []
        for group in groups:
            for pair in group.split():
                points.append((np.nan, np.nan) if pair == "-" else
                              tuple(map(float, pair.split(","))))
        anchors[int(frame)] = np.array(points)
    return anchors

def read_video(path):
    raw = subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-map","0:v:0",
                                   "-fps_mode","passthrough","-f","rawvideo","-pix_fmt","gray","-"])
    frames = np.frombuffer(raw,np.uint8).reshape(-1,480,640)
    if len(frames) != 392:
        raise ValueError("The image picks are for the supplied 640 x 480, 392-frame clip.")
    return frames

def sample(img, xy):
    x = np.clip(xy[...,0],0,img.shape[1]-2)
    y = np.clip(xy[...,1],0,img.shape[0]-2)
    i,j = x.astype(int),y.astype(int)
    a,b = x-i,y-j
    return ((1-b)*((1-a)*img[j,i]+a*img[j,i+1]) +
            b*((1-a)*img[j+1,i]+a*img[j+1,i+1]))

def patch_flow(first, second, p):
    # Weighted, translational inverse-compositional Lucas-Kanade step.
    v = np.arange(-7,8)
    dx,dy = np.meshgrid(v,v)
    off = np.stack((dx,dy),-1).reshape(-1,2)
    grid = p[:,None,:]+off
    template = sample(first,grid)
    gx = (sample(first,grid+[1,0])-sample(first,grid-[1,0]))*.5
    gy = (sample(first,grid+[0,1])-sample(first,grid-[0,1]))*.5
    weight = np.exp(-np.sum(off*off,axis=1)/52)
    grad = np.stack([gx,gy],axis=-1)
    jt = np.swapaxes(grad*weight[None,:,None],1,2)
    normal = jt@grad + np.eye(2)*2
    gain = np.linalg.solve(normal,jt)
    delta = np.zeros_like(p)
    for _ in range(4):
        err = template - sample(second,grid+delta[:,None,:])
        step = (gain@err[...,None])[...,0]
        delta += np.clip(step,-3,3)
        if np.max(np.abs(step)) < .035:
            break
    return p+delta

def track(frames, anchors):
    keys = sorted(anchors)
    out = np.full((len(frames), len(anchors[keys[0]]), 2),np.nan)
    for a,b in zip(keys,keys[1:]):
        for direction in [1,-1]:
            start,end = (a,b) if direction==1 else (b,a)
            keep = np.isfinite(anchors[start][:,0]) & np.isfinite(anchors[end][:,0])
            p = anchors[start][keep].copy()
            out[start,keep] = p
            for i in range(start+direction,end,direction):
                p = patch_flow(frames[i-direction],frames[i],p)
                if direction == 1:
                    out[i,keep]=p
                else:
                    w=(i-a)/(b-a)
                    out[i,keep]=(1-w)*out[i,keep]+w*p
        out[a] = anchors[a]
    out[keys[-1]] = anchors[keys[-1]]
    return out

def disk_measure(img, p, dark, threshold):
    # Retain the component inside the end-cap rim. Its second moments give
    # three independent measurements of the projected circle's shape.
    size = 21 if dark else 26
    x,y = np.rint(p).astype(int)
    roi = img[y-size:y+size+1,x-size:x+size+1]
    mask = (roi<threshold) if dark else (roi>threshold)
    yy,xx = np.indices(mask.shape)
    d = (xx-size)**2+(yy-size)**2
    if not np.any(mask & (d<64)):
        return None
    sy,sx = np.unravel_index(np.argmin(np.where(mask,d,99999)),d.shape)
    binary = Image.fromarray(mask.astype(np.uint8)).copy()
    ImageDraw.floodfill(binary,(int(sx),int(sy)),2)
    rows,cols = np.nonzero(np.asarray(binary)==2)
    if (len(rows)<12 or min(rows.min(),cols.min())==0 or
        max(rows.max(),cols.max())==2*size):
        return None
    pts = np.column_stack([cols+x-size,rows+y-size])
    center=pts.mean(0)
    centered=pts-center
    dirs=np.array([[1.,0],[0,1],[.70710678,.70710678]])
    widths=2*np.sqrt(np.mean((centered@dirs.T)**2,axis=0))
    return center,widths


def snap_hole(img,p):
    if not np.all(np.isfinite(p)):
        return p
    dx,dy=np.meshgrid(np.arange(-5,6),np.arange(-5,6))
    offsets=np.stack([dx,dy],axis=-1)
    a=sample(img,p+offsets)
    # Remove the local lighting slope before finding the dark screw recess.
    plane=(np.mean(a[:,8:])-np.mean(a[:,:3]))/8*dx + (np.mean(a[8:])-np.mean(a[:3]))/8*dy
    contrast=np.maximum(np.percentile(a-plane,68)-(a-plane)-3,0)
    w=contrast**2*np.exp(-(dx*dx+dy*dy)/12)
    return p + np.sum(w[:,:,None]*offsets,axis=(0,1))/(.0001+w.sum())


# Camera parameters are px / m / radians. Distances on the robot are meters.
# The shared calibration vector contains:
# 0:6 camera focal length, shoulder depth, pitch, roll and shoulder pixel;
# 6:12 elbow and wrist cap positions and radii, flange offset;
# 12:20 seam positions, shoulder screw and forearm-inlay local coordinates;
# 20:24 cylinder radii and the axial tool-center offset;
# 24:33 three screw positions in their respective rotating link frames;
# 33:35 in-plane offset of the wrist inlay's apparent bearing center.
# GS gives metrological / image-based prior scales and numerical units.
G0 = np.array([610.,1.36,.205,-.052,414.,304.,
               -.094,.036,-.070,-.064,.070,.030,.192,.195,
               .097,-.012,.001,-.069,.001,.143,.055,.054,.045,.235,.045,.020,-.087,.0,.04,.065,0,.05,-.012,.0,.0])
GS = np.array([40.,.22,.025,.010,3.,4.,
               .014,.004,.012,.018,.012,.004,.020,.025,
               .012,.018,.018,.017,.016,.018,.007,.007,.005,.025,.045,.045,.020,.045,.045,.040,.045,.045,.015,.016,.016])

def model(q,g):
    """Panda modified DH forward kinematics, expressed in a shoulder frame.

    q1 is yaw relative to the camera's horizontal axes. The unobservable
    constant base yaw is absorbed here. q2 through q6 use Panda zero poses
    and the right-hand convention. q7 rotates about the tool axis and has
    no effect on the axial wrist landmarks or the 3-D finger midpoint.
    The axes x2, z3, x3, ... below are the columns of the DH rotations.
    """
    r=np.column_stack([np.cos(q[:,0]),np.sin(q[:,0]),np.zeros(len(q))])
    t=np.column_stack([-r[:,1],r[:,0],r[:,2]])
    up=np.zeros_like(r); up[:,2]=1
    c,s=np.cos(q).T[:,:,None],np.sin(q).T[:,:,None]
    x2=c[1]*r-s[1]*up
    z3=s[1]*r+c[1]*up
    x3=c[2]*x2+s[2]*t
    y3=-s[2]*x2+c[2]*t
    z4=-y3
    elbow=.316*z3+.0825*x3
    x4=c[3]*x3+s[3]*z3
    z5=-s[3]*x3+c[3]*z3
    wrist=elbow-.0825*x4+.384*z5
    x5=c[4]*x4+s[4]*y3
    z6=s[4]*x4-c[4]*y3
    x6=c[5]*x5+s[5]*z5
    z7=s[5]*x5-c[5]*z5
    tool=wrist+.088*x6
    cap=elbow+g[6]*z4
    top=tool+g[9]*z7
    pts=np.stack([cap,wrist+g[8]*z6+g[33]*x5+g[34]*z5,top,tool+g[10]*z7,
                  g[12]*z3,wrist-g[13]*z5,
                  g[14]*t+g[15]*x2+g[16]*z3,
                  wrist+g[17]*z6+g[18]*x5-g[19]*z5],axis=1)
    return pts,(x3,z3,x6,z6),(r,t,x2,z3,x3,y3,elbow,x4,z5,wrist,x5,z6,x6,z7,tool)

def project(p,g):
    f,depth,pitch,roll,u,v=g[:6]
    cp,sp,cr,sr=np.cos(pitch),np.sin(pitch),np.cos(roll),np.sin(roll)
    x,y,z=p[...,0],p[...,1],p[...,2]
    down=-sp*y-cp*z
    d=depth+cp*y-sp*z
    return np.stack([(f*(cr*x-sr*down)+(u-319.5)*depth)/d+319.5,
                     (f*(sr*x+cr*down)+(v-239.5)*depth)/d+239.5],axis=-1)

def projected(q,g):
    pts,axes,_=model(q,g)
    uv=project(pts,g)
    widths=[]
    for k,(i,radius) in enumerate([(0,g[7]),(2,g[11])]):
        center=pts[:,i]
        a,b=axes[2*k:2*k+2]
        # Perspective differential across a small circle.
        h=(project(center+radius*a,g)-project(center-radius*a,g))/2
        v=(project(center+radius*b,g)-project(center-radius*b,g))/2
        h=np.column_stack([h,h.sum(1)/np.sqrt(2)])
        v=np.column_stack([v,v.sum(1)/np.sqrt(2)])
        widths.append(np.sqrt(h*h+v*v))
    return uv,np.stack(widths,axis=1)


def seam_projection(q,g):
    pts,axes,fc=model(q,g)
    normals=[fc[3],fc[8],fc[13]]
    pitch,roll=g[2:4]
    cr,sr=np.cos(roll),np.sin(roll)
    a,b=(g[4:6]-[319.5,239.5])*g[1]/g[0]
    X,Y=cr*a+sr*b,-sr*a+cr*b
    camera=np.array([-X,np.sin(pitch)*Y-np.cos(pitch)*g[1],
                       np.cos(pitch)*Y+np.sin(pitch)*g[1]])
    points=[]
    for j,(ip,vec) in enumerate(zip([4,5,3],normals)):
        center=pts[:,ip]
        ray=camera-center
        perp=ray-np.sum(ray*vec,axis=1,keepdims=True)*vec
        distance=np.linalg.norm(perp,axis=1,keepdims=True)
        front=perp/distance
        side=np.cross(front,vec)
        # The small offset from an orthographic diameter follows from
        # tangency of the viewing ray and the cylindrical outer surface.
        radius=g[20+j]
        offset=front*radius**2/distance
        lateral=side*radius*np.sqrt(np.maximum(0,1-(radius/distance)**2))
        lo=project(center+offset-lateral,g)
        hi=project(center+offset+lateral,g)
        # For the forearm the upper endpoint is more stable near vertical.
        k=1 if j==1 else 0
        swap=(lo[:,k]>hi[:,k])[:,None]
        points.extend([np.where(swap,hi,lo),np.where(swap,lo,hi),
                       project(center+radius*front,g)])
    return np.stack(points,axis=1)

def residuals(q,g,obs,ell):
    uv,width=projected(q,g)
    sigma=np.array([1.4,3.2,1.6,1.0,2.8])
    err=(uv[:,[0,1,2,6,7]]-obs[:,:5])/sigma[None,:,None]
    e=(width-ell)/np.array([1.0,1.2])[None,:,None]
    limits=np.deg2rad([[-360.,360.],[-101.,101.],[-166.,166.],
                       [-176.,-4.],[-166.,166.],[-1.,215.]])
    rim=seam_projection(q,g)
    rim_err=(rim-obs[:,5:14])/1.6
    for j in (0,3,6):
        edge=rim[:,j+1]-rim[:,j]
        edge/=np.linalg.norm(edge,axis=1,keepdims=True)+1e-9
        norm=np.stack([-edge[:,1],edge[:,0]],axis=1)
        rim_err[:,j+2]=np.column_stack([np.sum(rim_err[:,j+2]*norm,axis=1),np.zeros(len(q))])
    _,_,fc=model(q,g)
    r,t,x2,z3,x3,y3,el,x4,z5,wr,x5,z6,x6,z7,to=fc
    extra=np.stack([to+g[23]*z7,
                    g[24]*r+g[25]*t+g[26]*np.array([0,0,1]),
                    g[27]*x2+g[28]*t+g[29]*z3,
                    g[30]*x2+g[31]*t+(g[12]+g[32])*z3],axis=1)
    material=(project(extra,g)-obs[:,14:])/np.array([2.0,.55,.8,.8])[None,:,None]
    lim=(q-np.clip(q,limits[:,0],limits[:,1]))/.025
    prior=(q-np.deg2rad([-130,-16,0,-90,0,85]))/np.deg2rad([120,80,65,100,80,100])
    return np.nan_to_num(np.column_stack([err.reshape(len(q),-1),e.reshape(len(q),-1),rim_err.reshape(len(q),-1),material.reshape(len(q),-1),lim,prior]))

def global_residual(g):
    floor=project(np.array([[0.,0.,-.333]]),g)[0]
    # The projected base axis intersects the mounting table under the round
    # base column. The asymmetric mounting foot extends right of this point.
    vscale=g[0]/np.tan(g[2])
    vp=np.array([319.5-np.sin(g[3])*vscale,239.5+np.cos(g[3])*vscale])
    return np.r_[(g-G0)/GS,(floor-[417,443])/[2.8,3.5],(vp-[470,3131])/[15,90],
                 (np.hypot(g[30],g[31])-g[20])/.005]

def linearize(q,g,obs,ell,globals_free):
    res=residuals(q,g,obs,ell)
    jac=[]
    for j in range(6):
        dq=np.zeros(6);dq[j]=.0001
        jac.append((residuals(q+dq,g,obs,ell)-res)/.0001)
    A=np.stack(jac,axis=-1)
    if not globals_free:
        return res,A,None
    jac=[]
    for j in range(len(g)):
        dg=np.zeros_like(g);dg[j]=.0001*GS[j]
        jac.append((residuals(q,g+dg,obs,ell)-res)/.0001)
    return res,A,np.stack(jac,axis=-1)

def fit(q,g,obs,ell,adjust=False,iterations=30):
    # Block elimination leaves only a small dense shared-calibration system.
    damp=.2
    def objective(r,gr):
        return np.sum(9*(np.sqrt(1+(r/3)**2)-1))+.5*np.sum(gr*gr)
    for _ in range(iterations):
        res,A,B=linearize(q,g,obs,ell,adjust)
        gr=global_residual(g)
        old=objective(res,gr)
        weight=(1+(res/3)**2)**(-.25)
        Aw=A*weight[:,:,None]
        rw=res*weight
        at=Aw.transpose(0,2,1)
        normal=at@Aw
        eye=np.eye(6)
        normal+=eye[None,:,:]*(damp*(np.diagonal(normal,axis1=1,axis2=2)[:,None,:]+1))
        inv=np.linalg.inv(normal)
        ar=(at@rw[:,:,None])
        if adjust:
            Bw=B*weight[:,:,None]
            ab=np.einsum("nki,nij->nkj",at,Bw)
            bt=Bw.transpose(0,2,1)
            G=np.column_stack([(global_residual(g+.0001*GS*np.eye(len(g))[j])-gr)/.0001
                               for j in range(len(g))])
            D=np.einsum("nki,nij->kj",bt,Bw)+np.einsum("ik,ij->kj",G,G)
            xx=ab.transpose(0,2,1)@inv
            reduced=D-np.einsum("nki,nij->kj",xx,ab)+np.diag(damp*(np.diag(D)+1))
            rhs=np.einsum("nki,ni->k",bt,rw)-np.einsum("nki,ni->k",xx,ar[:,:,0])+np.einsum("ik,i->k",G,gr)
            step=-np.linalg.solve(reduced,rhs)
            dq=-(inv@(ar+ab@step[:,None]))[:,:,0]
            gn=g+GS*step
        else:
            dq=-(inv@ar)[:,:,0]
            gn=g
        qn=q+dq
        new=objective(residuals(qn,gn,obs,ell),global_residual(gn))
        if new < old:
            q,g=qn,gn
            damp=max(damp/2.5,1e-7)
            if old-new < 1e-6*(1+old):
                break
        else:
            damp=min(damp*6,1e7)
    return q,g

def initial_angles(ids):
    phase=np.interp(ids,[0,90,150,265,391],[0,.46,.7,1,.58])
    a=np.column_stack([-80-97*phase,-23*np.ones_like(phase),-10*phase,
                       -90*np.ones_like(phase),10*phase,88*np.ones_like(phase)])
    return np.deg2rad(a)

def get_observations(frames):
    anchors=image_picks()
    screw_indices=[3,15,16,17]
    for n,points in anchors.items():
        for j in screw_indices:
            points[j]=snap_hole(frames[n],points[j])
    obs=track(frames,anchors)
    ell=np.full((len(frames),2,3),np.nan)
    for i,img in enumerate(frames):
        for k,idx in enumerate([0,2]):
            estimates=[]
            for thr in ([114,127,139] if k==0 else [47,57,65]):
                m=disk_measure(img,obs[i,idx],k==1,thr)
                if m is None or np.linalg.norm(m[0]-obs[i,idx])>8:
                    continue
                if k==1 and (i<178 or i>335 or m[1][0]<11):
                    continue
                estimates.append(np.r_[m[0],m[1]])
            if estimates:
                est=np.median(estimates,axis=0)
                obs[i,idx]=est[:2]
                ell[i,k]=est[2:]
        for j in screw_indices:
            obs[i,j]=snap_hole(img,obs[i,j])
    return obs,ell

def smooth_angles(q):
    # A local quadratic fit suppresses pixel quantization while preserving
    # curved motion and one-sided endpoint estimates.
    out=np.empty_like(q)
    for i in range(len(q)):
        ids=np.arange(max(0,i-6),min(len(q),i+7))
        x=(ids-i)/6
        A=np.stack([np.ones_like(x),x,x*x],axis=1)
        w=np.exp(-x*x)
        out[i]=np.linalg.lstsq(A*w[:,None],q[ids]*w[:,None],rcond=None)[0][0]
    return out

def solve(path):
    frames=read_video(path)
    obs,ell=get_observations(frames)
    anchors=np.array(sorted(image_picks()))
    q,g=fit(initial_angles(anchors),G0,obs[anchors],ell[anchors],iterations=35)
    q,g=fit(q,g,obs[anchors],ell[anchors],adjust=True,iterations=65)
    frame_ids=np.arange(len(frames))
    guesses=np.column_stack([np.interp(frame_ids,anchors,col) for col in q.T])
    q,g=fit(guesses,g,obs,ell,iterations=25)
    if not np.all(np.isfinite(q)):
        raise ArithmeticError("IK returned a non-finite pose.")
    return smooth_angles(q),g,obs,ell

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    args=parser.parse_args()
    q,_,_,_=solve(args.video)
    result=np.rad2deg(q[:,[1,3,5]])
    output=Path("joint_angles.csv")
    with output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["frame_index","j2_deg","j4_deg","j6_deg"])
        for frame,angles in enumerate(result):
            writer.writerow([frame,*[f"{a:.5f}" for a in angles]])
    print(f"Wrote {len(result)} frames to {output}")

if __name__=="__main__":
    main()

