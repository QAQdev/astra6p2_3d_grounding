"""Estimate the seven Panda angles from the fixed-camera task clip.

Usage: python solve.py video.mp4
Requires Python 3, NumPy, and ffmpeg/ffprobe on PATH. No network or model files.
The sparse 2-D annotations below were measured on the supplied 640 x 480 video.
Run from any directory. The CSV is written next to the input video.
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np


# Each pair is an image measurement (x right, y down), in source pixels.
# Columns: near shoulder, elbow cap, opposite elbow cap, wrist pivot on
# the striped cover, end of the white stripe, axial wrist cover, collar at
# the white/metal boundary, and the two rubber fingertips. '-' means hidden.
ANNOTATIONS = """
0   373,299 498,167 - 271,178 365,151 242,132 240,196 228,277 244,265
50  371,299 452,134 - 268,116 351,118 242,59 - 294,169 326,143
104 371,299 455,136 - 285,114 360,115 261,50 - 323,150 356,129
130 365,300 437,145 - 226,96 324,101 190,20 - 231,142 272,124
175 373,301 460,144 - 233,68 347,83 - 180,50 138,123 168,110
231 391,301 472,137 - 265,60 364,76 - 202,36 143,116 -
255 395,301 507,162 - 324,58 416,84 - 227,63 201,140 186,135
282 399,300 511,164 - 385,24 455,70 - 279,61 310,180 260,185
347 405,301 483,143 - 340,25 407,53 228,71 286,137 394,189 349,237
372 407,301 453,130 - 310,56 373,57 181,79 231,152 324,244 262,285
392 407,300 423,127 - 293,108 346,80 160,79 174,177 241,316 156,337
420 405,301 395,137 - 308,211 334,135 180,112 166,225 186,400 97,389
449 404,302 381,138 - 310,229 320,152 172,120 155,238 174,418 89,405
470 400,300 401,131 - 308,266 331,169 178,208 178,315 222,450 151,444
492 395,301 418,129 - 295,296 330,201 182,267 204,355 258,460 204,457
538 387,301 414,131 - 285,323 321,222 185,291 209,370 264,458 212,457
568 375,301 410,134 - 254,308 308,217 172,260 - 210,405 178,382
600 361,301 349,129 - 242,303 284,214 169,275 - - -
646 357,300 319,131 - 239,305 270,220 165,283 - - -
673 354,302 326,122 - 266,267 295,207 233,218 - 238,320 259,299
733 354,301 327,120 414,124 284,250 306,194 276,196 - 284,301 302,282
765 350,298 347,115 439,123 322,183 339,151 - - - -
784 347,298 336,116 442,123 333,158 - - - - -
800 345,297 329,124 429,122 - - - - - -
815 345,297 323,127 429,123 - - - - 410,179 -
848 345,298 322,134 428,132 - - - - 411,176 -
863 346,298 332,122 441,122 317,129 - 342,81 - - -
869 347,298 341,115 443,123 304,124 326,105 327,78 - - 339,179
877 350,298 350,114 442,125 285,122 315,108 308,81 - 333,185 311,183
910 367,301 366,116 - 215,118 277,104 227,80 218,143 219,205 -
972 367,301 364,116 - 194,130 263,107 199,82 190,153 169,211 207,208
1003 370,300 433,129 - 227,146 311,122 212,103 210,165 194,239 222,232
1040 373,299 479,154 - 254,163 348,137 229,119 225,184 217,264 232,255
"""


def annotations():
    rows = [row.split() for row in ANNOTATIONS.strip().splitlines()]
    frames = np.array([int(row[0]) for row in rows])
    points = np.array([[[np.nan, np.nan] if p == '-' else list(map(float, p.split(',')))
                        for p in row[1:]] for row in rows])
    return frames, points

LIMITS = np.array([[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973],
                   [-3.0718, -0.0698], [-2.8973, 2.8973], [-0.0175, 3.7525],
                   [-2.8973, 2.8973]])
NEUTRAL = np.deg2rad([0, -40, 0, -130, 0, 90, 45])
# Focal length, range to shoulder in metres, its pixel coordinates, downward
# pitch and roll, then lengths/offsets in metres. Normalized fit variables
# allow camera and marker parameters to be adjusted on their natural scales.
DEFAULT = np.array([580, 1.22, 376, 283, .36, .0, .055, .065, .052,
                    0, .045, -.160, -.055, .050, .212, .040, .036, .148, .068, .19, .26, .033, 0., 0., .085])
SCALE = np.array([100, .25, 12, 10, .13, .012, .012, .012, .012,
                  .020, .015, .029, .015, .016, .012, .004, .004, .009, .006, .015, .025, .004, .012, .012, .018])


def rz(theta):
    c, s = np.cos(theta), np.sin(theta)
    mat = np.zeros((len(c), 3, 3))
    mat[:, 0, 0], mat[:, 0, 1] = c, -s
    mat[:, 1, 0], mat[:, 1, 1], mat[:, 2, 2] = s, c, 1
    return mat


def rx(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


# Modified DH. Translations use the preceding frame, followed by local Rz(q).
DH = [(0, 0, .333), (0, -np.pi/2, 0), (0, np.pi/2, .316),
      (.0825, np.pi/2, 0), (-.0825, -np.pi/2, .384),
      (0, np.pi/2, 0), (.088, np.pi/2, 0)]
PRE_ROT = [rx(alpha) for _, alpha, _ in DH]
PRE_T = [r @ np.array([a, 0, d]) for (a, _, d), r in zip(DH, PRE_ROT)]


def forward(q, p):
    rotations, origins = [], []
    rot = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    pos = np.zeros((len(q), 3))
    for i, (r, t) in enumerate(zip(PRE_ROT, PRE_T)):
        pos = pos + rot @ t
        rot = rot @ r @ rz(q[:, i])
        rotations.append(rot)
        origins.append(pos)
    r2, r4, r5, r6, r7 = [rotations[i] for i in (1, 3, 4, 5, 6)]
    o2, o4, o6, o7 = [origins[i] for i in (1, 3, 5, 6)]
    hand_y = r7 @ np.array([2**-.5, 2**-.5, 0])  # hand Rz(-pi/4)
    mid = o7 + p[14] * r7[:, :, 2]
    points = np.stack([o2 + p[6]*r2[:, :, 2], o4 - p[7]*r4[:, :, 2],
                     o4 + p[24]*r4[:, :, 2],
                     o6 - p[8]*r6[:, :, 2]+p[22]*r5[:,:,0]+p[23]*r5[:,:,2],
                     o6 + r5 @ p[9:12], o7 + p[12]*r7[:, :, 2],
                     o7 + p[13]*r7[:, :, 2], mid-p[15]*hand_y,
                     mid+p[15]*hand_y, o2-p[6]*r2[:, :, 2],
                     o7+p[17]*r7[:, :, 2]-p[18]*hand_y,
                     o2+p[19]*rotations[2][:,:,2], o6-p[20]*r5[:,:,2]], axis=1)
    return points, np.stack((-r4[:, :, 2], -r7[:, :, 2]),axis=1)


def project(q, g, base_yaw=0.):
    p = DEFAULT + SCALE*g
    xyz, normal = forward(q, p)
    xyz = xyz - [0, 0, .333]
    f, depth, u, v, pitch, roll = p[:6]
    # Base +X follows the long mounting edge toward image left.
    rot = np.array([[-1, 0, 0], [0, np.sin(pitch), -np.cos(pitch)],
                    [0, -np.cos(pitch), -np.sin(pitch)]])
    rot = rz(np.array([roll]))[0] @ rot @ rz(np.array([base_yaw]))[0]
    cam = xyz @ rot.T + [(u-320)*depth/f, (v-240)*depth/f, depth]
    uv = cam[:, :, :2]/np.maximum(.10, cam[:, :, 2:])
    # Jacobian of perspective projection at the circular elbow insert.
    # The extrema along four directions measure both tilt and apparent scale.
    direction = np.array([[1,0], [0,1], [.70710678,.70710678], [.70710678,-.70710678]])
    plane = np.empty((len(q),2,4,3))
    plane[..., :2] = direction
    plane[..., 2] = -np.einsum("nli,di->nld",uv[:,[1,5]],direction)
    n_cam = (normal @ rot.T)[:,:,None,:]
    in_plane = plane - (plane*n_cam).sum(-1,keepdims=True)*n_cam
    radii = f*p[[16,21]][None,:,None]/cam[:,[1,5],2,None]*np.linalg.norm(in_plane,axis=-1)
    return np.concatenate(([320,240] + f*uv, radii.reshape(-1,4,2)),axis=1)


def jacobian(q, g, pred):
    eps = .00005
    return np.stack([(project(q + e*eps, g) - pred)/eps
                     for e in np.eye(7)], axis=-1)


def pose_residual(q, obs, weight, g, anchor, prior):
    delta = project(q, g) - obs
    return (weight[..., None] * delta**2).sum((1,2)) + (((q-anchor)*prior)**2).sum(1)


def fit_poses(q, obs, weight, g, anchor, prior, iterations=25):
    damp = np.full(len(q), 4.)
    for _ in range(iterations):
        pred = project(q, g)
        j = jacobian(q, g, pred).reshape(len(q), -1, 7)
        w = np.repeat(weight, 2, axis=1)
        jt = np.swapaxes(j*w[..., None], 1, 2)
        h = jt @ j
        ii = np.arange(7)
        h[:, ii, ii] += damp[:, None] + prior**2
        rhs = (jt @ (obs-pred).reshape(len(q), -1, 1))[..., 0] + prior**2*(anchor-q)
        step = np.linalg.solve(h, rhs[..., None])[..., 0]
        candidate = np.clip(q + np.clip(step, -.35, .35), *LIMITS.T)
        take = (pose_residual(candidate, obs, weight, g, anchor, prior)
                < pose_residual(q, obs, weight, g, anchor, prior))
        q = np.where(take[:, None], candidate, q)
        damp = np.clip(damp*np.where(take, .5, 5.), .02, 1e8)
    return q


def calibrate(q, g, obs, weight, use, iterations=30):
    # Joint camera/landmark bundle adjustment. Eliminate the independent
    # seven-parameter pose blocks before solving the small global system.
    q, obs, weight = q[use].copy(), obs[use], weight[use]
    damp = 4.
    reg = 20.  # variance of a manual image measurement, in squared pixels
    def cost(angles, globals_):
        residual = project(angles, globals_)-obs
        r=np.linalg.norm(residual,axis=-1)
        return (weight*np.where(r<=6,r*r,12*r-36)).sum() + reg*(globals_@globals_)
    for _ in range(iterations):
        pred = project(q, g)
        root_w = np.sqrt((weight/np.maximum(1.,np.linalg.norm(obs-pred,axis=-1)/6.))[..., None])
        err = ((obs-pred)*root_w).reshape(len(q), -1, 1)
        a = (jacobian(q,g,pred)*root_w[..., None]).reshape(len(q),-1,7)
        b = np.stack([((project(q,g+e*.0001)-pred)*root_w).reshape(len(q),-1)/.0001
                      for e in np.eye(len(g))],axis=-1)
        at, bt = a.transpose(0,2,1), b.transpose(0,2,1)
        h = at@a + damp*np.eye(7)
        ab, ar = at@b, at@err
        ia, ir = np.linalg.solve(h,ab), np.linalg.solve(h,ar)
        hg = (np.einsum("nki,nkj->nij", b, b) - np.einsum("nki,nkj->nij", ab, ia)).sum(0)
        gr = (bt@err - ab.transpose(0,2,1)@ir).sum(0)[:,0] - reg*g
        dg = np.linalg.solve(hg+(reg+damp)*np.eye(len(g)), gr)
        dq = (ir-ia@dg[:,None])[...,0]
        scale = max(1., abs(dg).max()/1.0, abs(dq).max()/.4)
        nq, ng = np.clip(q+dq/scale, *LIMITS.T), g+dg/scale
        if cost(nq,ng) < cost(q,g):
            q,g,damp = nq,ng,max(.05,damp*.5)
        else:
            damp *= 4.
    return g, q



# Opposite end of shoulder hinge and cable-side end of the gripper body.
# The latter remains visible when the rubber pads are behind the hand.
SHOULDER_BACK = {231:(362,274),255:(358,274),282:(359,273),347:(355,275),
                 372:(355,275),392:(353,275),420:(356,277),449:(355,277),
                 470:(360,274),492:(361,275),673:(391,277),733:(392,276),
                 765:(400,276),784:(402,276),800:(403,275),815:(404,275),
                 848:(406,277),877:(401,276)}
HAND_END = {392:(266,248),420:(228,319),449:(212,340),470:(251,397),
            492:(274,422),538:(280,431),568:(217,385),765:(347,224),815:(410,159),848:(412,156),600:(185,373),
            646:(173,373),673:(230,296),733:(276,282)}


def read_gray(path):
    info = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                                    '-show_entries','stream=width,height','-of','json',str(path)])
    stream = json.loads(info)['streams'][0]
    if (stream['width'],stream['height']) != (640,480):
        raise ValueError('Expected the 640 x 480 task video.')
    result = subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:v:0',
                                      '-fps_mode','passthrough','-f','rawvideo','-pix_fmt','gray','-'])
    gray = np.frombuffer(result,np.uint8).reshape(-1,480,640)
    if len(gray) != 1041:
        raise ValueError(f'Expected 1041 frames, decoded {len(gray)}.')
    return gray


def disk_measure(gray, point, dark=False):
    # Recover the bright insert inside the charcoal elbow housing. The
    # disconnected white limb and isolated reflections are discarded.
    x,y = np.rint(point).astype(int)
    r = 29
    crop = gray[y-r:y+r+1,x-r:x+r+1]
    if crop.shape!=(2*r+1,2*r+1):
        return None
    threshold = .5*(np.percentile(crop,12)+np.percentile(crop,85))
    mask = crop<threshold if dark else crop>threshold
    fill = np.zeros_like(mask)
    fill[r-1:r+2,r-1:r+2] = mask[r-1:r+2,r-1:r+2]
    for _ in range(65):
        old = fill.copy()
        fill[1:] |= old[:-1]
        fill[:-1] |= old[1:]
        fill[:,1:] |= old[:,:-1]
        fill[:,:-1] |= old[:,1:]
        fill &= mask
        if np.array_equal(fill,old):
            break
    yy,xx=np.nonzero(fill)
    if len(xx)<(85 if dark else 160) or len(xx)>1900 or np.any((xx==0)|(xx==2*r)|(yy==0)|(yy==2*r)):
        return None
    pts=np.stack((xx,yy),axis=1)
    center=pts.mean(0)
    cov = (pts-center).T @ (pts-center)/len(pts)
    d=np.array([[1.,0],[0,1],[2**-.5,2**-.5],[2**-.5,-2**-.5]])
    radii = 2*np.sqrt(((d@cov)*d).sum(1))
    if np.max(radii)>27 or np.min(radii)<(2.8 if dark else 4):
        return None
    return center+[x-r,y-r],radii.reshape(2,2)


# Midpoints of the circumferential seams between links 2/3 and 4/5.
SEAMS = {
    0:((458,229),(408,133)), 50:((440,217),(398,91)),
    104:((440,215),(412,89)), 175:((433,210),(375,70)),
    231:((438,211),(403,83)), 347:((425,201),None),
    372:((405,193),None), 449:((360,200),None),
    538:((382,192),(315,156)), 568:((384,190),(306,156)),
    600:((381,189),(270,157)), 646:((374,193),(262,169)),
    673:((379,188),(309,159)), 733:((385,186),(336,148)),
    765:((393,193),None), 784:((388,196),None), 800:((379,196),None),
    815:((378,197),None), 848:((375,203),None), 877:((389,191),None),
    910:((413,192),None), 972:((414,192),None), 1040:((450,224),(389,125))}
def key_observations(gray):
    frames,marks=annotations()
    points=np.full((len(frames),17,2),np.nan)
    points[:,:9]=marks
    for i,n in enumerate(frames):
        for j,extra in [(9,SHOULDER_BACK),(10,HAND_END)]:
            if n in extra:
                points[i,j]=extra[n]
        for j,pt in enumerate(SEAMS.get(n,(None,None)),11):
            if pt is not None:
                points[i,j]=pt
        disk=disk_measure(gray[n],marks[i,1])
        if disk is not None and n not in (765,784,800,815,848):
            points[i,1],points[i,13:15]=disk
        if n in (50,104,130,492,538,568,600,646,673,733):
            disk=disk_measure(gray[n],marks[i,5],True)
            if disk is not None:
                points[i,5],points[i,15:17]=disk
    return frames,points


BASE_WEIGHT = np.array([1.,1.6,.40,1.,1.,1.,.45,1.,1.,.6,.55,.6,.6,2.8,2.8,2.3,2.3])


def init_keys(frames, marks):
    weights=np.isfinite(marks[...,0])*BASE_WEIGHT
    obs=np.nan_to_num(marks)
    g=np.zeros(len(DEFAULT))
    use=(weights[:,:9]>0).sum(1)>=6
    # Multi-start is important for the elbow depth and shoulder roll.
    # Score neighbouring candidate configurations jointly along the sequence.
    rng=np.random.default_rng(17)
    q=np.tile(NEUTRAL,(len(frames),1))
    for stage in range(3):
        yaw=np.arcsin(np.clip((marks[:,0,0]-376)/38,-.95,.95))
        anchor=np.tile(NEUTRAL,(len(frames),1))
        anchor[:,0]=yaw
        prior=np.array([3.,2.,2.,1.4,1.6,1.5,1.4])
        candidates=[]
        nseed=22 if stage==0 else 9
        for k in range(nseed):
            if k==0:
                seed=q.copy()
            elif k==1:
                seed=anchor.copy()
            elif k in (2,3):
                seed=np.roll(q,1 if k==2 else -1,axis=0)
            else:
                seed=(anchor if stage==0 else q)+rng.normal(size=q.shape)*[.35,.55,.9,.35,.8,.55,.8]
            cand=fit_poses(np.clip(seed,*LIMITS.T),obs,weights,g,anchor,prior,22)
            candidates.append(cand)
        cand=np.stack(candidates,axis=1)
        costs=np.stack([pose_residual(c,obs,weights,g,anchor,prior) for c in candidates],axis=1)
        history=[]
        best=costs[0].copy()
        for i in range(1,len(q)):
            delta=cand[i,:,None]-cand[i-1,None,:]
            transition=(delta**2).sum(-1)*max(6.,450/(frames[i]-frames[i-1]))
            scores=best[None,:]+transition
            back=scores.argmin(1)
            best=costs[i]+scores[np.arange(nseed),back]
            history.append(back)
        ix=best.argmin()
        for i in range(len(q)-1,-1,-1):
            q[i]=cand[i,ix]
            if i:
                ix=history[i-1][ix]
        if stage<2:
            g,q[use]=calibrate(q,g,obs,weights,use,30)
    return g,q


def half_size(images):
    result=np.empty((len(images),images.shape[1]//2,images.shape[2]//2),np.uint8)
    for i in range(0,len(images),24):
        a=images[i:i+24].astype(np.uint16)
        result[i:i+24]=(a[:,::2,::2]+a[:,1::2,::2]+a[:,::2,1::2]+a[:,1::2,1::2]+2)//4
    return result


def sample(im, x, y):
    x=np.clip(x,0,im.shape[1]-1.001)
    y=np.clip(y,0,im.shape[0]-1.001)
    ix,iy=x.astype(int),y.astype(int)
    sx,sy=x-ix,y-iy
    return (1-sy)*((1-sx)*im[iy,ix]+sx*im[iy,ix+1])+sy*((1-sx)*im[iy+1,ix]+sx*im[iy+1,ix+1])


PATCH_Y,PATCH_X = (v.ravel() for v in np.mgrid[-9:10:2,-9:10:2])


def follow(pyramid, start, stop, coords):
    # Pyramidal Lucas-Kanade with brightness-offset compensation. Solve for
    # local translation and track from each manual observation in both directions.
    step=1 if start<stop else -1
    history=[coords.copy()]
    x=coords.copy()
    for n in range(start,stop,step):
        motion=np.zeros_like(x)
        for level in (1,0):
            scale=2**level
            src,dst=pyramid[level][n],pyramid[level][n+step]
            px=(x[:,0,None]+.5)/scale-.5+PATCH_X
            py=(x[:,1,None]+.5)/scale-.5+PATCH_Y
            ref=sample(src,px,py)
            gx=(sample(src,px+1,py)-sample(src,px-1,py))*.5
            gy=(sample(src,px,py+1)-sample(src,px,py-1))*.5
            gx-=gx.mean(1,keepdims=True)
            gy-=gy.mean(1,keepdims=True)
            for _ in range(3):
                diff=ref-sample(dst,px+motion[:,0,None]/scale,py+motion[:,1,None]/scale)
                diff-=diff.mean(1,keepdims=True)
                weight=1/np.maximum(1.,abs(diff)/12.)
                a=(weight*gx*gx).sum(1)+45
                b=(weight*gx*gy).sum(1)
                c=(weight*gy*gy).sum(1)+45
                ux=(weight*gx*diff).sum(1)
                uy=(weight*gy*diff).sum(1)
                det=a*c-b*b
                delta=np.stack([(c*ux-b*uy)/det,(a*uy-b*ux)/det],axis=1)
                motion+=scale*np.clip(delta,-2.5,2.5)
        x=x+np.clip(motion,-14,14)
        history.append(x.copy())
    return np.array(history)


def track(gray, frames, marks):
    half=half_size(gray)
    pyramid=(gray,half)
    pos=np.zeros((len(gray),marks.shape[1],2))
    weights=np.zeros(pos.shape[:2])
    # Motion-based timing keeps long near-stationary intervals stationary.
    tiny=half[:,::3,::3].astype(np.int16)
    energy=np.maximum(0,abs(np.diff(tiny,axis=0))-4).mean((1,2))
    cumulative=np.r_[0,np.cumsum(energy+.012)]
    for k,(a,b) in enumerate(zip(frames[:-1],frames[1:])):
        duration=b-a
        alpha=(cumulative[a:b+1]-cumulative[a])/(cumulative[b]-cumulative[a])
        t=(np.arange(duration+1)/duration)[:,None]
        tracks=[]
        for fr,to,idx in [(a,b,k),(b,a,k+1)]:
            coords=marks[idx,:13]
            ok=np.isfinite(coords[:,0])
            hist=np.zeros((duration+1,13,2))
            hist[:,ok]=follow(pyramid,fr,to,coords[ok])
            tracks.append((hist if fr==a else hist[::-1],ok))
        (left,lv),(right,rv)=tracks
        both=lv&rv
        blend=.75*alpha[:,None]+.25*t
        pos[a:b+1,:13][:,both]=(1-blend[:,:,None])*left[:,both]+blend[:,:,None]*right[:,both]
        # Large disagreement means drift or a local change of visible surface.
        separation=np.linalg.norm(left[:,both]-right[:,both],axis=-1)
        weights[a:b+1,:13][:,both]=1/(1+4*t*(1-t)*separation/12.)
        for hist,vis,other,distance,progress in [(left,lv,rv,t,alpha),(right,rv,lv,1-t,1-alpha)]:
            only=vis&~other
            pos[a:b+1,:13][:,only]=hist[:,only]
            fade=np.maximum(0.,1-np.maximum(progress[:,None]*1.8,distance*duration/19.))
            weights[a:b+1,:13][:,only]=fade**2
    for i,n in enumerate(frames):
        ok=np.isfinite(marks[i,:,0])
        weights[n]=ok
        pos[n]=np.nan_to_num(marks[i])
    # Refine the elbow centre and measure the cap ellipticity independently
    # on all frames where the white insert can be segmented.
    for n in range(len(gray)):
        if 752<n<870:
            continue
        disk=disk_measure(gray[n],pos[n,1])
        if disk is not None:
            pos[n,1],pos[n,13:15]=disk
            weights[n,1]=1.
            weights[n,13:15]=1.
        if (36<=n<=132 or 482<=n<=742) and weights[n,5]>.4:
            wrist=disk_measure(gray[n],pos[n,5],True)
            if wrist is not None:
                pos[n,5],pos[n,15:]=wrist
                weights[n,15:]=1.
    return pos,weights*BASE_WEIGHT,cumulative


def smooth_seed(frames, q, cumulative, marks, g):
    q=q.copy()
    # Interpolate unobservable wrist coordinates between the last and next
    # resolved views. A fingertip tracking constraint is still used below.
    for j in range(3,7):
        fully_observed=(frames<=765)|(frames>=869)
        if j==6:
            fully_observed &= frames!=869
        if j==3:
            fully_observed |= (frames==784)|(frames==863)
        if j in (4,5):
            fully_observed |= frames==863
        q[~fully_observed,j]=np.interp(cumulative[frames[~fully_observed]],
                                      cumulative[frames[fully_observed]],q[fully_observed,j])
    # Two points on the exposed end of the gripper still constrain its
    # rotation. Resolve their depth branch from the adjoining wrist poses.
    partial=(frames>=800)&(frames<855)&np.isfinite(marks[:,7,0])&np.isfinite(marks[:,10,0])
    weight=np.isfinite(marks[partial,:,0])*BASE_WEIGHT
    weight[:,10]=2.
    q[partial]=fit_poses(q[partial],np.nan_to_num(marks[partial]),weight,g,
                         q[partial].copy(),np.array([4,4,4,4,8,8,2.]),45)
    # Propagate the newly resolved partial poses across the invisible spans.
    # In particular, there is no axial-roll observation on the wrist cover.
    for j in range(3,7):
        observed=(frames<=765)|(frames>=869)|partial
        if j==3:
            observed |= (frames==784)|(frames==863)
        elif j in (4,5):
            observed |= frames==863
        else:
            observed &= (frames!=765)&(frames!=869)
        q[~observed,j]=np.interp(cumulative[frames[~observed]],
                                 cumulative[frames[observed]],q[observed,j])
    return np.stack([np.interp(cumulative,cumulative[frames],column) for column in q.T],axis=1)


def regularize(q,velocity,accel):
    grad=np.zeros_like(q)
    v=np.diff(q,axis=0)*velocity**2
    grad[:-1]-=v
    grad[1:]+=v
    a=np.diff(q,n=2,axis=0)*accel**2
    grad[:-2]+=a
    grad[1:-1]-=2*a
    grad[2:]+=a
    return grad


def band_solve(h, rhs, velocity, accel):
    # Block pentadiagonal Hessian for first/second temporal differences.
    # Elimination costs O(frames), including at occlusion boundaries.
    count=len(rhs)
    eye=np.eye(7)
    v,a=velocity**2,accel**2
    diag=np.full(count,2*v+6*a)
    diag[[0,-1]]=v+a
    diag[[1,-2]]=2*v+5*a
    h+=diag[:,None,None]*eye
    d1=np.full(count-1,-v-4*a)
    d1[[0,-1]]=-v-2*a
    upper=d1[:,None,None]*eye
    inv=np.empty_like(h)
    for i in range(count):
        inv[i]=np.linalg.inv(h[i])
        if i+1<count:
            factor=upper[i].T@inv[i]
            h[i+1]-=factor@upper[i]
            rhs[i+1]-=factor@rhs[i]
        if i+2<count:
            h[i+2]-=a*a*inv[i]
            rhs[i+2]-=a*inv[i]@rhs[i]
            upper[i+1]-=a*factor
    result=np.empty_like(rhs)
    for i in range(count-1,-1,-1):
        if i+1<count:
            rhs[i]-=upper[i]@result[i+1]
        if i+2<count:
            rhs[i]-=a*result[i+2]
        result[i]=inv[i]@rhs[i]
    return result


def limit_velocity(angles):
    # Panda rated joint speeds (rad/s), at the source frame rate of 30 Hz.
    max_step=np.array([2.175]*4+[2.61]*3)/30.
    q=angles.copy()
    for _ in range(250):
        if np.all(abs(np.diff(q,axis=0))<=max_step+1e-9):
            break
        for start in (0,1):
            left,right=q[start:-1:2],q[start+1::2]
            step=right-left
            correction=.5*(step-np.clip(step,-max_step,max_step))
            left+=correction
            right-=correction
    return q


def fit_sequence(seed, obs, weight, g, rounds=19):
    q=limit_velocity(seed)
    prior=np.array([1.6,1.6,1.6,2.,2.5,3.,2.5])
    velocity,accel=19.,155.
    damp=3.
    def cost(candidate):
        residual=np.linalg.norm(project(candidate,g)-obs,axis=-1)
        # Vector Huber loss tolerates changing silhouettes and drifting tracks.
        repro=np.where(residual<=5,residual**2,10*residual-25)
        return ((weight*repro).sum()+(((candidate-seed)*prior)**2).sum()
                +(np.diff(candidate,axis=0)**2).sum()*velocity**2
                +(np.diff(candidate,n=2,axis=0)**2).sum()*accel**2)
    current=cost(q)
    for _ in range(rounds):
        pred=project(q,g)
        delta=obs-pred
        w=weight/np.maximum(1.,np.linalg.norm(delta,axis=-1)/5.)
        j=jacobian(q,g,pred).reshape(len(q),-1,7)
        jt=(j*np.repeat(w,2,axis=1)[...,None]).transpose(0,2,1)
        h=jt@j+np.diag(prior**2+damp)
        rhs=(jt@delta.reshape(len(q),-1,1))[...,0] - regularize(q,velocity,accel) + prior**2*(seed-q)
        step=band_solve(h,rhs,velocity,accel)
        candidate=limit_velocity(np.clip(q+step/max(1.,abs(step).max()/.3),*LIMITS.T))
        new=cost(candidate)
        if new<current:
            q,current,damp=candidate,new,max(.2,damp*.5)
        else:
            damp*=5
    return q


def refine_fingertips(path, q, g, obs, weights):
    # Rubber pads have a distinctive cyan colour. Use their segmented
    # centroids to correct accumulated optical flow drift. Both pads compete
    # for the same candidates so a single visible blob is assigned only once.
    predicted=project(q,g)[:,7:9]
    command=['ffmpeg','-v','error','-i',str(path),'-map','0:v:0',
             '-vf','scale=320:240:flags=area','-fps_mode','passthrough',
             '-f','rawvideo','-pix_fmt','rgb24','-']
    with subprocess.Popen(command,stdout=subprocess.PIPE) as pipe:
        for n,tips in enumerate(predicted):
            raw=pipe.stdout.read(320*240*3)
            if len(raw)!=320*240*3:
                raise ValueError('Incomplete colour frame')
            rgb=np.frombuffer(raw,np.uint8).reshape(240,320,3)
            tips=(tips-.5)/2
            x0,y0=np.maximum(0,np.floor(tips.min(0)-14)).astype(int)
            x1,y1=np.minimum([320,240],np.ceil(tips.max(0)+15)).astype(int)
            if x0>=x1 or y0>=y1:
                continue
            r,green,b=rgb[y0:y1,x0:x1].astype(np.int16).transpose(2,0,1)
            mask=(green-r>22)&(b-r>11)&(green-b<47)&(green>=b-6)&(b>42)
            pixels=set(zip(*np.nonzero(mask)))
            centers=[]
            while pixels:
                queue=[pixels.pop()]
                cluster=[]
                while queue:
                    y,x=queue.pop()
                    cluster.append((x,y))
                    for node in ((y+1,x),(y-1,x),(y,x+1),(y,x-1)):
                        if node in pixels:
                            pixels.remove(node)
                            queue.append(node)
                if 3<=len(cluster)<=200:
                    xy=np.array(cluster)
                    if np.max(np.ptp(xy,axis=0))<=22:
                        centers.append(xy.mean(0)+[x0,y0])
            if not centers:
                continue
            dist=np.linalg.norm(tips[:,None,:]-centers,axis=-1)
            # Existing image tracks break ties near crossed fingers.
            for j in range(2):
                if weights[n,7+j]>.4:
                    local=(obs[n,7+j]-.5)/2
                    dist[j]=.55*dist[j]+.45*np.linalg.norm(local-centers,axis=1)
            for _ in range(2):
                j,k=np.unravel_index(dist.argmin(),dist.shape)
                if dist[j,k]>11:
                    break
                obs[n,7+j]=2*centers[k]+.5
                weights[n,7+j]=1.65
                dist[j,:]=np.inf
                dist[:,k]=np.inf
        if pipe.wait()!=0:
            raise RuntimeError('ffmpeg failed while decoding colour frames')


def mounting_yaw(gray, g):
    # The long straight edge of the foot is parallel to the Panda base X
    # axis. Intersect its back-projected plane with the horizontal plane.
    # This resolves the constant offset shared by camera azimuth and joint 1.
    x=np.arange(394,440)
    strip=np.median(gray[[0,104,231,646,1040],450:462,394:440],axis=0)
    contrast=strip[:-1]-strip[1:]
    filtered=(contrast[:-2]+2*contrast[1:-1]+contrast[2:])/4
    y=451.5+filtered.argmax(0)
    keep=np.ones(len(x),bool)
    for _ in range(3):
        slope,intercept=np.polyfit(x[keep],y[keep],1)
        keep=np.abs(y-(slope*x+intercept))<1.2
    f,_,_,_,pitch,roll=(DEFAULT+SCALE*g)[:6]
    rays=np.array([[(u-320)/f,(slope*u+intercept-240)/f,1.] for u in x[[0,-1]]])
    rot=np.array([[-1,0,0],[0,np.sin(pitch),-np.cos(pitch)],[0,-np.cos(pitch),-np.sin(pitch)]])
    normal=(rz(np.array([roll]))[0]@rot).T@np.cross(rays[0],rays[1])
    direction=np.cross([0,0,1.],normal)
    direction*=np.sign(direction[0])
    return np.arctan2(direction[1],direction[0])


def solve(path):
    gray=read_gray(path)
    frames,marks=key_observations(gray)
    g,keys=init_keys(frames,marks)
    obs,weights,cumulative=track(gray,frames,marks)
    seed=smooth_seed(frames,keys,cumulative,marks,g)
    weights[815:849,10]*=3.
    q=fit_sequence(seed,obs,weights,g)
    refine_fingertips(path,q,g,obs,weights)
    q=fit_sequence(q,obs,weights,g,rounds=14)
    base_yaw=mounting_yaw(gray,g)
    q[:,0]-=base_yaw
    if not np.isfinite(q).all():
        raise ValueError('Non-finite joint estimate')
    dest=path.with_name('joint_angles.csv')
    with dest.open('w',newline='',encoding='utf-8') as out:
        writer=csv.writer(out)
        writer.writerow(['frame_index']+[f'j{n}_deg' for n in range(1,8)])
        for i,angles in enumerate(np.rad2deg(q)):
            writer.writerow([i]+[f'{x:.5f}' for x in angles])
    error=np.linalg.norm(project(q[frames],g,base_yaw)-marks,axis=-1)
    print(f'{dest}: {len(q)} frames. Median annotated landmark error: '
          f'{np.nanmedian(error[:,:13]):.2f} px.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    solve(parser.parse_args().video)
