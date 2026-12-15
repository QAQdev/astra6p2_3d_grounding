#!/usr/bin/env python3
"""Recover the camera/tool pose and a continuous 7R inverse kinematics solution.
Usage: python solve.py video.mp4   (requires NumPy and the ffmpeg/ffprobe CLIs).
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np


def project_h(H, xy):
    h = xy @ H[:, :2].T + H[:, 2]
    return h[..., :2] / h[..., 2:]


def homography(xy, uv):
    # Center and scale both coordinate systems before linear least squares.
    def normalize(p):
        mean = p.mean(axis=0)
        scale = 1 / np.sqrt(np.mean((p - mean) ** 2))
        T = np.array([[scale, 0., -scale * mean[0]],
                      [0., scale, -scale * mean[1]], [0., 0., 1.]])
        return (p - mean) * scale, T
    x, A = normalize(xy)
    y, B = normalize(uv)
    n = len(x)
    X = np.column_stack([x, np.ones(n)])
    design = np.zeros((n, 2, 8))
    design[:, 0, :3] = X
    design[:, 1, 3:6] = X
    design[:, :, 6:] = -y[:, :, None] * x[:, None, :]
    h = np.linalg.lstsq(design.reshape(-1, 8), y.ravel(), rcond=None)[0]
    return np.linalg.solve(B, np.append(h, 1.).reshape(3, 3) @ A)


def read_video(path):
    info = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams',
        'v:0', '-show_entries', 'stream=width,height', '-of', 'json', str(path)])
    stream = json.loads(info)['streams'][0]
    w, h = stream['width'], stream['height']
    cmd = ['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0',
           '-an', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'gray', '-']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as pipe:
        try:
            while True:
                data = pipe.stdout.read(h*w)
                if not data:
                    break
                if len(data) != h*w:
                    raise ValueError('Incomplete decoded frame')
                yield np.frombuffer(data, dtype=np.uint8).reshape(h, w)
        finally:
            pipe.stdout.close()
        if pipe.wait():
            raise RuntimeError('ffmpeg failed to decode the input')


def sample(im, uv):
    x, y = uv[..., 0], uv[..., 1]
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = x-i, y-j
    return ((1-b)*((1-a)*im[j,i] + a*im[j,i+1]) +
            b*((1-a)*im[j+1,i] + a*im[j+1,i+1]))


angles = np.arange(16) * (2*np.pi/16)
spokes = np.column_stack([np.cos(angles), np.sin(angles)])
radii = np.arange(1.35, 5.61, .25)


def measure_holes(im, H, grid, guesses, window):
    """Locate dark disks, then fit opposing edges along 16 perspective-scaled rays."""
    pred = project_h(H, grid)
    J = np.stack([project_h(H, grid + e) - pred for e in np.eye(2)], axis=1)
    extent = np.ceil(6*np.linalg.norm(J, axis=(1, 2)) + window + 3)
    height, width = im.shape
    visible = ((guesses[:, 0] > extent) & (guesses[:, 1] > extent) &
               (guesses[:, 0] < width-extent) & (guesses[:, 1] < height-extent))
    ids, = np.where(visible)
    J = J[ids]
    rays = spokes @ J
    c = guesses[ids].round().astype(int)
    # Each score uses an interior disk and a surrounding ring. Requiring contrast
    # in many directions suppresses grid lines, engraved text, and object edges.
    ex, ey = np.meshgrid(np.arange(-window, window+1), np.arange(-window, window+1))
    shifts = np.column_stack([ex.ravel(), ey.ravel()])
    centers = c[:,None,:] + shifts
    def search_ring(rad, step):
        ij = centers[:,:,None,:] + np.rint(rad*rays[:,None,::step,:]).astype(int)
        return im[ij[...,1], ij[...,0]].astype(float)
    contrast = search_ring(4.75,2) - search_ring(1.7,2)
    score = contrast.mean(axis=-1)*.5 + np.partition(contrast, 1, axis=-1)[:,:,1]*.5
    c = centers[np.arange(len(ids)), score.argmax(axis=1)].astype(float)
    # The radial step between the dark core and the gray table is at ~3.35 mm.
    for _ in range(3):
        profile = sample(im, c[:,None,None,:] + rays[:,:,None,:]*radii[None,None,:,None])
        inner = profile[:,:,:3].mean(axis=2)
        outer = profile[:,:,-4:].mean(axis=2)
        threshold = (inner + outer)*.5
        crossing = profile >= threshold[:,:,None]
        k = np.clip(crossing.argmax(axis=2), 1, len(radii)-1)
        v0 = np.take_along_axis(profile, (k-1)[:,:,None], axis=2)[:,:,0]
        v1 = np.take_along_axis(profile, k[:,:,None], axis=2)[:,:,0]
        radius = radii[k-1] + .25*np.clip((threshold-v0)/np.maximum(v1-v0, .01), 0., 1.)
        delta = 2*(radius @ spokes)/len(spokes)
        c += np.einsum('ni,nij->nj', delta, J)
    contrast = outer - inner
    ok = ((np.sort(contrast, axis=1)[:,2] > 24) &
          (radius.std(axis=1) < .48) & (abs(radius.mean(axis=1)-3.35) < .8))
    return ids[ok], c[ok]


def observe(path):
    # Read from the etched coordinates in frame 0: +X points roughly right,
    # +Y roughly up. (370,231) is the hole labeled "400 / +0".
    seed_xy = np.array([[400,0], [600,0], [500,-100], [500,100],
                        [200,-200], [700,-100], [800,-200]], dtype=float)
    seed_uv = np.array([[369.5,231.0], [660.,266.], [495.7,393.], [532.,99.6],
                        [64.4,475.6], [786.,429.7], [909.,591.]])
    H = homography(seed_xy, seed_uv)
    # Generate candidates by rounding the world footprint of each new image.
    previous = None
    observations = []
    for frame_index, im in enumerate(read_video(path)):
        h, w = im.shape
        corners = np.array([[0,0],[w,0],[0,h],[w,h]])
        footprint = project_h(np.linalg.inv(H), corners)/100
        lo = np.floor(footprint.min(axis=0)).astype(int)-1
        hi = np.ceil(footprint.max(axis=0)).astype(int)+1
        gx, gy = np.meshgrid(np.arange(lo[0],hi[0]+1), np.arange(lo[1],hi[1]+1))
        grid = 100.*np.column_stack([gx.ravel(), gy.ravel()])
        guesses = project_h(H, grid)
        if previous is not None:
            guesses = 2*guesses - project_h(previous, grid)
        ids, uv = measure_holes(im, H, grid, guesses, 18 if frame_index==1 else 7)
        if len(ids) < 5:
            raise ValueError(f'Frame {frame_index}: only {len(ids)} confirmed holes')
        xy = grid[ids]
        # Reject lookalike circular marks by their planar reprojection error.
        mask = np.ones(len(xy), dtype=bool)
        for threshold in (3., 1.3, .8):
            candidate = homography(xy[mask], uv[mask])
            err = np.linalg.norm(project_h(candidate, xy)-uv, axis=1)
            mask = err < max(threshold, 3*np.median(err))
        previous, H = H, homography(xy[mask], uv[mask])
        observations.append((xy[mask], uv[mask], H))
    return observations, (w,h)



def skew(v):
    x,y,z = v
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def exp_rotation(v):
    angle = np.linalg.norm(v)
    V = skew(v)
    return (np.eye(3) + np.sinc(angle/np.pi)*V +
            .5*np.sinc(angle/(2*np.pi))**2*(V@V))


def rotation_error(R):
    v = .5*np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])
    sine = np.linalg.norm(v)
    cosine = np.clip((R.trace()-1.)/2., -1., 1.)
    if sine < 1.e-7 and cosine < 0:
        axis = np.linalg.eigh((R+R.T)/2)[1][:,-1]
        return axis*np.pi
    return v*(np.arctan2(sine, cosine)/sine) if sine > 1.e-12 else v


def nearest_rotation(M):
    U, _, Vt = np.linalg.svd(M)
    U[:, -1] *= np.linalg.det(U @ Vt)
    return U @ Vt


def estimate_poses(observations, size):
    # Constant pinhole intrinsics. First estimate f from homography-column
    # orthogonality with a centered principal point. Refine fx,fy,cx,cy jointly.
    cx, cy = (np.array(size)-1)/2
    f2 = []
    for _, _, H in observations:
        a = H[:2,:2] - np.array([[cx],[cy]])*H[2,:2]
        if abs(H[2,0]*H[2,1]) > 1.e-15:
            f2.append(-(a[:,0]@a[:,1])/(H[2,0]*H[2,1]))
    focal = np.sqrt(np.median([v for v in f2 if v > 0]))
    k = np.array([focal,focal,cx,cy])
    K = np.array([[focal,0.,cx], [0.,focal,cy], [0.,0.,1.]])
    relative, references, rotations, translations = [], [], [], []
    for xy, uv, H in observations:
        ref = np.append(xy.mean(axis=0), 0.)
        D = np.linalg.solve(K, H)
        # Homography sign is resolved by positive depth of the visible table.
        sign = np.sign(D[2] @ np.append(ref[:2],1.))
        D *= 2*sign / (np.linalg.norm(D[:,0])+np.linalg.norm(D[:,1]))
        R = nearest_rotation(np.column_stack([D[:,:2], np.cross(D[:,0],D[:,1])]))
        rotations.append(R)
        translations.append(D @ np.append(ref[:2],1.))
        references.append(ref)
        relative.append(np.column_stack([xy-ref[:2], np.zeros(len(xy))]))
    # Bundle adjustment on fixed metric grid coordinates. Each frame contributes
    # one independent 6x6 block; eliminate these before solving shared intrinsics.
    for it in range(16):
        S, b, blocks = np.zeros((4,4)), np.zeros(4), []
        for i, ((_, uv, _), W) in enumerate(zip(observations, relative)):
            V = W @ rotations[i].T
            P = V + translations[i]
            z = P[:,2]
            norm = P[:,:2]/z[:,None]
            residual = uv - (norm*k[:2]+k[2:])
            n = len(z)
            intrinsic = np.zeros((n,2,4))
            intrinsic[:,0,0], intrinsic[:,1,1] = norm.T
            intrinsic[:,0,2], intrinsic[:,1,3] = 1., 1.
            pix = np.zeros((n,2,3))
            pix[:,0,0], pix[:,1,1] = k[0]/z, k[1]/z
            pix[:,:,2] = -norm*k[:2]/z[:,None]
            jac = np.concatenate([np.cross(V[:,None,:], pix), pix], axis=2)
            weight = np.sqrt(np.minimum(1., (.11 if it > 1 else .8) /
                                         np.maximum(np.linalg.norm(residual,axis=1),1.e-8)))
            A = (intrinsic * weight[:,None,None]).reshape(-1,4)
            B = (jac * weight[:,None,None]).reshape(-1,6)
            r = (residual*weight[:,None]).ravel()
            M = np.linalg.lstsq(B, np.column_stack([A,r]), rcond=None)[0]
            Ared = A - B@M[:,:4]
            S += Ared.T @ Ared
            b += Ared.T @ (r-B@M[:,4])
            blocks.append(M)
        dk = np.linalg.solve(S,b)
        k += dk
        max_dp = 0.
        for i, M in enumerate(blocks):
            dp = M[:,4]-M[:,:4]@dk
            rotations[i] = exp_rotation(dp[:3]) @ rotations[i]
            translations[i] += dp[3:]
            max_dp = max(max_dp,np.linalg.norm(dp))
        if max_dp < 1.e-7 and np.linalg.norm(dk) < 1.e-7:
            break
    # Invert world-to-camera extrinsics into the specified camera/tool axes.
    R = np.array(rotations).transpose(0,2,1)
    C = np.array(references) - np.einsum('nij,nj->ni',R,translations)
    return k, C, R



OFFSETS = np.array([[0,0,308],[0,0,0],[0,-350,0],[97.5,0,0],
                    [-95.5,351,0],[0,0,0],[100,0,0]], dtype=float)
TWISTS = np.array([0,-90,90,90,-90,90,90])
LOW = np.deg2rad([-166,-101,-166,-176,-166,-1,-166])
HIGH = np.deg2rad([166,101,166,-4,166,215,166])
FREE = np.array([0,1,3,4,5,6])


def forward(q):
    """Trans(parent offset) Rx(twist) Rz(joint), followed by the tool offset."""
    p, R = np.zeros(3), np.eye(3)
    origins, axes = [], []
    for offset, twist, theta in zip(OFFSETS, TWISTS, q):
        p = p + R @ offset
        if twist == 90:
            R = np.column_stack([R[:,0], R[:,2], -R[:,1]])
        elif twist == -90:
            R = np.column_stack([R[:,0], -R[:,2], R[:,1]])
        origins.append(p)
        axes.append(R[:,2])
        c,s = np.cos(theta), np.sin(theta)
        R = R @ np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    return p + 150*R[:,2], R, np.array(origins), np.array(axes)


def solve_joints(centers, orientations):
    # A redundant 7R arm admits a family of solutions. For this trajectory the
    # slice q3=0 has a regular solution with ample margin to all seven limits.
    # Select its elbow-bent branch at frame 0, then initialize from the preceding
    # frame. No per-frame random restarts or joint wrapping are used.
    q = np.deg2rad([0.,5.,0.,-80.,0.,95.,0.])
    angles = []
    for frame, (target, rotation) in enumerate(zip(centers, orientations)):
        def error(p, R):
            return np.r_[(target-p)/300., rotation_error(rotation @ R.T)]
        for _ in range(50):
            p, R, origins, axes = forward(q)
            e = error(p, R)
            if np.linalg.norm(e) < 1.e-10:
                break
            J = np.vstack([np.cross(axes,p-origins).T/300., axes.T])[:,FREE]
            dq = np.linalg.lstsq(J,e,rcond=1.e-9)[0]
            scale = min(1., .35/max(np.max(np.abs(dq)), 1.e-12))
            for _ in range(20):
                trial = q.copy()
                trial[FREE] += scale*dq
                if np.all((LOW <= trial) & (trial <= HIGH)):
                    new_p, new_R, _, _ = forward(trial)
                    if np.linalg.norm(error(new_p,new_R)) < np.linalg.norm(e):
                        q = trial
                        break
                scale *= .5
            else:
                raise ValueError(f'IK could not advance at frame {frame}')
        else:
            raise ValueError(f'IK did not converge at frame {frame}')
        angles.append(q.copy())
    return np.array(angles)



def smooth_poses(C, R):
    # A local cubic fit uses actual frame indices (one-sided at the ends).
    # This reduces subpixel measurement jitter. Map the filtered matrices back
    # to SO(3) so each pose remains a rigid transform.
    centers, rotations = [], []
    width = min(9, len(C))
    for i in range(len(C)):
        start = min(max(i - width//2, 0), len(C) - width)
        frames = np.arange(start, start + width)
        X = np.vander(frames-i, N=min(4, width), increasing=True)
        weight = np.linalg.pinv(X)[0]
        centers.append(weight @ C[frames])
        rotations.append(nearest_rotation(np.einsum('n,nij->ij',weight,R[frames])))
    return np.array(centers), np.array(rotations)


def verify(observations, k, q, C, R):
    if not np.all(np.isfinite(q) & (q >= LOW) & (q <= HIGH)):
        raise ValueError('Nonfinite angle or joint limit violation')
    residuals = []
    for i, ((xy, uv, _), angles) in enumerate(zip(observations, q)):
        p, rot, _, _ = forward(angles)
        if (np.linalg.norm(p - C[i]) > 1.e-5 or
                np.linalg.norm(rotation_error(rot @ R[i].T)) > 1.e-7):
            raise ValueError(f'Forward kinematics mismatch at frame {i}')
        points = (np.column_stack([xy, np.zeros(len(xy))])-p) @ rot
        if np.any(points[:,2] <= 0):
            raise ValueError(f'Grid behind the camera at frame {i}')
        uv_fk = k[:2]*points[:,:2]/points[:,2:] + k[2:]
        residuals.extend(np.linalg.norm(uv_fk-uv, axis=1))
    return np.percentile(residuals, [50,95])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    args = parser.parse_args()
    observations, size = observe(args.video)
    if len(observations) != 480:
        raise ValueError(f'Expected 480 frames, decoded {len(observations)}')
    k, C, R = estimate_poses(observations, size)
    C, R = smooth_poses(C, R)
    q = solve_joints(C, R)
    median, p95 = verify(observations, k, q, C, R)
    output = args.video.resolve().with_name('joint_angles.csv')
    with output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['frame_index']+[f'j{i}_deg' for i in range(1,8)])
        for i, angles in enumerate(np.rad2deg(q)):
            writer.writerow([i]+[f'{a:+.9f}' for a in angles])
    step = np.rad2deg(abs(np.diff(q,axis=0))).max()
    print(f'{len(q)} frames; intrinsics [fx, fy, cx, cy] = {k.round(3)} px')
    print(f'FK reprojection median {median:.3f} px, p95 {p95:.3f} px; '
          f'maximum joint step {step:.3f} deg/frame')
    print(output)


if __name__ == '__main__':
    main()

