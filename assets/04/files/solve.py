"""Single-camera reconstruction for the supplied 640 x 480 recording.

Run: python solve.py video.mp4
Requires NumPy and the ffmpeg executable. forward() needs only NumPy.
The constants are a calibration of this recording. The manually identified
2-D reference features below are used to initialise image tracking.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np


# Modified DH convention (column vectors):
# parent @ Tx(a) @ Rx(alpha) @ Tz(d) @ Rz(theta).
# The fixed base origin is the intersection of axes 1 and 2, z points upward.
# At zero, all variable Rz rotations are identity except for the fixed wrist
# mounting phase below. Joint signs follow the local right-hand rule.
# The roll reference is chosen with theta7 = -90 degrees when j7 = 0.
# The end frame is at the midpoint of the two fingertip landmarks, with
# +x toward the cable end of the gripper, and +z from the wrist to the jaws.
# One length unit in forward() is the axial shoulder-to-elbow displacement.
# The internal reconstruction assigns this displacement the value 0.316.
# 零位按上面的改进 DH 变换定义，第七轴保留固定的 -90° 安装相位。
# 基座原点为前两根关节轴的交点。末端原点为两指尖的中点。
# 输出平移以沿第三轴的肩肘间距为 1 个单位，所有姿态共用同一尺度。
SCALE = 0.316
A = np.array([0, 0, 0, .0819374284, -.0794242999, 0, .0905538190])
D = np.array([0, 0, SCALE, 0, .304673578, 0, 0])
TWIST = np.array([0, -1, 1, 1, -1, 1, 1]) * np.pi / 2
WRIST_PHASE = -90.0
TIP_DISTANCE = .187781126


def rotation_z(a):
    a = np.asarray(a)
    r = np.zeros(a.shape + (3, 3))
    c, s = np.cos(a), np.sin(a)
    r[..., 0, 0] = r[..., 1, 1] = c
    r[..., 1, 0], r[..., 0, 1], r[..., 2, 2] = s, -s, 1.
    return r


def rotation_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


FIXED_RX = np.array([rotation_x(a) for a in TWIST])


def chain(theta):
    """Joint frame origins and orientations, batched over configurations."""
    n = len(theta)
    p = np.zeros((n, 3))
    r = np.broadcast_to(np.eye(3), (n, 3, 3))
    origins, axes = [], []
    for j in range(7):
        p = p + A[j] * r[:, :, 0]
        r = r @ FIXED_RX[j]
        p = p + D[j] * r[:, :, 2]
        r = r @ rotation_z(theta[:, j])
        origins.append(p)
        axes.append(r)
    return np.stack(origins, axis=1), np.stack(axes, axis=1)


def forward(q_deg):
    """Return the gripper-to-base homogeneous transform for seven joint angles."""
    q = np.asarray(q_deg, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("Expected seven finite joint angles in degrees.")
    theta = np.deg2rad(q.copy())
    theta[6] += np.deg2rad(WRIST_PHASE)
    p, r = chain(theta[None, :])
    transform = np.eye(4)
    transform[:3, :3] = r[0, 6]
    transform[:3, 3] = (p[0, 6] + TIP_DISTANCE * r[0, 6, :, 2]) / SCALE
    return transform


# Pinhole camera calibrated jointly with the link dimensions and artwork.
WIDTH, HEIGHT = 640, 480
PRINCIPAL = np.array([320., 240.])
FOCAL, DEPTH = 590.319826, 1.19073905
elevation, azimuth, roll = .255446663, -.103807166, -.00762867983
ce, se = np.cos(elevation), np.sin(elevation)
CAMERA_R = (rotation_z(roll) @ np.array([[-1, 0, 0], [0, se, -ce], [0, -ce, -se]])
            @ rotation_z(azimuth))
CAMERA_T = np.r_[(np.array([380.854607, 292.954357]) - PRINCIPAL) * DEPTH / FOCAL, DEPTH]
CAMERA_ORIGIN = -CAMERA_R.T @ CAMERA_T
DIRECTIONS = np.array([[1, 0], [0, 1], [2**-.5, 2**-.5], [2**-.5, -2**-.5]])
SCAN_ROWS = np.array([215, 229, 243, 251])
STENCIL = np.array([[.00280654, .10148117, .00076535],
                    [-.00105294, .07856347, -.12098676],
                    [.03144743, .10138401, -.00104225]])
SHOULDER_PROFILE = np.array([
    [-.00670685, .03233831, .04468045],
    [-.00684804, .00542789, .04688754],
    [-.00629107, -.00094461, .04870206],
    [.00861911, -.00366407, .04079589],
])


def project(points):
    v = points @ CAMERA_R.T + CAMERA_T
    return PRINCIPAL + FOCAL * v[..., :2] / v[..., 2:]


def projected_radii(center, rotation, radii):
    # Differential of perspective projection applied to the three ellipsoid axes.
    c = center @ CAMERA_R.T + CAMERA_T
    basis = (CAMERA_R @ rotation) * np.asarray(radii)
    jac = FOCAL / c[:, 2, None, None] * (
        basis[:, :2] - c[:, :2, None] / c[:, 2, None, None] * basis[:, 2:3])
    return np.linalg.norm(DIRECTIONS @ jac, axis=-1).reshape(-1, 2, 2)


def shoulder_edges(p, r):
    h = np.array([.04, .12, .20, .28])
    points = (p[:, None] + r[:, None, :, 0] * SHOULDER_PROFILE[:, 0, None]
              - r[:, None, :, 1] * h[:, None] + r[:, None, :, 2] * SHOULDER_PROFILE[:, 1, None])
    xy = project(points)
    axis = xy[:, 2] - xy[:, 1]
    depth = (points @ CAMERA_R.T + CAMERA_T)[..., 2]
    width = (SHOULDER_PROFILE[:, 2] * FOCAL / depth
             * (np.linalg.norm(axis, axis=1) / np.maximum(10., abs(axis[:, 1])))[:, None])
    result = []
    n = np.arange(len(p))
    for row in SCAN_ROWS:
        i = np.clip((xy[..., 1] > row).sum(axis=1) - 1, 0, 2)
        a, b = xy[n, i], xy[n, i+1]
        dy = b[:, 1] - a[:, 1]
        dy = np.where(abs(dy) < .01, np.where(dy < 0, -.01, .01), dy)
        t = (row - a[:, 1]) / dy
        x = a[:, 0] + t * (b[:, 0] - a[:, 0])
        w = width[n, i] + t * (width[n, i+1] - width[n, i])
        result.append(np.column_stack((x-w, x+w)))
    return np.stack(result, axis=1)


def predict(theta):
    p, r = chain(theta)
    shoulder = p[:, 1] + .073566926*r[:, 1, :, 2]
    elbow = p[:, 3] - .089505019*r[:, 3, :, 2]
    wrist = p[:, 5] + .099896014*r[:, 4, :, 1]
    stripe = p[:, 5] + .077855656*r[:, 4, :, 1] - .121661722*r[:, 4, :, 2]
    origin, tool = p[:, 6], r[:, 6]
    top = origin - .063670901*tool[:, :, 2]
    body = origin + .124314170*tool[:, :, 2]
    tips = origin + TIP_DISTANCE*tool[:, :, 2]
    finger = .030874115*tool[:, :, 0]
    box = origin + .119843763*tool[:, :, 2]
    half_length = .077088804*tool[:, :, 0]
    cable = origin + tool @ np.array([.074852901, .000149266, .080373648])
    button = origin + tool @ np.array([-.052816811, .018381872, .074093729])
    basic = np.stack([shoulder, elbow, wrist, stripe, top, body, tips+finger, tips-finger,
                      p[:, 1] - .093372792*r[:, 1, :, 2], p[:, 3] + .067942920*r[:, 3, :, 2],
                      cable, button], axis=1)
    panel = p[:, 4, None] + STENCIL @ r[:, 4].transpose(0, 2, 1)
    dome = p[:, 3] + r[:, 3] @ np.array([-.073351192, .028451576, -.010897055])
    view = CAMERA_ORIGIN - box
    view /= np.linalg.norm(view, axis=1)[:, None]
    visibility = (view * tool[:, :, 0]).sum(1) * 15.
    return np.concatenate([
        project(basic), projected_radii(elbow, r[:, 3], [.029388168, .029388168, .005366781]),
        shoulder_edges(p[:, 1], r[:, 1]), projected_radii(top, tool, [.030729121, .030729121, .001]),
        project(panel), project(dome)[:, None], project(np.stack([box+half_length, box-half_length], 1)),
        np.broadcast_to(visibility[:, None, None], (len(p), 1, 2))], axis=1)


# Pixel measurements on sparse reference frames, in original image coordinates.
# Columns: shoulder/elbow cap, wrist marking (large/small ends), top disk,
# gripper body, two unordered fingertips, opposite shoulder/elbow caps, cable
# bend, switch, cable/switch ends of the housing, and end-face visibility.
# A dash denotes an occluded feature. No joint-angle samples are stored here.
REFERENCE = """
0 382.0,306.0 457.0,142.0 285.0,145.0 348.0,126.0 - 255.0,207.0 244.0,238.0 259.0,240.0 378.0,281.0 - 242.3,184.3 - 237.7,205.0 274.3,212.3 0.80
30 379.0,306.0 455.0,143.0 284.0,120.0 350.0,112.0 - 255.0,171.0 242.0,201.0 259.0,199.0 375.0,281.0 - 232.3,154.3 - 229.7,172.3 274.3,169.7 0.70
60 368.0,304.0 411.0,137.0 258.0,114.0 322.0,108.0 237.0,63.0 261.0,147.0 259.0,173.0 287.0,160.0 396.0,280.0 435.0,128.0 224.3,137.7 - 227.0,147.0 297.7,131.7 0.18
90 357.0,302.0 350.0,130.0 248.0,145.0 292.0,135.0 - 286.0,156.0 - 303.0,167.0 414.0,282.0 402.0,124.0 - - - - -0.60
120 355.0,303.0 344.0,135.0 224.0,160.0 273.0,141.0 190.0,113.0 239.0,151.0 - 263.0,166.0 413.0,283.0 395.0,125.0 - - - - -0.15
150 359.0,303.0 382.0,141.0 213.0,153.0 278.0,136.0 167.0,83.0 163.0,161.0 - 173.0,174.0 402.0,283.0 - 144.3,155.0 - 146.3,166.3 - 0.49
180 373.0,307.0 435.0,151.0 243.0,132.0 320.0,118.0 216.0,51.0 164.0,155.0 140.0,162.0 158.0,183.0 389.0,284.0 414.0,133.0 196.7,147.7 - 188.0,161.7 138.0,113.7 0.58
210 385.0,306.0 467.0,150.0 286.0,99.0 355.0,96.0 - 200.0,146.0 160.0,170.0 196.0,186.0 - 420.0,138.0 249.3,146.0 183.3,100.7 242.7,166.0 151.3,121.3 0.12
240 398.0,312.0 466.0,143.0 294.0,101.0 360.0,98.0 - 239.0,186.0 219.0,225.0 247.0,221.0 358.0,284.0 413.0,129.0 278.3,157.3 208.3,162.0 277.7,178.7 199.7,191.3 0.40
270 401.0,306.0 461.0,140.0 293.0,99.0 356.0,96.0 - 277.0,200.0 289.0,243.0 302.0,221.0 354.0,281.0 403.0,129.0 283.7,153.3 - 288.3,169.3 260.3,226.0 0.65
300 400.0,305.0 467.0,141.0 307.0,70.0 371.0,75.0 - 306.0,180.0 331.0,217.0 338.0,198.0 351.0,281.0 407.0,130.0 296.0,136.0 - 311.3,149.3 296.7,208.0 0.69
330 399.0,305.0 457.0,139.0 316.0,41.0 376.0,58.0 - 304.0,170.0 327.0,208.0 340.0,191.0 350.0,281.0 392.0,129.0 297.3,120.7 - 313.3,137.3 291.3,194.7 0.76
360 400.0,305.0 418.0,136.0 274.0,58.0 334.0,66.0 - 220.0,186.0 229.0,235.0 247.0,221.0 351.0,284.0 352.0,127.0 232.0,131.3 - 243.3,158.0 188.0,203.3 0.65
390 402.0,304.0 381.0,147.0 247.0,179.0 291.0,143.0 137.0,133.0 142.0,276.0 119.0,323.0 162.0,325.0 354.0,280.0 311.0,146.0 197.3,244.0 91.3,240.7 197.3,273.3 81.3,276.0 0.13
420 389.0,306.0 370.0,143.0 292.0,273.0 307.0,205.0 191.0,234.0 185.0,365.0 169.0,418.0 209.0,405.0 371.0,283.0 292.0,143.0 241.0,327.7 165.7,347.0 240.3,354.3 131.7,383.0 -0.37
450 384.0,305.0 385.0,141.0 335.0,293.0 336.0,217.0 230.0,276.0 254.0,392.0 245.0,445.0 282.0,424.0 - 312.0,142.0 299.3,347.3 228.0,385.3 302.0,374.0 207.3,416.7 -0.39
480 385.0,304.0 411.0,140.0 326.0,286.0 339.0,214.0 221.0,276.0 266.0,386.0 269.0,423.0 304.0,420.0 - 336.0,140.0 305.3,354.0 220.7,373.3 317.3,377.3 220.0,393.3 0.49
510 386.0,304.0 425.0,141.0 285.0,258.0 323.0,190.0 196.0,239.0 239.0,350.0 251.0,376.0 253.0,356.0 - 361.0,133.0 221.0,337.3 - 229.7,362.0 - 0.84
540 383.0,306.0 419.0,141.0 265.0,240.0 318.0,184.0 191.0,196.0 210.0,284.0 208.0,302.0 235.0,282.0 - 378.0,125.0 174.0,278.7 - 181.3,292.0 - 0.48
570 380.0,306.0 387.0,135.0 258.0,240.0 301.0,190.0 190.0,195.0 184.0,274.0 - - - - 171.3,268.7 - 174.7,282.0 - 0.65
600 377.0,306.0 342.0,136.0 243.0,253.0 279.0,199.0 183.0,204.0 175.0,282.0 161.0,273.0 175.0,297.0 390.0,283.0 - 190.3,278.7 - 185.7,294.0 - 0.70
630 364.0,303.0 329.0,136.0 255.0,229.0 285.0,189.0 206.0,184.0 223.0,252.0 - - 403.0,280.0 377.0,127.0 234.3,245.3 - 232.3,256.0 - 0.75
660 351.0,301.0 340.0,129.0 292.0,185.0 316.0,159.0 272.0,141.0 315.0,205.0 - - 414.0,279.0 409.0,124.0 310.3,197.0 - 317.0,211.0 - 0.85
690 346.0,300.0 347.0,128.0 325.0,138.0 336.0,121.0 - 355.0,170.0 365.0,191.0 - 412.0,280.0 429.0,128.0 - - - - nan
720 347.0,301.0 367.0,127.0 359.0,108.0 - - - - - 415.0,283.0 442.0,131.0 - - - - nan
750 354.0,303.0 384.0,128.0 - - - - 444.0,174.0 - 415.0,281.0 457.0,140.0 - - - - nan
780 359.0,303.0 382.0,123.0 366.0,140.0 380.0,120.0 - 377.0,164.0 374.0,181.0 - 411.0,281.0 456.0,131.0 - - - - nan
810 361.0,305.0 370.0,125.0 289.0,156.0 319.0,130.0 - 301.0,198.0 283.0,204.0 296.0,219.0 404.0,282.0 439.0,130.0 323.7,198.7 - 317.0,210.0 279.7,177.3 0.56
840 370.0,303.0 365.0,129.0 231.0,182.0 271.0,147.0 - 235.0,240.0 220.0,261.0 - 391.0,278.0 408.0,123.0 247.0,232.0 - 239.0,249.3 - 0.83
870 383.0,305.0 372.0,132.0 199.0,192.0 252.0,151.0 - 205.0,278.0 197.0,306.0 206.0,309.0 - - 187.0,242.7 - 188.3,266.7 - 0.84
900 394.0,304.0 401.0,134.0 212.0,167.0 275.0,132.0 - 212.0,270.0 226.0,304.0 245.0,295.0 363.0,280.0 357.0,123.0 174.0,256.7 - 186.7,278.7 240.0,256.7 0.61
930 397.0,304.0 444.0,139.0 291.0,126.0 351.0,107.0 192.0,130.0 257.0,229.0 272.0,275.0 288.0,251.0 370.0,280.0 384.0,129.0 218.3,234.3 270.3,182.3 233.0,253.7 277.7,194.3 0.51
960 388.0,306.0 469.0,154.0 319.0,150.0 381.0,128.0 224.0,100.0 245.0,208.0 238.0,249.0 263.0,228.0 372.0,282.0 410.0,143.0 201.7,210.0 276.3,168.7 210.3,229.3 271.0,188.0 0.54
990 379.0,305.0 461.0,159.0 273.0,179.0 347.0,152.0 215.0,110.0 208.0,205.0 206.0,225.0 231.0,207.0 - 418.0,143.0 184.7,195.0 - 188.7,215.7 - 0.55
1020 379.0,306.0 458.0,147.0 280.0,154.0 346.0,132.0 - 249.0,209.0 236.0,237.0 254.0,227.0 - - 228.3,187.7 - 227.7,208.3 267.7,199.7 0.74
1040 382.0,306.0 458.0,143.0 285.0,145.0 348.0,126.0 - 255.0,208.0 245.0,238.0 259.0,240.0 378.0,281.0 - 242.3,185.3 - 240.3,205.3 275.0,212.7 0.80
"""


def reference_points():
    times, coords, visibility = [], [], []
    for line in REFERENCE.strip().splitlines():
        fields = line.split()
        times.append(int(fields[0]))
        coords.append([[np.nan, np.nan] if s == '-' else list(map(float, s.split(',')))
                       for s in fields[1:-1]])
        visibility.append(float(fields[-1]))
    return np.array(times), np.array(coords), np.array(visibility)


def sample(im, x, y):
    """Bilinear interpolation in pixel-centre coordinates."""
    x = np.clip(x, 0, im.shape[1] - 1.001)
    y = np.clip(y, 0, im.shape[0] - 1.001)
    i, j = x.astype(np.int32), y.astype(np.int32)
    a, b = x-i, y-j
    return ((1-b)*((1-a)*im[j, i] + a*im[j, i+1])
            + b*((1-a)*im[j+1, i] + a*im[j+1, i+1]))


def patch(im, centers, dx, dy):
    return sample(im, centers[:, 0, None]+dx, centers[:, 1, None]+dy)


def follow(images, indices, anchors, initial_velocity):
    """Two-scale Lucas-Kanade tracking with a robust translation and brightness fit."""
    result = np.full((len(indices), len(anchors), 2), np.nan)
    p = np.nan_to_num(anchors, nan=320.)
    valid = np.isfinite(anchors)
    result[0] = anchors
    velocity = initial_velocity
    grids = [np.meshgrid(np.arange(-6, 7)*s, np.arange(-6, 7)*s) for s in (2, 1)]
    for k, (i, j) in enumerate(zip(indices[:-1], indices[1:]), 1):
        guess = p + np.clip(velocity*(j-i), -10, 10)
        for dx, dy in grids:
            dx, dy = dx.ravel(), dy.ravel()
            template = patch(images[i], p, dx, dy)
            gx = (patch(images[i], p, dx+1, dy)-patch(images[i], p, dx-1, dy))/2
            gy = (patch(images[i], p, dx, dy+1)-patch(images[i], p, dx, dy-1))/2
            gx -= gx.mean(1, keepdims=True)
            gy -= gy.mean(1, keepdims=True)
            for _ in range(5):
                residual = template - patch(images[j], guess, dx, dy)
                residual -= residual.mean(1, keepdims=True)
                weights = 1/np.maximum(1., abs(residual)/12)
                a = (weights*gx*gx).sum(1)+8
                b = (weights*gx*gy).sum(1)
                c = (weights*gy*gy).sum(1)+8
                rx, ry = (weights*gx*residual).sum(1), (weights*gy*residual).sum(1)
                det = a*c-b*b
                step = np.column_stack(((c*rx-b*ry)/det, (a*ry-b*rx)/det))
                guess += np.clip(step, -3, 3)
                if np.max(abs(step)) < .075:
                    break
        velocity, p = (guess-p)/(j-i), guess
        result[k] = np.where(valid, p, np.nan)
    return result


def tracked_points(images, times, marks):
    n, m = len(images), marks.shape[1]
    coords = np.full((n, m, 2), np.nan)
    confidence = np.zeros((n, m))
    for k, (a, b) in enumerate(zip(times[:-1], times[1:])):
        indices = np.arange(a, b+1)
        vel = np.nan_to_num((marks[k+1]-marks[k])/(b-a))
        left = follow(images, indices, marks[k], vel)
        right = follow(images, indices[::-1], marks[k+1], vel)[::-1].copy()
        costs = [np.nansum((left[:, 6:8]-right[:, s])**2) for s in (slice(6, 8), slice(7, 5, -1))]
        if costs[1] < costs[0]:
            right[:, 6:8] = right[:, 7:5:-1]
        t = ((indices-a)/(b-a))[:, None]
        valid_l, valid_r = np.isfinite(left[..., 0]), np.isfinite(right[..., 0])
        wl, wr = (1-t)*valid_l, t*valid_r
        denom = np.maximum(wl+wr, 1.e-9)
        avg = (np.nan_to_num(left)*wl[..., None]+np.nan_to_num(right)*wr[..., None])/denom[..., None]
        err = np.nan_to_num(np.sum((left-right)**2, axis=-1))
        conf = np.where(valid_l & valid_r, 1/(1+err*.01*4*t*(1-t)),
                        np.maximum(0, 2.4*(wl+wr)-1.4))
        coords[indices] = np.where((conf > .02)[..., None], avg, np.nan)
        confidence[indices] = conf
    return coords, confidence


def ellipse(im, center, polarity=1):
    """Subpixel centre and four support radii of a high-contrast cap."""
    missing = np.full(6, np.nan)
    if not np.isfinite(center).all():
        return missing
    c = center.copy()
    phi = np.linspace(0, 2*np.pi, 56, endpoint=False)
    ux, uy = np.cos(phi), np.sin(phi)
    r = np.arange(1., 25, .4)
    for _ in range(3):
        z = sample(im, c[0]+ux[:, None]*r, c[1]+uy[:, None]*r)
        grad = polarity*(z[:, :-4]-z[:, 4:])
        ix = grad.argmax(1)
        length, score = r[ix+2], grad[np.arange(len(ix)), ix]
        keep = (score > 20) & (length < 23) & (length > 2.5)
        if keep.sum() < 35:
            return missing
        x, y = length*ux, length*uy
        design = np.column_stack([x*x, 2*x*y, y*y, x, y])
        for _ in range(3):
            coef = np.linalg.lstsq(design[keep], np.ones(keep.sum()), rcond=1.e-8)[0]
            error = abs(design@coef-1)
            keep = (error < max(.12, 2.5*np.median(error[keep]))) & (score > 16)
            if keep.sum() < 30:
                return missing
        a, b, d, u, v = coef
        h = np.array([[a, b], [b, d]])
        if a <= 0 or np.linalg.det(h) < 1.e-7:
            return missing
        offset = -.5*np.linalg.solve(h, [u, v])
        if np.max(abs(offset)) > 6:
            return missing
        cov = np.linalg.inv(h)*(1+offset@h@offset)
        c += offset
        if np.max(abs(offset)) < .15:
            break
    radii = np.sqrt(np.sum((DIRECTIONS@cov)*DIRECTIONS, axis=1))
    if min(radii) < 2.5 or max(radii) > 22 or np.linalg.norm(c-center) > 9:
        return missing
    return np.r_[c, radii]


def scan_arm(video, guide):
    edges = np.full((len(guide), 4, 2), np.nan)
    args = ['ffmpeg', '-v', 'error', '-i', str(video), '-vf', 'crop=640:38:0:214',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-threads', '1', '-']
    with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
        for k, (a, b) in enumerate(guide):
            band = np.frombuffer(proc.stdout.read(38*WIDTH*3), np.uint8).reshape(38, WIDTH, 3)
            for j, row in enumerate(SCAN_ROWS):
                red, green, blue = band[row-214].astype(float).T
                mask = (blue > green-13) & (blue > red-22) & (green > 66)
                runs = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
                candidates = [(u, v) for u, v in runs if 30 < v-u < 105]
                if not candidates:
                    continue
                x = a[0]+(b[0]-a[0])*(row-a[1])/(b[1]-a[1])
                u, v = min(candidates, key=lambda uv: abs(sum(uv)/2-x))
                if abs((u+v)/2-x) < 42:
                    edges[k, j] = [u-.5, v-.5]
        if proc.wait():
            raise ValueError("RGB decoding failed.")
    return edges


def panel_reference(im):
    # Outline of the white inset on link 5. Omit the small printed logo.
    a, b, v = np.array([285., 145.]), np.array([348., 126.]), np.array([4., 14.])
    u = b-a
    rays = []
    for frac in np.linspace(0, 1, 27):
        for sign in (-1, 1):
            if sign > 0 or not .53 < frac < .88:
                rays.append((a+frac*u, sign*v/np.linalg.norm(v)))
    angle = np.arctan2(u[1], u[0])
    for start, sign in [(a, -1), (b, 1)]:
        for t in np.linspace(-1.4, 1.4, 18):
            rays.append((start, sign*np.array([np.cos(angle+t), np.sin(angle+t)])))
    points, normals = [], []
    for start, normal in rays:
        ds = np.arange(0, 24, .25)
        xy = start + ds[:, None]*normal
        vals = sample(im, *xy.T)
        edge = vals[:-4]-vals[4:]
        idx = edge.argmax()
        if edge[idx] > 25:
            points.append(start+normal*(ds[idx]+.5))
            normals.append(normal)
    points = np.asarray(points)
    x, y = points.T
    grad = np.column_stack([sample(im, x-1, y)-sample(im, x+1, y),
                            sample(im, x, y-1)-sample(im, x, y+1)])
    grad /= np.maximum(1.e-8, np.linalg.norm(grad, axis=1)[:, None])
    ok = (grad*np.array(normals)).sum(1) > .4
    basis = np.stack([u, v])
    uv = (points[ok]-a) @ np.linalg.inv(basis)
    return np.column_stack([np.ones(len(uv)), uv]), grad[ok] @ basis.T


def register_panel(im, seed, template, normals):
    mat = np.array([seed[0], seed[1]-seed[0], seed[2]-seed[0]])
    for k in range(14):
        if abs(np.linalg.det(mat[1:])) < 45:
            return seed, 0.
        xy = template @ mat
        n = normals @ np.linalg.inv(mat[1:].T)
        n /= np.maximum(1.e-7, np.linalg.norm(n, axis=1)[:, None])
        search = np.arange(-7., 7.1, .7) if k < 5 else np.arange(-3.6, 3.7, .45)
        x, y = (xy[:, None, :]+n[:, None, :]*search[None, :, None]).transpose(2, 0, 1)
        nx, ny = n[:, 0, None], n[:, 1, None]
        edge = sample(im, x-nx, y-ny)-sample(im, x+nx, y+ny)
        idx = np.argmax(edge-abs(search)[None, :], axis=1)
        contrast, shift = edge[np.arange(len(idx)), idx], search[idx]
        jac = (template[:, :, None]*n[:, None, :]).reshape(len(n), 6)
        weights = np.clip((contrast-9)/65, 0, 1)/np.maximum(1., abs(shift)/1.6)
        delta = np.linalg.solve(jac.T@(weights[:, None]*jac)+np.diag([.2]*4+[.35]*2),
                                jac.T@(weights*shift)).reshape(3, 2)
        mat += .9*delta
        if k > 4 and np.max(abs(delta)) < .045:
            break
    quality = np.mean(np.clip((contrast-12)/45, 0, 1)*(abs(shift) < 1.65))
    return np.array([mat[0], mat[0]+mat[1], mat[0]+mat[2]]), quality


def measurements(video, images):
    times, marks, visibility = reference_points()
    coords, confidence = tracked_points(images, times, marks)
    n = len(images)
    y = np.full((n, 27, 2), np.nan)
    w = np.zeros((n, 27))
    y[:, :12], y[:, 24:26] = coords[:, :12], coords[:, 12:14]
    w[:, :12] = confidence[:, :12]*np.array([1, 1, 1, .9, 1, .34, .8, .8, .3, .42, 1, .55])
    w[:, 24:26] = confidence[:, 12:14]*.75
    for k in range(n):
        for col, start, polarity, weight in [(1, 12, 1, 2.), (4, 18, -1, 1.2)]:
            e = ellipse(images[k], coords[k, col], polarity)
            if np.isfinite(e).all():
                y[k, col], w[k, col] = e[:2], 2.8 if col == 1 else 2.
                y[k, start:start+2] = e[2:].reshape(2, 2)
                w[k, start:start+2] = weight
    arm = scan_arm(video, coords[:, [0, 1]])
    y[:, 14:18], w[:, 14:18] = arm, np.isfinite(arm[..., 0])*.9
    for i, (a, b) in enumerate(zip(times, times[1:])):
        if np.isfinite(visibility[i:i+2]).all():
            val = np.linspace(visibility[i], visibility[i+1], b-a+1)
            y[a:b+1, 26] = val[:, None]*15
            w[a:b+1, 26] = .8
    # The rounded link-4 housing remains visible during wrist self-occlusion.
    for k, x, z in [(675,373,100), (690,381,99), (705,392,94), (720,405,94), (735,420,94),
                    (750,435,100), (765,439,101), (780,425,102), (795,406,103)]:
        y[k, 23], w[k, 23] = [x, z], .55
    w[699:778, [2, 3, 4, 5, 6, 7, 10, 11, 18, 19, 24, 25]] = 0.
    return times, y, w
def match_tips(pred, y, w):
    # Keep the confidence attached to the corresponding measured fingertip.
    target = np.nan_to_num(y)
    weights = np.where(np.isfinite(y[..., 0]), w, 0.)
    tips = target[:, 6:8]
    cost0 = np.sum(weights[:, 6:8, None]*(tips-pred[:, 6:8])**2, axis=(1, 2))
    cost1 = np.sum(weights[:, 6:8, None]*(tips-pred[:, 7:5:-1])**2, axis=(1, 2))
    flip = cost1 < cost0
    target[flip, 6:8] = target[flip, 7:5:-1]
    weights[flip, 6:8] = weights[flip, 7:5:-1]
    return target, weights


def linearize(q, y, w, cutoff):
    h = predict(q)
    target, weights = match_tips(h, y, w)
    residual = target-h
    weights /= np.sqrt(1+np.sum(residual**2, axis=-1)/cutoff**2)
    jac = np.stack([(predict(q+v*1.e-5)-h)*1.e5 for v in np.eye(7)], axis=-1)
    jac = jac.reshape(len(q), -1, 7)
    jt = jac.transpose(0, 2, 1)*np.repeat(weights, 2, axis=1)[:, None, :]
    return jt@jac, (jt@residual.reshape(len(q), -1, 1))[..., 0]


def image_loss(q, y, w, cutoff):
    h = predict(q)
    target, weights = match_tips(h, y, w)
    r2 = np.sum((h-target)**2, axis=-1)
    return (weights*(2*cutoff**2)*(np.sqrt(1+r2/cutoff**2)-1)).sum(axis=1)


def initial_path(y, w):
    # Multiple depth solutions can fit a monocular keyframe. Keep alternatives
    # until their image residuals and continuity across reference frames are known.
    n, k = len(y), 24
    rng = np.random.default_rng(34)
    prior = np.deg2rad([0, -27, 0, -130, 0, 104, -90])
    q = prior + rng.normal(size=(n, k, 7))*[.19, .31, .50, .30, .64, .55, 1.3]
    q[:, :, 0] += np.arcsin(np.clip((y[:, 0, 0]-382)/37, -.95, .95))[:, None]
    q = q.reshape(-1, 7)
    yy, ww = np.repeat(y, k, axis=0), np.repeat(w, k, axis=0)
    reg = np.array([2, 3, 4, 3, 4, 4, .7])
    for it in range(40):
        a, b = linearize(q, yy, ww, 14 if it < 20 else 5)
        delta = np.linalg.solve(a+np.diag(reg+5), (b+reg*(prior-q))[..., None])[..., 0]
        q += delta*np.minimum(1., .30/np.maximum(.001, abs(delta).max(1)))[:, None]
    q[:, 6] = prior[6] + (q[:, 6]-prior[6]+np.pi) % (2*np.pi) - np.pi
    loss = image_loss(q, yy, ww, 4).reshape(n, k)
    q = q.reshape(n, k, 7)
    loss += ((q-prior)**2*reg).sum(2)
    cost, parents = loss[0], np.zeros((n, k), int)
    for i in range(1, n):
        dq = q[i-1, :, None]-q[i, None, :]
        dq[..., 6] = (dq[..., 6]+np.pi) % (2*np.pi)-np.pi
        step = cost[:, None]+np.sum(dq**2*[65, 75, 75, 65, 60, 60, 30], axis=-1)
        parents[i], cost = step.argmin(0), loss[i]+step.min(0)
    ids = [int(cost.argmin())]
    for i in range(n-1, 0, -1):
        ids.append(parents[i, ids[-1]])
    best = q[np.arange(n), ids[::-1]].copy()
    best[:, 6] = np.unwrap(best[:, 6])
    return best


def band_solve(diag, first, second, rhs):
    """Block LDL elimination for the acceleration-regularised normal equations."""
    n = len(diag)
    for i in range(n):
        inv = np.linalg.inv(diag[i])
        rhs[i] = inv @ rhs[i]
        if i+1 < n:
            b = first[i].copy()
            first[i] = inv @ b
            diag[i+1] -= b.T @ first[i]
            rhs[i+1] -= b.T @ rhs[i]
        if i+2 < n:
            c = second[i].copy()
            second[i] = inv @ c
            diag[i+2] -= c.T @ second[i]
            rhs[i+2] -= c.T @ rhs[i]
            first[i+1] -= b.T @ second[i]
    for i in range(n-2, -1, -1):
        rhs[i] -= first[i] @ rhs[i+1]
        if i+2 < n:
            rhs[i] -= second[i] @ rhs[i+2]
    return rhs


def fit_path(q, frames, y, w, smooth, cutoff, iterations):
    q = q.copy()
    n = len(q)
    interval = np.diff(frames)/np.median(np.diff(frames))
    c0, c2 = 1/interval[:-1], 1/interval[1:]
    c1 = -c0-c2
    ident = np.eye(7)
    damping = 1.
    def acceleration(angles):
        return np.diff(np.diff(angles, axis=0)/interval[:, None], axis=0)
    def cost(angles):
        return image_loss(angles, y, w, cutoff).sum() + smooth*np.sum(acceleration(angles)**2)
    for _ in range(iterations):
        diag, rhs = linearize(q, y, w, cutoff)
        diag += ident*damping
        first, second = np.zeros_like(diag), np.zeros_like(diag)
        acc = acceleration(q)
        for i, coef in enumerate((c0, c1, c2)):
            sl = slice(i, i+n-2)
            diag[sl] += (smooth*coef**2)[:, None, None]*ident
            rhs[sl] -= (smooth*coef)[:, None]*acc
        first[:-2] += (smooth*c0*c1)[:, None, None]*ident
        first[1:-1] += (smooth*c1*c2)[:, None, None]*ident
        second[:-2] += (smooth*c0*c2)[:, None, None]*ident
        step = band_solve(diag, first, second, rhs)
        old = cost(q)
        scale = min(1., .35/max(.001, abs(step).max()))
        for _ in range(9):
            candidate = q+scale*step
            if cost(candidate) < old:
                q = candidate
                damping = max(.05, damping/2)
                break
            scale *= .5
        else:
            damping *= 5
        if np.max(abs(step))*scale < 2.e-5:
            break
    return q


def interp(t, vals, new_t):
    return np.column_stack([np.interp(new_t, t, col) for col in vals.T])


def reconstruct(video, images):
    times, y, w = measurements(video, images)
    keys = initial_path(y[times], w[times])
    invisible = (times > 698) & (times < 778)
    keys[invisible, 3:] = interp(times[~invisible], keys[~invisible, 3:], times[invisible])
    keys = fit_path(keys, times, y[times], w[times], 8, 4, 18)
    all_frames = np.arange(len(images))
    knots = np.unique(np.r_[all_frames[::3], times])
    q = fit_path(interp(times, keys, knots), knots, y[knots], w[knots], 6200, 4., 18)
    q_all = interp(knots, q, all_frames)
    stencil_guess = predict(q_all)[:, 20:23]
    template, normals = panel_reference(images[0])
    previous = None
    for i, seed in enumerate(stencil_guess):
        if 699 <= i < 778:
            previous = None
            continue
        guess = seed.copy()
        if np.isfinite(y[i, 2:4]).all():
            guess += y[i, 2]-guess[0]
            guess[1] = y[i, 3]
        choices = [register_panel(images[i], guess, template, normals)]
        if previous is not None:
            advected = previous + guess[0]-last[0]
            advected[1] += (guess[1]-last[1])-(guess[0]-last[0])
            choices.append(register_panel(images[i], advected, template, normals))
        found, score = max(choices, key=lambda pair: pair[1])
        y[i, 20:23] = found
        w[i, 20:23] = np.clip((score-.6)*6, 0, 2)
        previous = found if score > .56 else None
        last = guess
    q = fit_path(q, knots, y[knots], w[knots], 7000, 2.5, 16)
    q_all = fit_path(interp(knots, q, all_frames), all_frames, y, w, 7000*3**4, 2., 12)
    angles = np.rad2deg(q_all)
    angles[:, 6] -= WRIST_PHASE
    return angles


def solve(video):
    video = Path(video).resolve()
    times, _, _ = reference_points()
    expected = times[-1]+1
    # A disk-backed local frame buffer keeps the full recording out of Python's heap.
    with tempfile.TemporaryFile(dir=video.parent) as buf:
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-map', '0:v:0',
                        '-f', 'rawvideo', '-pix_fmt', 'gray', '-threads', '1', '-'],
                       check=True, stdout=buf)
        if buf.tell() != expected*HEIGHT*WIDTH:
            raise ValueError("The frame count or image size differs from the calibrated recording.")
        images = np.memmap(buf, dtype=np.uint8, mode='r', shape=(expected, HEIGHT, WIDTH))
        angles = reconstruct(video, images)
        del images
    if not np.isfinite(angles).all():
        raise ArithmeticError("The fit produced a non-finite joint angle.")
    output = Path('joint_angles.csv')
    header = 'frame_index,'+','.join(f'j{j}_deg' for j in range(1, 8))
    tmp = tempfile.NamedTemporaryFile(mode='w', dir=output.parent, delete=False)
    temp_path = Path(tmp.name)
    try:
        with tmp:
            np.savetxt(tmp, np.column_stack([np.arange(expected), angles]), delimiter=',',
                       fmt=['%d']+['%.6f']*7, header=header, comments='')
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', help='path to the supplied video.mp4')
    args = parser.parse_args()
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        print(solve(args.video))
