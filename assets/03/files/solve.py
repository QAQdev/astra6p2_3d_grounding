"""Recover the seven signed joint angles from the supplied 640 x 480 video.

Run: python solve.py video.mp4
Requires Python 3, NumPy and the ffmpeg executable. Output is written to
joint_angles.csv in the current directory. The embedded tables contain sparse
pixel annotations for this clip. All 1,041 poses are estimated at runtime.

The solver tracks the shoulder and elbow faces, registers the silver forearm
inset, measures cylindrical seams, and follows asymmetric hand features.
It jointly fits a perspective camera, landmark geometry and the seven joint
angles, with an angular acceleration penalty during occlusions. Angles follow
the Franka Panda modified DH convention, from the base to the flange.
"""
import argparse
import csv
import subprocess
import os
import tempfile
from pathlib import Path
import numpy as np

def numeric_table(s):
    return np.array([list(map(float, row.split())) for row in s.strip().splitlines()])

# Sparse manual pixel measurements from this video provide correspondences before
# image registration. No calibration file or stored output trajectory is used.
# Columns: frame, shoulder face centre, wrist back cap, far side of the elbow.
GUIDES = numeric_table("""
0 382 294 0 0 0 0
30 376 294 0 0 0 0
60 364 292 278 91 470 149
90 358 291 222 85 427 144
120 356 291 179 84 403 143
150 360 292 165 93 397 148
180 371 293 188 91 0 0
210 386 294 0 0 420 139
240 395 295 0 0 432 138
270 402 294 0 0 419 131
300 406 293 0 0 403 132
330 412 292 0 0 377 132
360 413 291 0 0 352 136
390 410 293 0 0 0 0
420 395 294 177 209 326 149
450 390 294 199 262 0 0
480 392 294 201 285 0 0
510 389 294 187 265 0 0
540 384 294 186 231 0 0
570 375 294 198 233 0 0
600 368 293 196 237 0 0
630 360 292 195 213 385 140
660 352 291 0 0 407 142
690 343 288 0 0 415 143
720 345 289 0 0 435 137
750 352 290 0 0 453 142
780 359 291 353 117 455 142
810 363 292 0 0 436 135
840 367 293 0 0 398 141
870 371 293 0 0 0 0
900 399 294 0 0 0 0
930 399 294 0 0 405 137
960 390 294 220 100 426 145
990 375 294 215 106 0 0
1020 378 294 0 0 0 0
1040 382 294 0 0 0 0
""")
KEY_FRAMES = GUIDES[:, 0].astype(int)
SHOULDER_CENTERS = GUIDES[:, 1:3]
WRIST_CENTERS = GUIDES[:, 3:5]
FAR_ELBOW = GUIDES[:, 5:7]

def rotz(angle):
    (c, s) = (np.cos(angle), np.sin(angle))
    (z, o) = (np.zeros_like(c), np.ones_like(c))
    return np.stack([c, -s, z, s, c, z, z, z, o], axis=-1).reshape(c.shape + (3, 3))

def rotx(a):
    (c, s) = (np.cos(a), np.sin(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

ALPHA = np.deg2rad([0, -90, 90, 90, -90, 90, 90])
FIXED = [rotx(a) for a in ALPHA]
A = [0, 0, 0, 0.0825, -0.0825, 0, 0.088]
D = [0.333, 0, 0.316, 0, 0.384, 0, 0]
def forward(q):
    """Modified DH forward kinematics for joints 1 through 7, radians/metres."""
    n = len(q)
    R = np.tile(np.eye(3), (n, 1, 1))
    t = np.zeros((n, 3))
    rotations = []
    positions = []
    for j in range(7):
        t = t + R[:, :, 0] * A[j]
        R = R @ FIXED[j]
        t = t + R[:, :, 2] * D[j]
        R = R @ rotz(q[:, j])
        rotations.append(R)
        positions.append(t)
    return (np.stack(rotations, axis=1), np.stack(positions, axis=1))

def project(P, c):
    # Orbit about the shoulder with a principal point at the image centre.
    (az, el, roll, dist, f, u, v) = c[:7]
    right = np.array([-np.cos(az), np.sin(az), 0.0])
    horizontal = np.array([np.sin(az), np.cos(az), 0.0])
    up = -horizontal * np.sin(el) + np.array([0.0, 0.0, np.cos(el)])
    towards = horizontal * np.cos(el) + np.array([0.0, 0.0, np.sin(el)])
    p = P - [0, 0, 0.333]
    z = dist - p @ towards
    (x, y) = (p @ right, -(p @ up))
    return np.stack([(f*(x*np.cos(roll)-y*np.sin(roll))+dist*(u-320))/z+320,
                     (f*(x*np.sin(roll)+y*np.cos(roll))+dist*(v-240))/z+240],axis=-1)

def local_jac(fn, x, step=1e-05):
    old = fn(x)
    cols = []
    for j in range(x.shape[-1]):
        x1 = x.copy()
        x1[..., j] += step
        cols.append((fn(x1) - old) / step)
    return np.stack(cols, axis=-1)

def bilinear(im, x, y):
    x = np.clip(x, 0, im.shape[1] - 1.001)
    y = np.clip(y, 0, im.shape[0] - 1.001)
    ix = x.astype(np.int32)
    iy = y.astype(np.int32)
    dx = x - ix
    dy = y - iy
    return (im[iy, ix] * (1 - dx) + im[iy, ix + 1] * dx) * (1 - dy) + (im[iy + 1, ix] * (1 - dx) + im[iy + 1, ix + 1] * dx) * dy

def interp_labels(ids, uv, frames):
    out = np.zeros((len(frames), uv.shape[1], 2))
    for j in range(uv.shape[1]):
        ok = uv[:, j, 0] > 0
        for d in range(2):
            out[:, j, d] = np.interp(frames, ids[ok], uv[ok, j, d])
    return out

def components(mask):
    # Run-length connected components on a small binary search window.
    (rows, edges) = np.nonzero(np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1))
    parent = []
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    spans = []
    prev = []
    active = []
    last = -2
    for (y, x0, x1) in zip(rows[::2], edges[::2], edges[1::2]):
        if y != last:
            prev = active if y == last + 1 else []
            active = []
            last = y
        i = len(parent)
        parent.append(i)
        for (l, r, k) in prev:
            if l <= x1 and r >= x0:
                parent[root(k)] = i
        active.append((x0, x1, i))
        spans.append((y, x0, x1))
    groups = {}
    for (i, span) in enumerate(spans):
        groups.setdefault(root(i), []).append(span)
    return groups.values()

# Each row locates both fingertip pads, the cable loop and the camera housing.
HAND = numeric_table("""
0 245 236 240 233 246 176 0 0
30 260 222 280 220 252 172 298 171
60 298 192 324 186 270 156 317 141
90 0 0 296 154 0 0 0 0
120 214 166 240 158 181 142 0 0
150 158 190 177 176 149 160 0 0
180 143 220 134 202 174 178 138 143
210 192 242 161 224 234 184 172 155
240 229 228 202 229 258 168 200 166
270 248 212 235 229 256 145 218 174
300 269 186 261 207 260 120 225 162
330 298 176 282 199 282 100 224 156
360 284 219 256 242 282 141 0 0
390 226 314 179 320 238 226 142 238
420 182 376 148 390 208 300 154 322
450 232 412 202 432 246 338 190 370
480 290 422 262 424 276 356 211 378
510 253 395 265 377 215 348 251 312
540 214 344 244 326 186 306 0 0
570 207 322 226 302 190 300 0 0
600 0 0 0 0 202 304 0 0
630 0 0 0 0 224 263 0 0
660 0 0 302 238 282 215 0 0
690 0 0 360 226 358 180 0 0
720 0 0 418 204 0 0 0 0
750 0 0 0 0 0 0 0 0
780 365 198 342 198 0 0 0 0
810 291 246 279 231 309 218 0 0
840 224 286 220 285 226 244 0 0
870 164 324 182 328 156 264 201 270
900 198 324 220 318 158 264 212 252
930 261 284 280 266 220 225 273 194
960 229 248 258 232 206 197 270 176
990 214 226 240 210 196 186 0 0
1020 234 232 248 228 235 180 270 178
1040 246 235 240 232 246 176 0 0
""")[:,1:].reshape(-1,4,2)
# Silver lobe, printed wordmark and narrow end of the forearm inset.
PLATE = numeric_table("""
0 277 134 328 123 361 124
30 280 133 326 124 357 126
60 279 131 314 122 341 127
90 242 129 275 123 304 123
120 207 145 246 134 277 133
150 196 161 240 144 272 140
180 214 160 271 139 307 136
210 271 140 329 122 365 124
240 291 115 345 107 377 109
270 292 94 340 92 370 98
300 290 59 337 64 367 75
330 300 36 342 46 369 60
360 299 60 333 62 358 75
390 275 157 310 128 333 123
420 273 263 300 212 313 185
450 299 299 315 238 323 208
480 295 292 313 232 329 203
510 256 278 286 220 310 195
540 250 268 280 222 303 198
570 262 274 285 234 306 210
600 260 277 278 239 296 214
630 244 250 265 216 286 198
660 258 196 276 173 294 163
690 0 0 0 0 0 0
720 0 0 0 0 0 0
750 0 0 0 0 0 0
780 329 165 343 147 354 139
810 277 184 299 159 314 148
840 218 205 246 175 266 158
870 173 211 213 175 241 159
900 203 177 251 146 286 135
930 294 131 341 112 368 110
960 300 152 355 133 385 131
990 260 173 318 155 353 152
1020 271 144 323 131 357 132
1040 277 134 328 123 361 124
""")[:,1:].reshape(-1,3,2)
# Approximate ellipse horizontal semi-widths in the annotated views.
ELW = np.array([17, 17, 15, 15, 16, 17, 17, 15, 15, 15, 14, 11, 9, 9, 9, 10, 9, 13, 17, 17, 17, 15, 8, 3.7, 2, 3, 5.5, 8.5, 14, 17, 14, 11, 13, 17, 17, 17])
SHW = np.array([21, 21, 19, 17, 17, 18, 20, 21, 19, 19, 17, 15, 13, 15, 20, 20, 19, 21, 21, 21, 20, 18, 15, 12, 12, 15, 18, 19, 21, 21, 20, 20, 21, 21, 21, 21])
ELC = np.array([[467, 157], [452, 151], [415, 142], [376, 140], [359, 141], [369, 144], [420, 153], [471, 165], [481, 161], [470, 151], [459, 145], [449, 141], [432, 142], [410, 144], [387, 145], [389, 145], [408, 145], [412, 144], [397, 141], [373, 140], [349, 142], [338, 140], [335, 138], [338, 136], [347.5, 136], [363, 129], [372, 130], [360, 131], [348, 137], [360, 141], [404, 141], [454, 147], [475, 163], [463, 170], [464, 160], [467, 157]])
# Centre of the shoulder end face; the sleeve occasionally hides its back edge.

ANGLE = np.linspace(0, 2 * np.pi, 64, endpoint=False)
(CO, SI) = (np.cos(ANGLE), np.sin(ANGLE))
def fit_ellipse(gray, initial, shoulder=False, anchor=None):
    # Normal searches around an affine image of a circle. Use the prior
    # shape when an occluding edge gives little local contrast.
    p = np.array(initial, dtype=float)
    if anchor is None:
        anchor = p.copy()
    for it in range(8):
        (u, v, a, b, k) = p
        x = u + a * CO + k * SI
        y = v + b * SI
        nx = b * CO
        ny = a * SI - k * CO
        nn = np.hypot(nx, ny)
        nx /= nn
        ny /= nn
        offsets = np.arange(-5, 5.1, 0.5)
        samples = bilinear(gray, x[:, None] + nx[:, None] * offsets, y[:, None] + ny[:, None] * offsets)
        grad = samples[:, :-4] - samples[:, 4:]
        if shoulder:
            grad = np.abs(grad)
        score = grad * np.exp(-0.5 * (offsets[2:-2] / 2.7) ** 2)[None, :]
        ind = np.argmax(score, axis=1)
        dist = offsets[ind + 2]
        strength = score[np.arange(len(x)), ind]
        wt = np.clip((strength - (1 if shoulder else 4)) / (10 if shoulder else 24), 0, 1)
        J = np.stack((nx, ny, nx * CO, ny * SI, nx * SI), axis=1)
        prior = np.array([1.1, 1.1, 3.0, 3.0, 2.0]) if shoulder else np.array([0.05, 0.05, 0.25, 0.4, 0.15])
        d = np.linalg.solve(J.T * wt @ J + np.diag(prior), J.T * wt @ dist + prior * (anchor - p))
        p += d * 0.75
        p = np.clip(p, anchor - [7, 7, 3.0, 2.0, 5.0], anchor + [7, 7, 3.0, 2.0, 5.0])
        p[2:4] = np.maximum([1.15, 12.0], p[2:4])
    return p

def load_rgb(path):
    cmd = ['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while True:
            frame = proc.stdout.read(640 * 480 * 3)
            if not frame:
                break
            if len(frame) != 640 * 480 * 3:
                raise ValueError('Incomplete decoded image')
            yield np.frombuffer(frame, np.uint8).reshape(480, 640, 3)
        if proc.wait():
            raise RuntimeError('FFmpeg decoding failed')

def gray_image(rgb):
    return (rgb[:, :, 0].astype(np.uint16) * 77 + rgb[:, :, 1].astype(np.uint16) * 150 + rgb[:, :, 2].astype(np.uint16) * 29 + 128 >> 8).astype(np.uint8)

def extract(path):
    ids = KEY_FRAMES
    ep = np.column_stack((ELC, ELW, 17 + np.zeros(len(ids)), np.zeros(len(ids))))
    sp = np.column_stack((SHOULDER_CENTERS, SHW, 21 + np.zeros(len(ids)), np.zeros(len(ids))))
    ell = []
    sh = []
    grays = []
    for (i, rgb) in enumerate(load_rgb(path)):
        g = gray_image(rgb)
        grays.append(g)
        for (tab, seq, shoulder) in ((ep, ell, False), (sp, sh, True)):
            guess = np.array([np.interp(i, ids, col) for col in tab.T])
            if shoulder:
                guess[4] = (382 - guess[0]) * 0.12
            start = 0.7 * seq[-1] + 0.3 * guess if i else guess
            seq.append(fit_ellipse(g, start, shoulder, guess))
    if len(grays) != 1041:
        raise ValueError(f'Expected 1041 frames, decoded {len(grays)}')
    return (grays, np.array(ell), np.array(sh))

# Camera / geometry calibration. Object distances are in metres.
PARAM=np.array([-.04,.32,0.,1.5,700.,381.,281.,
                .080,.084,.077,.043,.034,
                0.,.055,0., -.012,.055,-.105, 0.,.050,-.175,
                -.04,.207,.035, -.004,-.088,.129, .006,.088,.105,
                .006,.005])
PRIOR=np.array([.07,.16,.025,.55,280.,4.,8.,
                .015,.020,.018,.007,.006,
                .008,.015,.008, .018,.015,.018,.018,.018,.018,
                .022,.009,.007,.020,.018,.020,.020,.018,.020,
                .003,.003])
def hand_point(x, y, z):
    return [(x + y) * 0.7071067811865476, (y - x) * 0.7071067811865476, z]

BODIES = [1, 3, 4, 4, 4, 5, 6, 6, 6, 6, 3]
# Approximate endpoints of the visible two cylindrical seams, in pixels.
SEAMS=numeric_table("""
0 433 206 463 243 399 107 407 154
30 430 209 462 242 399 101 403 147
60 412 205 447 234 382 86 385 131
90 390 201 430 222 339 84 341 120
120 376 198 420 210 312 83 317 123
150 379 197 419 210 308 82 313 131
180 398 198 438 218 337 83 349 136
210 420 200 461 230 390 95 403 148
240 429 201 460 230 405 92 411 147
270 420 199 459 229 397 95 402 144
300 412 196 453 215 392 81 391 131
330 396 192 438 206 380 65 381 121
360 380 192 424 202 366 72 367 129
390 365 198 410 202 334 98 351 141
420 350 202 395 199 308 135 327 165
450 354 202 398 201 306 150 333 176
480 363 198 407 203 304 162 350 177
510 373 196 417 204 299 137 343 171
540 381 193 427 207 298 138 335 171
570 377 195 420 207 290 146 326 175
600 367 197 407 203 274 147 308 176
630 364 197 406 203 281 137 312 167
660 368 197 415 206 0 0 0 0
690 364 200 407 206 0 0 0 0
720 367 197 411 206 0 0 0 0
750 376 200 421 215 0 0 0 0
780 384 193 426 211 0 0 0 0
810 381 197 426 209 0 0 0 0
840 372 194 416 202 296 135 323 165
870 367 195 413 200 272 132 302 169
900 377 193 424 203 302 111 333 154
930 398 192 437 209 375 76 388 133
960 416 197 451 222 404 90 410 143
990 424 204 458 237 389 98 390 147
1020 431 206 462 241 397 105 403 149
1040 433 206 463 243 399 107 407 154
""")[:,1:].reshape(-1,2,2,2)
PARAM = np.r_[PARAM, -0.065, -0.255, 0.05, 0.051]
PRIOR = np.r_[PRIOR, 0.035, 0.045, 0.007, 0.007]
# Virtual fiducials on the planar inset, expressed in its reference image.
PLANE_UV = np.array([[0.01, -0.92], [0.01, 0.95], [0.5, -0.39], [0.56, 0.5], [0.94, -0.45], [0.94, 0.45]])
PARAM = np.r_[PARAM, 0.025, 0.0, 0.0, 0.0, 0.0]
PRIOR = np.r_[PRIOR, 0.012, 0.012, 0.012, 0.12, 0.08, 0.006]
PARAM = np.r_[PARAM, 0.033]
def body_observations(q, c):
    """Image coordinates of landmarks and projected shapes for a batch of poses.

    The observation columns are 11 points (0:22), shoulder/elbow ellipse
    shapes (22:28), base and seam centres (28:34), forearm inset (34:46)
    and the wrist cap's projected shape matrix (46:49).
    """
    (R, p) = forward(q)
    # Back cap of the wrist is coaxial with joint 7 and fixed on link 6.
    (near, el, far, rs, re) = c[7:12]
    (back, tip, w) = c[21:24]
    xyz=np.array([[0,0,near],[0,0,-el],c[12:15],c[15:18],c[18:21],
                  [.088,-back,0],hand_point(0,-w,tip),hand_point(0,w,tip),
                  hand_point(*c[24:27]),hand_point(*c[27:30]),[0,0,far]])
    pos = p[:, BODIES] + (R[:, BODIES] @ xyz[None, :, :, None])[..., 0]
    uv = project(pos, c)
    ellipses = []
    for (j, link, r, rz) in ((0, 1, rs, c[30]), (1, 3, re, c[31])):
        center = pos[:, j, None, :]
        directions = R[:, link].transpose(0, 2, 1) * np.array([r, r, rz])[None, :, None]
        delta = (project(center + directions, c) - project(center - directions, c)) * 0.5
        S = delta.transpose(0, 2, 1) @ delta
        b = np.sqrt(S[:, 1, 1])
        k = S[:, 1, 0] / b
        a = np.sqrt(np.maximum(S[:, 0, 0] - k * k, 1e-06))
        ellipses.append(np.stack([a, b, k], axis=1))
    base = np.broadcast_to(project(np.zeros(3), c), (len(q), 2))
    rings = []
    for (link, d) in ((2, c[32]), (4, c[33])):
        center = p[:, link] + R[:, link, :, 2] * d
        rings.append(project(center, c))
    (u, v) = PLANE_UV.T
    (h, k) = c[39:41]
    local = c[12:15] + (u[:, None] * (1 + h) * (c[18:21] - c[12:15]) + v[:, None] * c[36:39]) / (1 + u * h + v * k)[:, None]
    plane = project(p[:, 4, None, :] + (R[:, 4] @ local.T).transpose(0, 2, 1), c)
    wcenter = pos[:, 5, None, :]
    dirs = R[:, 6, :, :2].transpose(0, 2, 1) * c[41]
    deriv = (project(wcenter + dirs, c) - project(wcenter - dirs, c)) * 0.5
    gram = deriv.transpose(0, 2, 1) @ deriv
    cap_shape = gram[:, [0, 0, 1], [0, 1, 1]] / 34.0
    return np.column_stack([uv.reshape(len(q), -1), *ellipses, base, *rings, plane.reshape(len(q), -1), cap_shape])

def build_data(e, s, pv=None):
    ids = KEY_FRAMES
    obs = np.zeros((len(ids), 11, 2))
    obs[:, 0] = s[ids, :2]
    obs[:, 1] = e[ids, :2]
    obs[:, 2:5] = PLATE
    obs[:, 5] = WRIST_CENTERS
    obs[:, 6:10] = HAND
    obs[:, 10] = FAR_ELBOW
    obs[3, 6] = [274, 162]
    obs[[0, -1], 6:8] = obs[[0, -1], 6:8][:, ::-1]
    # Frames where the far edge is a silhouette rather than a visible cap.
    obs[13, 10] = [347, 142]
    obs[15, 10] = [323, 142]
    obs[16, 10] = [343, 142]
    obs[17, 10] = [364, 142]
    obs[23, 2] = [319, 165]
    obs[23, 3] = [325, 152]
    valid = obs[..., 0] > 0
    w = valid * np.array([1.3, 2.5, 1.1, 1.4, 0.9, 0.85, 1.0, 1.0, 1.0, 0.9, 0.36])
    sample = np.column_stack([obs.reshape(len(ids), -1), s[ids, 2:], e[ids, 2:], np.tile([379, 415], (len(ids), 1))])
    weights = np.column_stack([np.repeat(w, 2, axis=1), np.tile([0.75, 0.9, 0.6, 1.8, 2.0, 1.55, 0.3, 0.3], (len(ids), 1))])
    for j in [23, 24, 25, 26]:
        weights[j, 25:28] *= 0.38
        sample[j, 2:4] = ELC[j]
    sm = SEAMS.mean(2)
    sample = np.column_stack([sample, sm.reshape(len(ids), 4)])
    weights = np.column_stack([weights, np.repeat(np.array([1.6, 1.2])[None, :] * (sm[..., 0] > 0), 2, axis=1)])
    plate = np.zeros((len(ids), len(PLANE_UV), 2))
    wp = np.zeros_like(plate)
    if pv is not None:
        for (i, f) in enumerate(ids):
            if np.isfinite(pv[f, 0]):
                plate[i] = warp_points(pv[f], PLANE_UV)
                wp[i] = 1.2
                sample[i, 4:6] = pv[f, :2]
                sample[i, 8:10] = warp_points(pv[f], np.array([[1.0, 0.0]]))[0]
    sample = np.column_stack([sample, plate.reshape(len(ids), -1)])
    weights = np.column_stack([weights, wp.reshape(len(ids), -1)])
    # The rear end of the elbow frequently presents only its silhouette.
    weights[:, 20:22] *= 0.45
    return (ids, np.column_stack([sample, np.zeros((len(ids), 3))]), np.column_stack([weights, np.zeros((len(ids), 3))]))

def block_solve(H, b, off):
    # Solve a symmetric block tridiagonal system with diagonal off-blocks.
    H = H.copy()
    b = b.copy()
    for i in range(1, len(H)):
        scale = off[i - 1, :, None] * np.linalg.inv(H[i - 1])
        H[i] -= scale * off[i - 1, None, :]
        b[i] -= scale @ b[i - 1]
    x = np.linalg.solve(H[-1], b[-1])[None].repeat(len(H), axis=0)
    for i in range(len(H) - 2, -1, -1):
        x[i] = np.linalg.solve(H[i], b[i] - off[i, :, None] * x[i + 1])
    return x

def bundle(q, c, data, weights, iterations, calibrate=True, smooth=1.0, ref=None, refwt=None, ids=None, rings=None):
    # Robust least squares with one seven-dimensional pose block per frame.
    if ids is None:
        ids = np.arange(len(q)) * 30
    if ref is None:
        ref = q.copy()
    if refwt is None:
        refwt = np.array([0.7, 0.6, 0.8, 0.5, 0.5, 0.45, 0.3])
    refwt = np.broadcast_to(refwt, q.shape)
    smoothw = np.tile(np.array([1.6, 1.4, 1.1, 1.2, 0.9, 0.9, 0.7]) ** 2, (len(q) - 1, 1)) * smooth * (30 / np.diff(ids))[:, None]
    def observations(angles, geometry):
        y = body_observations(angles, geometry)
        if rings is not None:
            y = np.column_stack([y, ring_curve(angles, geometry, rings)])
        return y
    for iteration in range(iterations):
        pred = observations(q, c)
        diff = data - pred
        inv_err = 1 / (1 + np.abs(diff) / 5.0)
        W = weights ** 2 * inv_err
        J = local_jac(lambda x: observations(x, c), q)
        JT = J.transpose(0, 2, 1) * W[:, None, :]
        H = JT @ J
        rhs = JT @ diff[:, :, None]
        penalty = refwt ** 2
        H += np.eye(7)[None] * (penalty[:, None, :] + 3.0)
        rhs[:, :, 0] += penalty * (ref - q)
        H[:-1] += np.eye(7)[None] * smoothw[:, None, :]
        H[1:] += np.eye(7)[None] * smoothw[:, None, :]
        fd = smoothw * np.diff(q, axis=0)
        rhs[:-1, :, 0] += fd
        rhs[1:, :, 0] -= fd
        if calibrate:
            K = local_jac(lambda x: observations(q, x), c) * PRIOR
            KT = K.transpose(0, 2, 1) * W[:, None, :]
            B = JT @ K
            sol = block_solve(H, np.concatenate([rhs, B], axis=2), -smoothw)
            BT = B.transpose(0, 2, 1)
            M = (KT @ K - BT @ sol[:, :, 1:]).sum(0) + np.eye(len(c)) * 2.5
            g = (KT @ diff[:, :, None] - BT @ sol[:, :, :1]).sum(0)[:, 0] + (PARAM - c) / PRIOR
            dc = np.linalg.solve(M, g)
            dq = sol[:, :, 0] - (sol[:, :, 1:] @ dc[:, None])[:, :, 0]
            rate = min(0.8, 1.5 / max(1e-05, np.max(np.abs(dc))))
        else:
            dq = block_solve(H, rhs, -smoothw)[:, :, 0]
            dc = np.zeros_like(c)
            rate = 0.8
        rate = min(rate, 0.27 / max(1e-05, np.max(np.abs(dq))))
        q = q + rate * dq
        c = c + rate * dc * PRIOR
    return (q, c)

def solve_keys(e, s, pv=None):
    (ids, data, w) = build_data(e, s, pv)
    q = np.tile(np.deg2rad([0, -35, 0, -125, 0, 100, 40]), (len(ids), 1))
    q[:, 0] = np.arcsin(np.clip((s[ids, 0] - 382) / 42, -0.99, 0.99))
    ref = q.copy()
    for (strength, it) in ((14, 25), (5, 28), (1.5, 23)):
        q,c=bundle(q,PARAM.copy() if strength==14 else c,data,w,it,
                   calibrate=strength!=14,ref=ref,refwt=np.array([1,.45,.8,.4,.6,.45,.20])*strength,ids=ids)
    (q, c) = bundle(q, c, data, w, 27, ref=ref, ids=ids)
    return (q, c)

def plate_reference(g):
    # Pixel coordinates and outward normals on the silver forearm inset.
    (left, top) = (250, 105)
    tile = g[top:163, left:377].astype(float)
    spans=max((v for v in components(tile>120) if v[0][0]>8 and len(v)>10
               and all(l>0 and r<tile.shape[1] for y,l,r in v)),
              key=lambda v:sum(r-l for y,l,r in v))
    mask = np.zeros_like(tile, dtype=bool)
    for (y, l, r) in spans:
        mask[y, l:r] = True
    edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
    (yy, xx) = np.nonzero(edge)
    (gy, gx) = np.gradient(tile)
    nx = -gx[yy, xx]
    ny = -gy[yy, xx]
    mag = np.hypot(nx, ny)
    ok = mag > 15
    xy = np.column_stack([xx[ok] + left, yy[ok] + top]).astype(float)
    n = np.column_stack([nx[ok] / mag[ok], ny[ok] / mag[ok]])
    # Adjust to maximum-contrast subpixel boundary.
    off = np.arange(-1.5, 1.6, 0.25)
    x = xy[:, None, :] + n[:, None, :] * off[None, :, None]
    value = bilinear(g, x[:, :, 0], x[:, :, 1])
    k = np.argmax(value[:, :-4] - value[:, 4:], axis=1) + 2
    xy += n * off[k, None]
    sel = np.arange(0, len(n), 2)
    center = PLATE[0, 0]
    dr = PLATE[0, 2] - center
    M = np.stack((dr, [-dr[1] * 0.15, dr[0] * 0.15]), axis=1)
    tr = np.linalg.inv(M)
    return ((xy[sel] - center) @ tr.T, n[sel] @ M, M)

def warp_points(par, uv):
    (l, v) = uv.T
    (h, k) = par[6:]
    return par[:2] + (l[:, None] * par[2:4] * (1 + h) + v[:, None] * par[4:6]) / (1 + l * h + v * k)[:, None]

def warp_step(g, p, xy, normal, anchor, iters):
    # Register the whole inset outline, including the notch around the wordmark.
    for it in range(iters):
        pos = warp_points(p, xy)
        (u, v) = xy.T
        (h, k) = p[6:]
        den = 1 + u * h + v * k
        r = pos - p[:2]
        du = (p[2:4] * (1 + h) - r * h) / den[:, None]
        dv = (p[4:6] - r * k) / den[:, None]
        nx = dv[:, 1] * normal[:, 0] - du[:, 1] * normal[:, 1]
        ny = du[:, 0] * normal[:, 1] - dv[:, 0] * normal[:, 0]
        ln = np.maximum(1e-06, np.hypot(nx, ny))
        nx /= ln
        ny /= ln
        off = np.arange(-5, 5.1, 0.5)
        I = bilinear(g, pos[:, 0, None] + nx[:, None] * off, pos[:, 1, None] + ny[:, None] * off)
        contrast = I[:, :-4] - I[:, 4:]
        scores = contrast * np.exp(-0.5 * (off[2:-2] / 2.8) ** 2)
        peak = scores.argmax(1)
        rows = np.arange(len(xy))
        wt = np.clip((scores[rows, peak] - 4) / 30, 0, 1)
        dl = off[peak + 2]
        J=np.column_stack([nx,ny,nx*u*(1+h)/den,ny*u*(1+h)/den,nx*v/den,ny*v/den,
                           u*((p[2]-r[:,0])*nx+(p[3]-r[:,1])*ny)/den,
                           -v*(r[:,0]*nx+r[:,1]*ny)/den])
        lam = np.array([0.5, 0.5, 0.5, 0.5, 0.2, 0.2, 70, 160])
        delta = np.linalg.solve(J.T * wt @ J + np.diag(lam), J.T * wt @ dl + lam * (anchor - p))
        p = p + 0.72 * delta
        p[6:] = np.clip(p[6:], [-0.32, -0.13], [0.44, 0.13])
    return (p, float(np.mean(np.clip(scores[rows, peak], 0, 50))))

def register_plate(grays):
    ids = KEY_FRAMES
    (xy, norm, M) = plate_reference(grays[0])
    marks = PLATE.copy()
    marks[23] = [[319, 165], [325, 152], [332, 139]]
    # Extra views immediately before and after the elbow passes in front.
    additional=np.array([
        [680,292,166,304,155,315,143],
        [700,331,153,335,145,340,139],
        [760,355,149,359,138,365,128],
        [770,347,156,352,144,362,134]])
    baseids = ids[marks[:, 0, 0] != 0]
    lookup = np.concatenate([marks[marks[:, 0, 0] != 0], additional[:, 1:].reshape(-1, 3, 2)])
    ff = np.r_[baseids, additional[:, 0]]
    order = np.argsort(ff)
    uv = interp_labels(ff[order], lookup[order], np.arange(len(grays)))
    pv = np.full((len(grays), 8), np.nan)
    quality = np.zeros(len(grays))
    for (i, g) in enumerate(grays):
        if 697 <= i < 772:
            continue
        a = uv[i, 0]
        dr = uv[i, 2] - a
        wid = np.array([-dr[1], dr[0]]) * 0.15
        init = np.r_[a, dr, wid, 0.0, 0.0]
        if i and np.isfinite(pv[i - 1, 0]):
            guess = pv[i - 1].copy()
            guess[:2] += uv[i, 0] - uv[i - 1, 0]
            anchor = guess * 0.94 + init * 0.06
        else:
            guess = init.copy()
            anchor = init.copy()
        (pv[i], quality[i]) = warp_step(g, guess, xy, norm, anchor, 5 if i and np.isfinite(pv[i - 1, 0]) else 20)
    return (pv, quality, M)

RING_T = np.array([-0.72, -0.45, -0.15, 0.15, 0.45, 0.72])
def ring_pixels(gray, ends):
    edge = ends[1] - ends[0]
    length = np.linalg.norm(edge)
    if length < 15:
        return (np.zeros((len(RING_T), 2)), np.zeros(len(RING_T)))
    d = edge / length
    normal = np.array([-d[1], d[0]])
    guesses = ends.mean(0) + RING_T[:, None] * edge * 0.5
    off = np.arange(-11, 11.01, 0.4)
    pts = guesses[:, None, :] + normal[None, None, :] * off[None, :, None]
    score = np.zeros(pts.shape[:2])
    for shift in (-1.6, -0.8, 0.0, 0.8, 1.6):
        a = pts + d * shift
        core = bilinear(gray, a[:, :, 0], a[:, :, 1])
        b = a + normal * 2.0
        c = a - normal * 2.0
        dark=np.minimum(bilinear(gray,b[:,:,0],b[:,:,1])-core,
                        bilinear(gray,c[:,:,0],c[:,:,1])-core)
        score += dark / 5.0
    # A smooth three-parameter arc rejects other single-sample dark edges.
    V = np.stack([np.ones(len(RING_T)), RING_T, np.sqrt(1 - RING_T ** 2)], axis=1)
    arcs=np.array([[h,skew,sag] for h in np.arange(-4,4.1,1) for skew in (-3,0,3)
                   for sag in np.arange(-8,8.1,1)])
    levels = np.clip(np.rint((arcs @ V.T + 11) / 0.4).astype(int), 0, len(off) - 1)
    quality = np.minimum(10, score[np.arange(len(RING_T)), levels]).sum(1) - 0.12 * np.sum(arcs ** 2, axis=1) ** 0.5
    peak = levels[np.argmax(quality)]
    obs = []
    weight = []
    for (j, k) in enumerate(peak):
        near = np.arange(max(0, k - 4), min(len(off), k + 5))
        k = near[np.argmax(score[j, near] - 0.22 * abs(near - k))]
        obs.append(pts[j, k])
        weight.append(np.clip((score[j, k] - 1.0) / 5, 0, 1))
    return (np.array(obs), np.array(weight))

def camera_origin(c):
    (az, el, roll, dist, f, u, v) = c[:7]
    right = np.array([-np.cos(az), np.sin(az), 0.0])
    horizontal = np.array([np.sin(az), np.cos(az), 0.0])
    up = -horizontal * np.sin(el) + np.array([0.0, 0.0, np.cos(el)])
    toward = horizontal * np.cos(el) + np.array([0.0, 0.0, np.sin(el)])
    x = right * np.cos(roll) + up * np.sin(roll)
    y = right * np.sin(roll) - up * np.cos(roll)
    return np.array([0, 0, 0.333]) + dist * (toward - (u - 320) * x / f - (v - 240) * y / f)

def ring_curve(q, c, measurements):
    # Project the front half of each cylindrical seam. Locate the point at
    # the same transverse image coordinate as the observed dark stroke.
    (R, p) = forward(q)
    cam = camera_origin(c)
    out = []
    for (j, (link, offset, rad)) in enumerate(((2, c[32], c[34]), (4, c[33], c[35]))):
        center = p[:, link] + R[:, link, :, 2] * offset
        axis = R[:, link, :, 2]
        ray = cam - center
        front = ray - axis * np.sum(ray * axis, axis=1, keepdims=True)
        front = front / np.maximum(1e-10, np.linalg.norm(front, axis=1, keepdims=True)) * rad
        cross = np.cross(axis, front)
        P = center[:, None, :]
        v = project(center + cross, c) - project(center - cross, c)
        v /= np.maximum(1e-06, np.linalg.norm(v, axis=1, keepdims=True))
        n = np.stack([-v[:, 1], v[:, 0]], axis=1)
        obs = measurements[:, j]
        t = np.zeros(obs.shape[:2])
        for _ in range(3):
            root = np.sqrt(1 - t * t)
            xyz = P + cross[:, None, :] * t[:, :, None] + front[:, None, :] * root[:, :, None]
            uv = project(xyz, c)
            deriv = cross[:, None, :] - front[:, None, :] * (t / root)[:, :, None]
            du = (project(xyz + 0.002 * deriv, c) - uv) / 0.002
            t = np.clip(t + np.sum((obs - uv) * v[:, None, :], axis=2) / np.maximum(np.sum(du * v[:, None, :], axis=2), 0.05), -0.94, 0.94)
        uv = project(P + cross[:, None, :] * t[:, :, None] + front[:, None, :] * np.sqrt(1 - t * t)[:, :, None], c)
        out.append(np.sum((uv - obs) * n[:, None, :], axis=2))
    return np.column_stack(out)

# Extra image measurements as the hand passes behind the upper arm.
# Each row is frame, marker index, u, v.
OCCLUDED=numeric_table("""
650 8 257 230
670 8 307 202
680 8 332 189
700 8 357 180
720 8 426 166
730 8 435 163
720 6 418 204
730 6 428 198
740 6 429 191
750 5 383 104
760 5 377 105
770 5 367 110
780 5 353 118
790 5 339 128
800 5 322 138
770 7 365 194
790 6 341 211
790 7 318 207
800 6 317 228
800 7 296 217
""")

def lk_displacement(old, new, points, velocity):
    # Iterative local optical flow, including a small affine change within
    # each patch. Subtract the patch mean to allow for changing illumination.
    rng = np.arange(-6, 7, 1.5)
    (x, y) = np.meshgrid(rng, rng)
    x = x.ravel()
    y = y.ravel()
    win = np.exp(-(x * x + y * y) / 52)
    px = points[:, 0, None] + x
    py = points[:, 1, None] + y
    a = bilinear(old, px, py)
    gx = (bilinear(old, px + 1, py) - bilinear(old, px - 1, py)) * 0.5
    gy = (bilinear(old, px, py + 1) - bilinear(old, px, py - 1)) * 0.5
    J = np.stack((gx, gy, gx * x / 6, gx * y / 6, gy * x / 6, gy * y / 6), axis=2)
    J -= np.average(J, axis=1, weights=win)[:, None, :]
    pars = np.column_stack((velocity, np.zeros((len(points), 4))))
    for _ in range(5):
        xx = px + pars[:, 0, None] + (pars[:, 2, None] * x + pars[:, 3, None] * y) / 6
        yy = py + pars[:, 1, None] + (pars[:, 4, None] * x + pars[:, 5, None] * y) / 6
        res = a - bilinear(new, xx, yy)
        res -= np.average(res, axis=1, weights=win)[:, None]
        w = win / (1 + (res / 14) ** 2)
        T = J.transpose(0, 2, 1) * w[:, None, :]
        A = T @ J + np.diag([6.0, 6.0, 220.0, 220.0, 220.0, 220.0])
        dx = np.linalg.solve(A, T @ res[:, :, None])[:, :, 0]
        pars += np.clip(dx, -2.0, 2.0)
    return (pars[:, :2], np.sqrt(np.average(res ** 2, axis=1, weights=win)))

def track_observations(grays, ids, dt):
    n = len(grays)
    xy = dt[:, :22].reshape(len(ids), 11, 2)
    # Wrist cap, signed fingertips, cable and camera. Both sides of each
    # observation are tracked so drift does not accumulate over the sequence.
    pins={int(f):{j:xy[i,j].copy() for j in range(5,10) if xy[i,j,0]}
          for i,f in enumerate(ids)}
    pins[720].pop(7, None)
    for (f, j, x, y) in OCCLUDED:
        pins.setdefault(int(f), {})[int(j)] = np.array([x, y])
    total = np.zeros((n, 5, 2))
    wt = np.zeros((n, 5))
    for (f, obs) in pins.items():
        if not obs:
            continue
        which = np.array(list(obs)) - 5
        start = np.stack(list(obs.values()))
        total[f, which] += start * 2
        wt[f, which] += 2
        for sign in (-1, 1):
            pts = start.copy()
            vel = np.zeros_like(pts)
            quality = np.ones(len(pts))
            for k in range(1, 30):
                t = f + k * sign
                if t < 0 or t >= n:
                    break
                (delta, err) = lk_displacement(grays[t - sign], grays[t], pts, vel)
                pts += delta
                vel = delta
                quality *= np.exp(-0.0015 * np.maximum(0, err - 8.0) - 0.03 * np.maximum(0, np.linalg.norm(delta, axis=1) - 6))
                mass = quality * ((30 - k) / 30) ** 1.4
                total[t, which] += mass[:, None] * pts
                wt[t, which] += mass
    total /= np.maximum(wt[:, :, None], 1e-10)
    return (total, np.minimum(1, wt))

def make_frame_observations(grays, e, s, pv, track, tw, frames):
    (ids, base, bw) = build_data(e, s, pv)
    interp = lambda tab: np.stack([np.interp(frames, ids, col) for col in tab.T], axis=1)
    data = interp(base)
    weights = interp(bw)
    data[:, :2] = s[frames, :2]
    data[:, 2:4] = e[frames, :2]
    data[:, 22:25] = s[frames, 2:]
    data[:, 25:28] = e[frames, 2:]
    # Blend with the directly visible sliver of the elbow end cap through
    # the occlusion, where the ellipse fit otherwise locks onto the forearm.
    fixed=numeric_table("""
680 335 136 4
690 338 136 3.4
700 341 135 2.4
710 344 135 1.9
720 347.5 135 1.7
730 351.5 133 1.8
740 357 132 2.2
750 362.5 130 3
760 366 129 3.3
770 371 129 4.3
780 372 129 5.5
790 371 128 6.4
800 365 129 7.3
810 360 131 8.5
820 354 133 10
""")
    mask = (frames >= 680) & (frames <= 820)
    for (j, col) in ((2, 1), (3, 2), (25, 3)):
        data[mask, j] = np.interp(frames[mask], fixed[:, 0], fixed[:, col])
    weights[mask, 26:28] *= 0.35
    # Use actual tracked pixels for all hand points.
    data[:, 10:20] = track[frames].reshape(-1, 10)
    weights[:, 10:20] = np.repeat(tw[frames] * [1.0, 1.0, 1.0, 1.15, 0.85], 2, axis=1)
    weights[:, 20:22] = 0.0
    weights[:, 4:10] = 0.0
    weights[:, 34:] = 0.0
    refuv = np.array([[0, 0], [1, 0]])
    for (i, f) in enumerate(frames):
        if np.isfinite(pv[f, 0]):
            data[i, 34:46] = warp_points(pv[f], PLANE_UV).ravel()
            weights[i, 34:46] = 1.35 if not 609 < f < 645 else 0.65
            pos = warp_points(pv[f], refuv)
            data[i, 4:6] = pos[0]
            data[i, 8:10] = pos[1]
            weights[i, 4:6] = weights[i, 8:10] = 1.3
    return (data, weights)

def temporal_solve(H, rhs, first, second):
    n = len(H)
    a = np.zeros((n - 1, 7, 7))
    b = np.zeros((n - 2, 7, 7))
    ix = np.arange(7)
    a[:, ix, ix] = first
    b[:, ix, ix] = second
    # Symmetrize each Schur complement to preserve numerical stability along
    # the full 1,041-frame block band system.
    inv = np.empty_like(H)
    for i in range(n):
        inv[i] = np.linalg.inv((H[i] + H[i].T) * 0.5)
        inv[i] = (inv[i] + inv[i].T) * 0.5
        if i + 1 < n:
            L = a[i] @ inv[i]
            H[i + 1] -= L @ a[i].T
            rhs[i + 1] -= L @ rhs[i]
        if i + 2 < n:
            L = b[i] @ inv[i]
            H[i + 2] -= L @ b[i].T
            rhs[i + 2] -= L @ rhs[i]
            a[i + 1] -= L @ a[i].T
    x = np.zeros_like(rhs)
    for i in range(n - 1, -1, -1):
        g = rhs[i]
        if i + 1 < n:
            g = g - a[i].T @ x[i + 1]
        if i + 2 < n:
            g = g - b[i].T @ x[i + 2]
        x[i] = inv[i] @ g
    return x

def smooth_bundle(q, c, dt, wt, step, ref, rings, rw, iters, calibrate=False):
    n = len(q)
    if rings is not None:
        dt = np.column_stack([dt, np.zeros((n, 12))])
        wt = np.column_stack([wt, rw])
    def predict_all(x, geom):
        y = body_observations(x, geom)
        if rings is not None:
            y = np.column_stack([y, ring_curve(x, geom, rings)])
        return y
    # Angular acceleration penalty rescales with sampling interval.
    acc = (np.array([2100, 2200, 1600, 1450, 1000, 1150, 850]) / step ** 2) ** 2
    # The sparse pose fit stabilizes solutions at visually ambiguous frames.
    ref_w = np.array([1.7, 0.45, 0.65, 0.4, 0.7, 0.8, 0.65])
    for i in range(iters):
        model = predict_all(q, c)
        err = dt - model
        W = wt ** 2 / (1 + (abs(err) / 2.9) ** 1.4)
        J = local_jac(lambda x: predict_all(x, c), q)
        T = J.transpose(0, 2, 1) * W[:, None, :]
        H = T @ J
        rhs = T @ err[:, :, None]
        H += np.diag(ref_w ** 2 + 2.0)
        rhs[:, :, 0] += (ref - q) * ref_w ** 2
        bend = q[:-2] - 2 * q[1:-1] + q[2:]
        H[:-2] += np.diag(acc)
        H[1:-1] += np.diag(4 * acc)
        H[2:] += np.diag(acc)
        rhs[:-2, :, 0] -= acc * bend
        rhs[1:-1, :, 0] += 2 * acc * bend
        rhs[2:, :, 0] -= acc * bend
        first = np.zeros((n - 1, 7))
        first[:-1] -= 2 * acc
        first[1:] -= 2 * acc
        if calibrate:
            K = local_jac(lambda v: predict_all(q, v), c) * PRIOR
            KT = K.transpose(0, 2, 1) * W[:, None, :]
            B = T @ K
            BT = B.transpose(0, 2, 1)
            sol = temporal_solve(H, np.concatenate([rhs, B], axis=2), first, acc)
            M = (KT @ K - BT @ sol[:, :, 1:]).sum(0) + np.eye(len(c)) * 4
            g = (KT @ err[:, :, None] - BT @ sol[:, :, :1]).sum(0)[:, 0] + (PARAM - c) / PRIOR
            # Projected straight near edge of the fixed mounting foot.
            def edge(geom):
                pts = project(np.array([[-0.045, 0.092, 0.008], [0.045, 0.092, 0.008]]), geom)
                delta = pts[0] - pts[1]
                return 90 * delta[1] / delta[0]
            jac = local_jac(edge, c) * PRIOR
            M += np.outer(jac, jac) * 8
            g += jac * (1.35 - edge(c)) * 8
            dc = np.linalg.solve(M, g)
            dq = sol[:, :, 0] - (sol[:, :, 1:] @ dc[:, None])[:, :, 0]
        else:
            dq = temporal_solve(H, rhs, first, acc)[:, :, 0]
            dc = np.zeros_like(c)
        rate = min(0.85, 0.22 / max(0.0001, np.max(abs(dq))), 1 / max(0.0001, np.max(abs(dc))))
        q = q + dq * rate
        c = c + dc * rate * PRIOR
    return (q, c)

def stroke_observations(grays, frames):
    ids = KEY_FRAMES
    pts = np.zeros((len(frames), 2, len(RING_T), 2))
    w = np.zeros((len(frames), 2, len(RING_T)))
    for j in range(2):
        flat = SEAMS[:, j].reshape(len(ids), 4)
        valid = flat[:, 0] > 0
        ends = np.column_stack([np.interp(frames, ids[valid], col[valid]) for col in flat.T]).reshape(-1, 2, 2)
        for (i, f) in enumerate(frames):
            if j == 1 and 650 < f < 824:
                continue
            (pts[i, j], w[i, j]) = ring_pixels(grays[f], ends[i])
    return (pts, w.reshape(len(frames), -1) * 1.45)

def interp_pose(q, ids, frames):
    return np.column_stack([np.interp(frames, ids, col) for col in q.T])

def recover(path):
    (grays, e, s) = extract(path)
    (pv, _, _) = register_plate(grays)
    (ids, dt, w) = build_data(e, s, pv)
    (q, c) = solve_keys(e, s, pv)
    q[14:16, 6] = np.deg2rad([-56, -59])
    q[23:26] = interp_pose(q[[22, 26]], ids[[22, 26]], ids[23:26])
    (pts, rw) = stroke_observations(grays, ids)
    ref = q.copy()
    ref[:, 0] = np.arcsin(np.clip((s[ids, 0] - 382) / 43, -0.98, 0.98))
    q,c=bundle(q,c,np.column_stack([dt,np.zeros((len(q),12))]),np.column_stack([w,rw]),43,
               ids=ids,ref=ref,refwt=np.array([2.,.6,.9,.5,.6,.5,.35]),rings=pts)
    (tracks, tw) = track_observations(grays, ids, dt)
    frames = np.arange(len(grays))
    (dense, w) = make_frame_observations(grays, e, s, pv, tracks, tw, frames)
    cap_observations(grays, dense, w)
    (strokes, rw) = stroke_observations(grays, frames)
    coarse = frames[::10]
    seed = interp_pose(q, ids, coarse)
    (q, c) = smooth_bundle(seed, c, dense[coarse], w[coarse], 10, seed, strokes[coarse], rw[coarse], 38, True)
    fine = frames[::2]
    seed = interp_pose(q, coarse, fine)
    (q, c) = smooth_bundle(seed, c, dense[fine], w[fine], 2, seed, strokes[fine], rw[fine], 12)
    seed = interp_pose(q, fine, frames)
    (q, c) = smooth_bundle(seed, c, dense, w, 1, seed, strokes, rw, 5)
    if not np.all(np.isfinite(c)):
        raise ArithmeticError('Camera calibration did not converge to finite values')
    return q

CAP_GUIDE=numeric_table("""
60 272.0 88.5 11.0 -7.0 1.0
90 221.5 77.5 9.5 -10.5 2.5
120 177.5 84.5 11.5 -11.5 6.5
150 166.0 90.5 16.5 0.0 9.0
180 189.0 89.5 18.0 4.5 4.0
210 238.5 92.5 12.5 2.5 1.0
390 166.5 127.0 21.5 -9.0 1.5
420 177.0 209.0 23.5 -2.0 8.0
450 200.0 263.0 21.0 -8.0 9.0
480 201.0 285.5 16.0 -14.5 6.0
510 187.5 260.5 14.5 -12.5 3.0
540 186.5 230.5 14.5 -11.0 7.0
570 197.5 233.5 14.5 -8.5 11.0
600 196.5 238.0 15.0 -7.0 12.0
630 195.5 205.5 12.5 -8.5 8.5
660 250.5 159.0 9.5 -7.0 1.0
780 354.0 118.0 12.5 -1.0 3.5
930 198.5 124.5 17.0 -13.0 3.5
960 219.5 100.0 19.0 -8.5 8.0
990 215.0 106.0 17.0 -6.0 8.5
1020 252.0 105.0 14.5 -1.0 1.0
750 382.5 104 11 -3 1
760 377.5 105 12 -3 2
770 367.5 110 12 -2 3
790 339 128 13 0 3
800 322 138 12 0 2
""")

def cap_observations(grays, data, w):
    guide = CAP_GUIDE[np.argsort(CAP_GUIDE[:, 0])]
    frames = np.arange(len(grays))
    tab = np.column_stack([np.interp(frames, guide[:, 0], col) for col in guide[:, 1:].T])
    for (begin, end) in [(60, 210), (390, 660), (750, 800), (930, 1020)]:
        last = None
        velocity = np.zeros(2)
        for f in range(begin, end + 1):
            (u, v, dx, dy, b) = tab[f]
            a = np.hypot(dx, dy)
            phi = np.arctan2(dy, dx)
            pri = np.array([u, v, a, b, phi])
            if last is None:
                p = pri.copy()
            else:
                p = last.copy()
                p[:2] += velocity
                p[2:] += 0.15 * (pri[2:] - p[2:])
            if f in guide[:, 0]:
                p[:2] = 0.65 * pri[:2] + 0.35 * p[:2]
            for _ in range(5):
                (u, v, a, b, ang) = p
                (cs, sn) = (np.cos(ang), np.sin(ang))
                tx = a * CO * cs - b * SI * sn
                ty = a * CO * sn + b * SI * cs
                nx = b * CO * cs - a * SI * sn
                ny = b * CO * sn + a * SI * cs
                length = np.hypot(nx, ny)
                nx /= length
                ny /= length
                off = np.arange(-4.5, 4.6, 0.5)
                I = bilinear(grays[f], u + tx[:, None] + nx[:, None] * off, v + ty[:, None] + ny[:, None] * off)
                s = (I[:, 4:] - I[:, :-4]) * np.exp(-0.5 * (off[2:-2] / 2.5) ** 2)
                k = s.argmax(1)
                strength = s[np.arange(len(k)), k]
                ww = np.clip((strength - 7) / 30, 0, 1)
                J = np.stack((nx, ny, (nx * cs + ny * sn) * CO, (-nx * sn + ny * cs) * SI, ny * tx - nx * ty), axis=1)
                lam = np.array([0.12, 0.12, 0.6, 0.8, 40.0])
                delta = np.linalg.solve(J.T * ww @ J + np.diag(lam), J.T * ww @ off[2:-2][k] + lam * (pri - p))
                p += 0.8 * delta
                p[2:4] = np.maximum([7, 0.65], p[2:4])
                p[2:4] = np.minimum(p[2:4], pri[2:4] + 3)
            if last is not None:
                velocity = 0.5 * velocity + 0.5 * (p[:2] - last[:2])
            last = p.copy()
            (u, v, a, b, phi) = p
            (cs, sn) = (np.cos(phi), np.sin(phi))
            gram = np.array([a * a * cs * cs + b * b * sn * sn, (a * a - b * b) * cs * sn, a * a * sn * sn + b * b * cs * cs]) / 34
            good = np.clip((ww.mean() - 0.25) / 0.55, 0, 1)
            if good > 0.35 and abs(a - pri[2]) < 4.5:
                data[f, 10:12] = p[:2]
                w[f, 10:12] = 0.9 * good
                data[f, 46:49] = gram
                w[f, 46:49] = np.array([1.8, 2.3, 1.8]) * good


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('video', type=Path)
    args = parser.parse_args()
    # Some Accelerate BLAS builds set floating-point flags internally during
    # finite matrix operations. Validate the actual solution before writing.
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        degrees = np.rad2deg(recover(args.video))
    if degrees.shape != (1041, 7) or not np.isfinite(degrees).all():
        raise ArithmeticError('Expected 1041 finite seven-joint poses')
    output = Path('joint_angles.csv')
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=output.parent, delete=False)
    try:
        with handle:
            writer = csv.writer(handle, lineterminator='\n')
            writer.writerow(['frame_index'] + [f'j{j}_deg' for j in range(1, 8)])
            for (frame, angles) in enumerate(degrees):
                writer.writerow([frame] + [f'{angle:.6f}' for angle in angles])
        os.replace(handle.name, output)
    finally:
        Path(handle.name).unlink(missing_ok=True)
    print(f'Wrote {len(degrees)} frames to {output}')


if __name__ == '__main__':
    main()
