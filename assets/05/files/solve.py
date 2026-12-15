"""从两段同步视频估计七轴机械臂的关节角，输出当前目录下的 joint_angles.csv。

用法：python solve.py A.mp4 B.mp4。依赖 Python 3、NumPy、FFmpeg 和 ffprobe。

坐标、零位和符号约定
--------------------
世界坐标原点是肩部两轴的交点，+Z 竖直向上。基座水平参考系取第 0 帧的
J1 方位为零，+X 指向该零位下机械臂向前伸展的一侧，+Y = +Z × +X。
所有角均为右手正转。从关节正轴端朝轴心看，逆时针转动为正。

采用串联局部坐标系。每节先按上一节坐标平移，再绕其 X 轴扭转 alpha，
最后绕得到的局部 +Z 轴旋转本关节角。geometry() 给出完整几何。
七节的 alpha 依次为 0、−90、+90、+90、−90、+90、+90 度。
在全零构形中，各轴对应的世界正方向为：
    J1  +Z   基座回转，第 0 帧为零。
    J2  +Y   肩俯仰，零位上臂的扭转轴竖直，正角使它向 +X 倾斜。
    J3  +Z   上臂扭转，零位肘偏置沿上臂局部 +X。
    J4  −Y   肘屈伸，零位前臂与上臂的扭转轴同向，向前屈肘取负。
    J5  +Z   前臂扭转，零位腕俯仰轴与肘轴平行同向。
    J6  −Y   腕俯仰，零位腕滚转轴与前臂扭转轴反向。
    J7  −Z   腕滚转，沿腕部朝指尖方向。红指尖相对两指中点的径向方向
             与腕部参考 +X 成正 45° 时记作零。内部拟合的是该方向的实际
             方位角，写表时减 45°。夹爪开度不作为关节输出。

可辨识性：视频没有编码器读数。机械零偏和整周数依赖上述约定。肩部俯仰
接近零时，基座回转和上臂扭转在图像中的作用相似。显示牌、手指重叠和自遮挡会
削弱腕角约束。拟合同时利用两个相机，并在这些帧借用前后的运动连续性。
相机与几何参数来自这组视频的联合标定。运行时重新解码并拟合每帧。
"""
import argparse
import csv
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np


# The rig is fixed in this pair. These shared values were calibrated on the
# two videos using cabinet vanishing lines and joint fits across many poses.
# cam = azimuth, optical depth of shoulder, shoulder u/v, focal length, pitch.
CAMERAS = np.array([
    [-0.66201442, 2.22496921, 410.63146, 377.184174, 1591.522389, 0.4414292],
    [0.69902703, 2.20274703, 553.561632, 387.68547, 1607.496477, 0.36492644],
])

# 距离使用米。所有帧共用这组几何标定量。
SHAPE = SimpleNamespace(
    shoulder_plus=0.09605546,
    shoulder_minus=0.09718066,
    shoulder_cap_radius=0.04107403,
    shoulder_seam_offset=0.0021222,
    shoulder_radius=0.05261806,
    elbow_plus=0.09154429,
    elbow_minus=0.09085636,
    elbow_cap_radius=0.03026371,
    wrist_cap_z=-0.07277632,
    wrist_cap_radius=0.03175193,
    fingertip_z=0.18886419,
    finger_half_spacing=0.03141872,
    upper_seam_offset=0.11028408,
    upper_radius=0.05019057,
    forearm_seam_offset=0.20177464,
    forearm_radius=0.05153976,
    upper_length=0.31600942,
    elbow_offset=0.08564237,
    forearm_length=0.3145047,
    wrist_offset=0.08892924,
    wrist_seam_from_cap=0.11706271,
    wrist_radius=0.04279188,
    palm_half_length=0.07958897,
    palm_half_depth=0.01313186,
    palm_to_tips=0.03564916,
    mark_radius=0.05463994,
    mark_z_from_tips=-0.13735905,
    connector_radius=0.06153598,
    connector_z_from_tips=-0.1140565,
)


def rx(a):
    c, s = (np.cos(a), np.sin(a))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rz(a):
    c, s = (np.cos(a), np.sin(a))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def project(x, cam):
    az, depth, u, v, focal, pitch = cam
    c, s = (np.cos(az), np.sin(az))
    cp, sp = (np.cos(pitch), np.sin(pitch))
    horizontal = x[..., 0] * c + x[..., 1] * s
    w = depth - cp * horizontal - sp * x[..., 2]
    px = 479.5 + ((u - 479.5) * depth + focal * (-s * x[..., 0] + c * x[..., 1])) / w
    py = 359.5 + ((v - 359.5) * depth + focal * (sp * horizontal - cp * x[..., 2])) / w
    return np.stack([px, py], axis=-1)


def connected_components(mask, origin=(0, 0), stride=1, minimum=2):
    # Run-length connected components with a union-find over foreground spans.
    starts_y, starts_x = np.where(mask & ~np.pad(mask[:, :-1], ((0, 0), (1, 0))))
    _, ends_x = np.where(mask & ~np.pad(mask[:, 1:], ((0, 0), (0, 1))))
    count = len(starts_y)
    if count == 0:
        return []
    parent = list(range(count))
    prev = 0

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, (y, x0, x1) in enumerate(zip(starts_y, starts_x, ends_x)):
        while prev < i and (starts_y[prev] < y - 1 or (starts_y[prev] == y - 1 and ends_x[prev] < x0 - 1)):
            prev += 1
        j = prev
        while j < i and starts_y[j] == y - 1 and (starts_x[j] <= x1 + 1):
            parent[root(j)] = root(i)
            j += 1
    roots = np.array([root(i) for i in range(count)])
    lengths = ends_x - starts_x + 1
    mass = np.bincount(roots, weights=lengths)
    ids = np.nonzero(mass >= minimum)[0]
    xmean = np.bincount(roots, weights=lengths * (starts_x + ends_x) / 2)
    ymean = np.bincount(roots, weights=lengths * starts_y)
    out = []
    for k in ids:
        idx = roots == k
        xx = starts_x[idx]
        end = ends_x[idx]
        yy = starts_y[idx]
        box = [xx.min(), yy.min(), end.max(), yy.max()]
        out.append((origin[0] + stride * xmean[k] / mass[k], origin[1] + stride * ymean[k] / mass[k], stride * (box[2] - box[0] + 1), stride * (box[3] - box[1] + 1), mass[k] * stride ** 2))
    return out


def color_components(rgb, v):
    x0, x1 = (225, 845) if v == 0 else (105, 738)
    r, g, b = np.moveaxis(rgb[40:530:2, x0:x1:2, :].astype(np.int16), -1, 0)
    masks = [(r < 57) & (b - r >= 3) & (b - r < 27), (r - g > 23) & (r - b > 29) & (g - b < 33), (g - r > 24) & (b - r > 14) & (g - b < 23)]
    result = []
    for k, mask in enumerate(masks):
        if k:
            mask[:(170 - 40) // 2] = False
        blobs = connected_components(mask, (x0, 40), 2, minimum=2 if k else 19)
        if k:
            blobs = [b for b in blobs if 4 <= b[2] <= 23 and 4 <= b[3] <= 25]
        else:
            blobs = [b for b in blobs if 30 <= b[2] <= 72 and 4 <= b[3] <= 51]
        result.append(np.array(blobs, float).reshape(-1, 5))
    return result


def decode_rgb(path):
    command = ['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0',
               '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    p = subprocess.Popen(command, stdout=subprocess.PIPE)
    try:
        while True:
            data = p.stdout.read(960 * 720 * 3)
            if not data:
                break
            yield np.frombuffer(data, np.uint8).reshape(720, 960, 3)
    finally:
        p.stdout.close()
        p.wait()
    if p.returncode:
        raise RuntimeError('Video decoding failed: ' + str(path))


ANGLES = np.arange(32) * 2 * np.pi / 32
CS = np.cos(ANGLES)[:, None]
SN = np.sin(ANGLES)[:, None]


def geometry(q, g):
    # P_k = P_(k-1) + R_(k-1) [a, d, 0]; U_k = R_(k-1) Rx(alpha).
    # The kth axis is column 3 of U_k. Then R_k = U_k Rz(q_k).
    # Ring order: two shoulder ends, shoulder seam, two elbow ends, wrist disk,
    # upper-arm seam, forearm seam, and the seam near the base of the wrist.
    p = np.zeros(3)
    R = np.eye(3)
    origins = []
    axes = []
    rings = []
    centres = []
    rim_axes = []

    def ring(c, U, r, sign=1):
        rings.append(c + r * (CS * U[:, 0] + SN * U[:, 1]))
        centres.append(c)
        rim_axes.append(sign * U[:, 2])
    x_offsets = [0, 0, 0, g.elbow_offset, -g.elbow_offset, 0, g.wrist_offset]
    y_offsets = [0, 0, -g.upper_length, 0, g.forearm_length, 0, 0]
    quarter_turns = [0, -1, 1, 1, -1, 1, 1]
    for k, (a, d, alpha) in enumerate(zip(x_offsets, y_offsets, quarter_turns)):
        p = p + a * R[:, 0] + d * R[:, 1]
        U = R @ rx(alpha * np.pi / 2)
        axis = U[:, 2]
        origins.append(p)
        axes.append(axis)
        if k == 1:
            ring(p + axis * g.shoulder_plus, U, g.shoulder_cap_radius)
            ring(p - axis * g.shoulder_minus, U, g.shoulder_cap_radius, -1)
            ring(p + axis * g.shoulder_seam_offset, U, g.shoulder_radius)
        if k == 2:
            upper = (p - axis * g.upper_seam_offset, U, g.upper_radius)
        if k == 3:
            ring(p + axis * g.elbow_plus, U, g.elbow_cap_radius)
            ring(p - axis * g.elbow_minus, U, g.elbow_cap_radius, -1)
        if k == 4:
            fore = (p - axis * g.forearm_seam_offset, U, g.forearm_radius)
        if k == 6:
            ring(p + axis * g.wrist_cap_z, U, g.wrist_cap_radius, -1)
        R = U @ rz(q[k])
    ring(*upper)
    ring(*fore)
    ring(centres[5] + U[:, 2] * g.wrist_seam_from_cap, U, g.wrist_radius)
    tips = p + R[:, 2] * g.fingertip_z + np.array([1.0, -1.0])[:, None] * R[:, 0] * g.finger_half_spacing
    return (np.array(rings), np.array(centres), np.array(rim_axes), tips, np.array(origins), np.array(axes))


def camera_center(cam):
    az, depth, u, v, f, pitch = cam
    c, s = (np.cos(az), np.sin(az))
    cp, sp = (np.cos(pitch), np.sin(pitch))
    return -depth * ((u - 479.5) / f * np.array([-s, c, 0]) + (v - 359.5) / f * np.array([sp * c, sp * s, -cp]) + np.array([-cp * c, -cp * s, -sp]))


def bilinear_sample(im, uv):
    x = np.clip(uv[..., 0] - 95, 0.0, im.shape[1] - 1.001)
    y = np.clip(uv[..., 1] - 30, 0.0, im.shape[0] - 1.001)
    i = x.astype(int)
    j = y.astype(int)
    x = x - i
    y = y - j
    return (1 - y) * ((1 - x) * im[j, i] + x * im[j, i + 1]) + y * ((1 - x) * im[j + 1, i] + x * im[j + 1, i + 1])


def nearest_point(options, pred, radius):
    if len(options):
        dist = np.linalg.norm(options[:, :2] - pred, axis=1)
        i = dist.argmin()
        if dist[i] < radius:
            return options[i, :2]


def match_projected_features(q, g, cams, ims, cands, search=5):
    rings, centres, axes, tips, _, _ = geometry(q, g)
    found = []
    shifts = np.arange(-search, search + 0.1, 1.0)
    for v, (cam, im, blobs) in enumerate(zip(cams, ims, cands)):
        uv = project(rings, cam)
        pc = project(centres, cam)
        tangent = np.roll(uv, -1, axis=1) - np.roll(uv, 1, axis=1)
        normal = tangent[..., ::-1].copy()
        normal[..., 1] *= -1
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-08)
        normal *= np.where(np.sum(normal * (uv - pc[:, None, :]), axis=-1, keepdims=True) > 0, 1.0, -1.0)
        rays = camera_center(cam) - centres
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        facing = np.sum(axes * rays, axis=1)
        radial = rings - centres[:, None, :]
        radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
        frontal = np.sum(radial * rays[:, None, :], axis=-1)
        # Image evidence along normals. Interface seams are dark valleys while
        # an elbow insert is bright and the wrist disk is dark on its inner side.
        probes = uv[:, :, None, :] + normal[:, :, None, :] * np.arange(-search - 3, search + 4)[None, None, :, None]
        intens = bilinear_sample(im, probes)
        inside = intens[:, :, :-6]
        outside = intens[:, :, 6:]
        mid = intens[:, :, 3:-3]
        diff = inside - outside
        seams = [2, 6, 7, 8]
        score = np.abs(diff)
        score[seams] = np.minimum(inside[seams] - mid[seams], outside[seams] - mid[seams]) * 2.0
        score[3:5] = diff[3:5]
        score[5] = -diff[5]
        # Positions of gradual transitions are better localized with a shorter filter.
        fine = intens[:, :, 2:-4] - intens[:, :, 4:-2]
        score[:2] = 0.6 * score[:2] + 0.8 * np.abs(fine[:2])
        score[3:5] = 0.6 * score[3:5] + 0.8 * fine[3:5]
        score[5] = 0.6 * score[5] - 0.8 * fine[5]
        score[3:5] -= np.maximum(0, outside[3:5] - 88) * 1.7
        score[5] -= np.maximum(0, inside[5] - 74) * 2
        gain = np.array([18, 18, 4, 30, 30, 36, 4, 4, 4])[:, None, None]
        ranked = np.minimum(score / gain, 2.5) - 0.65 * (shifts / max(search, 1)) ** 2
        best = ranked.argmax(axis=-1)
        idx = best[..., None]
        strength = np.take_along_axis(score, idx, axis=-1)[..., 0] / gain[:, :, 0]
        a = np.take_along_axis(ranked, np.maximum(0, idx - 1), axis=-1)[..., 0]
        b = np.take_along_axis(ranked, idx, axis=-1)[..., 0]
        c = np.take_along_axis(ranked, np.minimum(len(shifts) - 1, idx + 1), axis=-1)[..., 0]
        sub = np.clip(0.5 * (c - a) / np.maximum(2 * b - a - c, 0.0001), -0.5, 0.5)
        delta = shifts[best] + sub
        valid = (strength > 0.3) & (np.abs(delta) < search + 0.1)
        for k in [0, 1, 3, 4]:
            valid[k] &= facing[k] > 0.08
            # At grazing incidence the cap's convex tip extends past the
            # projected rim. The arc next to the surrounding housing stays sharp.
            if facing[k] < 0.65:
                valid[k] &= frontal[k] > -0.15
        valid[5] &= facing[5] > 0.065
        valid[seams] &= frontal[seams] > 0.18
        for k in range(len(rings)):
            if v == 0:
                valid[k] &= ~((uv[k, :, 0] > 647) & (uv[k, :, 0] < 853) & (uv[k, :, 1] > 165) & (uv[k, :, 1] < 410))
            else:
                valid[k] &= ~((uv[k, :, 0] > 103) & (uv[k, :, 0] < 309) & (uv[k, :, 1] > 160) & (uv[k, :, 1] < 405))
        weight = np.minimum(1.0, strength) * np.array([0.6, 0.6, 0.85, 1.3, 1.3, 1.2, 0.8, 0.8, 1.15])[:, None]
        # Save rim index, angular sample, measured displacement and unit normal.
        k, h = np.nonzero(valid)
        found.append((v, k, h, uv[k, h] + delta[k, h, None] * normal[k, h], normal[k, h], weight[k, h]))
        tipuv = project(tips, cam)
        ptidx = []
        ptxy = []
        ptw = []
        for i, pred in enumerate(tipuv):
            hit = nearest_point(blobs[i + 1], pred, max(30, 3 * search))
            if hit is not None:
                ptidx.append(i)
                ptxy.append(hit)
                ptw.append(2.0)
        # An isolated, dark cap component provides a center even if half of its
        # boundary meets a cabinet edge. Reject fragmented or merged regions.
        if len(blobs[0]):
            extent = np.ptp(uv[5], axis=0)
            options = blobs[0]
            good = np.all(np.abs(options[:, 2:4] - extent) < np.maximum(6, extent * 0.23), axis=1)
            hit = nearest_point(options[good], pc[5], max(15, search * 2))
            if hit is not None:
                ptidx.append(2)
                ptxy.append(hit)
                ptw.append(1.8)
        found.append((v, np.array(ptidx, int), np.array(ptxy).reshape(-1, 2), np.array(ptw)))
    return found


def finger_measurements(q, g, cams, cands):
    _, _, _, tips, _, _ = geometry(q, g)
    center = tips.mean(axis=0)
    observations = []
    for v, (c, blobs) in enumerate(zip(cams, cands)):
        p = project(center, c)
        obs = [nearest_point(b, p, 72.0) for b in blobs[1:]]
        for k, hit in enumerate(obs):
            if hit is not None:
                observations.append((v, k, hit))
    return observations


def reestimate_roll(qs, g, cams, cands, images=None, marks=None):
    # Search the full circle so a fingertip reappearing behind a sign can recover
    # its original identity. A two-color vector cancels any midpoint localization bias.
    ang = np.arange(-180.0, 180.0, 2.0) * np.pi / 180
    cost = np.zeros((len(qs), len(ang)))
    for t, q in enumerate(qs):
        obs = finger_measurements(q, g, cams, [b[t] for b in cands])
        z = q.copy()
        z[6] = 0
        r, c, n, tips, p, a = geometry(z, g)
        ctr = tips.mean(axis=0)
        ex = (tips[0] - ctr) / g.finger_half_spacing
        ey = np.cross(a[6], ex)
        direction = (np.cos(ang)[:, None] * ex + np.sin(ang)[:, None] * ey) * g.finger_half_spacing
        for v, cam in enumerate(cams):
            hits = {i: h for w, i, h in obs if w == v}
            pp = project(ctr + np.array([1, -1])[:, None, None] * direction, cam)
            if len(hits) == 2:
                err = pp[0] - pp[1] - (hits[0] - hits[1])
                cost[t] += np.minimum(np.sum(err ** 2, axis=1), 1200.0) * 0.6
            elif len(hits) == 1:
                i, h = next(iter(hits.items()))
                cost[t] += 0.6 * np.minimum(np.sum((pp[i] - h) ** 2, axis=1), 950.0)
        if images is not None:
            cost[t] += roll_appearance_cost(q, g, cams, [im[t] for im in images], marks[t], ang)
    # Circular Viterbi path. Backtracking permits observations on both sides of a gap.
    jumps = np.arange(-10, 11)
    V = cost[0].copy()
    back = np.zeros(cost.shape, dtype=np.int16)
    for t in range(1, len(qs)):
        scores = np.array([np.roll(V, j) + 0.8 * (2 * j) ** 2 for j in jumps])
        idx = np.argmin(scores, axis=0)
        V = cost[t] + scores[idx, np.arange(len(ang))]
        back[t] = jumps[idx]
    best = int(np.argmin(V))
    seq = []
    for t in range(len(qs) - 1, -1, -1):
        seq.append(ang[best])
        best = (best - back[t, best]) % len(ang)
    qs[:, 6] = np.unwrap(seq[::-1])
    return qs


def measure_disk(im, shape, view, wrist=True):
    # Local ellipse fit independent of the predicted center. Sampling on both
    # sides of the outline tolerates printed markings in the interior of a disk.
    center = shape.mean(axis=0)
    offset = shape - center
    if np.ptp(shape[:, 1]) < 5 or np.ptp(shape[:, 0]) < 6:
        return None

    def visible(uv):
        x, y = (uv[..., 0], uv[..., 1])
        if view == 0:
            return ~((x > 647) & (x < 854) & (y > 164) & (y < 411))
        return ~((x > 102) & (x < 309) & (y > 160) & (y < 405))

    def evaluate(cen, off):
        inner = cen[:, None, :] + off * 0.87
        outer = cen[:, None, :] + off * 1.14
        ii = bilinear_sample(im, inner)
        oo = bilinear_sample(im, outer)
        v = visible(inner) & visible(outer)
        if wrist:
            s = np.clip((oo - ii) / 48.0, -0.9, 1.5) - np.clip((ii - 57) / 38.0, 0, 1.4)
        else:
            s = np.clip((ii - oo) / 53.0, -0.9, 1.5) - np.clip((oo - 74) / 38.0, 0, 1.4)
        n = v.sum(axis=1)
        return (s * v).sum(axis=1) / np.maximum(1, n) - np.where(n < 20, 2.0, 0.0)
    ix, iy = np.meshgrid(np.arange(-15, 16, 3), np.arange(-12, 13, 3))
    shift = np.stack([ix.ravel(), iy.ravel()], axis=1)
    cen = center + shift
    trials = []
    for scale in [0.94, 1.05, 1.16]:
        values = evaluate(cen, offset * scale) - 0.00048 * np.sum(shift ** 2, axis=1)
        best = values.argmax()
        trials.append((values[best], best, scale))
    score, best, scale = max(trials)
    if score < 0.4:
        return None
    offset = offset * scale
    cen = cen[best]
    xy = offset + cen
    init = xy.copy()
    for t in range(5):
        tan = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
        normal = tan[:, ::-1].copy()
        normal[:, 1] *= -1
        normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 0.0001)
        normal *= np.where(np.sum(normal * (xy - xy.mean(axis=0)), axis=1) > 0, 1.0, -1.0)[:, None]
        rr = np.arange(-7, 8)
        intens = bilinear_sample(im, xy[:, None, :] + normal[:, None, :] * rr[None, :, None])
        sign = 1 if wrist else -1
        grad = sign * (0.65 * (intens[:, 5:-1] - intens[:, 1:-5]) + 0.65 * (intens[:, 4:-2] - intens[:, 2:-4]))
        ctr = np.arange(-4, 5)
        grad -= np.maximum(0.0, (intens[:, 1:-5] if wrist else intens[:, 5:-1]) - (60 if wrist else 79)) * 0.9
        k = np.argmax(grad - 1.0 * np.abs(ctr), axis=1)
        strength = grad[np.arange(len(k)), k]
        good = (strength > 14) & visible(xy - 3 * normal) & visible(xy + 3 * normal)
        if sum(good) < 13:
            return None
        l = grad[np.arange(len(k)), np.maximum(k - 1, 0)]
        m = grad[np.arange(len(k)), k]
        r = grad[np.arange(len(k)), np.minimum(k + 1, len(ctr) - 1)]
        delta = ctr[k] + np.clip(0.5 * (r - l) / np.maximum(0.01, 2 * m - l - r), -0.5, 0.5)
        basis = np.column_stack([np.ones(len(xy)), CS[:, 0], SN[:, 0]])
        jac = (basis[:, :, None] * normal[:, None, :]).reshape(-1, 6)
        w = good * np.minimum(1.0, strength / 35.0)
        A = jac * w[:, None]
        b = delta * w
        sol = np.linalg.solve(np.einsum('ni,nj->ij', A, A) + np.diag([0.3, 0.3, 1.5, 1.5, 1.5, 1.5]), np.einsum('ni,n->i', A, b))
        xy += basis @ sol.reshape(3, 2)
    if np.max(np.linalg.norm(xy - init, axis=1)) > 11:
        return None
    # Only the visible part of the fitted outline contributes to the residual.
    return (xy, good, min(1.0, score))


def append_landmarks(found, detections, observations):
    for (v, k, (xy, good, quality)) in detections:
        tangent = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
        normal = tangent[:, ::-1].copy()
        normal[:, 1] *= -1
        normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 0.001)
        idx = np.nonzero(good)[0]
        found.append((v, np.full(len(idx), k, int), idx, xy[idx], normal[idx], np.full(len(idx), 2.1 * quality)))
    for v in range(2):
        data = [(k, h) for w, k, h in observations if w == v]
        if data:
            found.append((v, np.array([k for k, h in data]), np.stack([h for k, h in data]), np.full(len(data), 3.8)))


def grip_features(tips, axis, g):
    center = tips.mean(axis=0)
    ex = (tips[0] - tips[1]) / (2 * g.finger_half_spacing)
    ey = np.cross(axis, ex)
    # Centers of the small black marking and the raised connector on the two
    # sides of the gripper give fixed roll cues even as the fingers move.
    fixed = np.stack([center + ex * g.mark_radius + axis * g.mark_z_from_tips, center - ex * g.connector_radius + axis * g.connector_z_from_tips])
    bottom = center - axis * g.palm_to_tips
    half = [ex * g.palm_half_length, ey * g.palm_half_depth]
    par = np.linspace(-0.8, 0.8, 11)[:, None]
    edges = np.stack([bottom + sign * half[1 - k] + par * half[k] for k in range(2) for sign in [-1, 1]])
    return (fixed, edges, ex, ey)


def on_screen(uv, v):
    x, y = (uv[..., 0], uv[..., 1])
    l, r, top, bot = (647, 854, 164, 411) if v == 0 else (102, 309, 160, 405)
    return (x > 99) & (x < 871) & (y > 34) & (y < 595) & ~((x > l) & (x < r) & (y > top) & (y < bot))


def grip_candidates(im, center):
    x, y = np.rint(center - [95, 30]).astype(int)
    l = max(x - 115, 0)
    t = max(y - 85, 0)
    r = min(x + 115, im.shape[1])
    b = min(y + 85, im.shape[0])
    if r <= l or b <= t:
        return np.empty((0, 5))
    blobs = connected_components(im[t:b, l:r] < 54, (l + 95, t + 30), minimum=12)
    return np.array([s for s in blobs if 3 <= s[2] <= 53 and 2 <= s[3] <= 51 and (12 <= s[4] <= 1000)], float).reshape(-1, 5)


def grip_matches(q, g, cams, imgs, marks, reach=18):
    _, _, _, tips, ori, axes = geometry(q, g)
    axis = axes[6]
    fixed, edges, ex, ey = grip_features(tips, axis, g)
    out = []
    for v, (cam, im, blobs) in enumerate(zip(cams, imgs, marks)):
        view = camera_center(cam) - tips.mean(axis=0)
        view /= np.linalg.norm(view)
        facing = view @ ex
        pp = project(fixed, cam)
        ids = []
        hits = []
        weights = []
        for i, p in enumerate(pp):
            if not on_screen(p, v) or not len(blobs):
                continue
            if i == 0:
                if facing < 0.42:
                    continue
                b = blobs[(blobs[:, 2] >= 7) & (blobs[:, 2] <= 23) & (blobs[:, 3] <= 15) & (blobs[:, 4] < 151)]
            else:
                if facing > 0.27:
                    continue
                b = blobs[(blobs[:, 4] > 99) & (np.maximum(blobs[:, 2], blobs[:, 3]) >= 18)]
            hit = nearest_point(b, p, reach if i == 0 else min(12, reach))
            if hit is not None:
                ids.append(3 + i)
                hits.append(hit)
                weights.append(3.0 if i == 0 else 1.1)
        if ids:
            out.append((v, np.array(ids), np.stack(hits), np.array(weights)))
        for j, k in enumerate([int(view @ ey > 0), 2 + int(facing > 0)]):
            uv = project(edges[k], cam)
            tan = uv[-1] - uv[0]
            stretch = np.linalg.norm(tan)
            if stretch < 14:
                continue
            n = np.array([-tan[1], tan[0]]) / stretch
            pc = edges[k].mean(axis=0)
            if n @ (project(pc + 0.02 * axis, cam) - project(pc, cam)) < 0:
                n = -n
            sh = np.arange(-8, 9)
            scan = bilinear_sample(im, uv[:, None, :] + n * sh[None, :, None])
            score = scan[:, :-4] - scan[:, 4:]
            score = 0.65 * score + 0.55 * (scan[:, 1:-3] - scan[:, 3:-1])
            ds = sh[2:-2]
            kbest = np.argmax(np.minimum(score, 95) - 2.4 * np.abs(ds), axis=1)
            val = score[np.arange(len(uv)), kbest]
            delta = ds[kbest]
            ok = (val > 18) & on_screen(uv, v) & (np.abs(delta) < 6)
            idx = np.where(ok)[0]
            out.append((v, k, idx, uv[idx] + n * delta[idx, None], np.broadcast_to(n, (len(idx), 2)), np.full(len(idx), 0.85), 'edge'))
    return out


def pose_system(q, g, cams, found):
    """累积双目重投影残差。旋转雅可比为关节轴与点相对该轴位移的叉积。"""
    rings, c, _, tips, orig, axes = geometry(q, g)
    fixed, edges, *_ = grip_features(tips, axes[6], g)
    landmarks = np.vstack([tips, c[5], fixed])
    links = np.array([1, 1, 1, 3, 3, 6, 2, 4, 6])
    H = np.zeros((7, 7))
    grad = np.zeros(7)
    for v, cam in enumerate(cams):
        parts = []
        for item in found:
            if item[0] != v:
                continue
            if len(item) == 6:
                _, k, h, target, n, w = item
                P = rings[k, h]
                L = links[k]
                tol = np.full(len(L), 3.5)
            elif len(item) == 7:
                _, k, h, target, n, w, _ = item
                P = edges[k, h]
                L = np.full(len(h), 7)
                tol = np.full(len(h), 3.0)
            else:
                _, k, target, w = item
                P = np.repeat(landmarks[k], 2, axis=0)
                L = np.repeat(np.where(k == 2, 6, 7), 2)
                n = np.tile(np.eye(2), (len(k), 1))
                target = np.repeat(target, 2, axis=0)
                w = np.repeat(w, 2)
                tol = np.repeat(np.where(k < 2, 8.0, 4.0), 2)
            parts.append((P, L, target, n, w, tol))
        P, L, target, n, w, tol = map(np.concatenate, zip(*parts))
        uv = project(P, cam)
        az, dep, u, vv, f, pitch = cam
        co, si = (np.cos(az), np.sin(az))
        cp, sp = (np.cos(pitch), np.sin(pitch))
        fw = np.array([-cp * co, -cp * si, -sp])
        xy = np.array([[-si, co, 0.0], [sp * co, sp * si, -cp]])
        z = dep + P @ fw
        projgrad = (f * (n @ xy) - (n * (uv - [479.5, 359.5])).sum(axis=1)[:, None] * fw) / z[:, None]
        motion = np.cross(axes[None, :, :], P[:, None, :] - orig[None, :, :])
        J = np.einsum('nkj,nj->nk', motion, projgrad) * (np.arange(7) < L[:, None])
        err = np.sum((uv - target) * n, axis=-1)
        robust = w / np.sqrt(1.0 + (err / tol) ** 2)
        J *= robust[:, None]
        H += np.einsum('ni,nj->ij', J, J)
        grad += np.einsum('ni,n->i', J, err * robust)
    return (H, grad)


def roll_appearance_cost(q, g, cams, imgs, marks, ang):
    z = q.copy()
    z[6] = 0.0
    _, _, _, tips, ori, axes = geometry(z, g)
    axis = axes[6]
    center = tips.mean(axis=0)
    X = (tips[0] - tips[1]) / (2 * g.finger_half_spacing)
    Y = np.cross(axis, X)
    ex = np.cos(ang[:, None]) * X + np.sin(ang[:, None]) * Y
    ey = np.cross(axis, ex)
    bottom = center - axis * g.palm_to_tips
    cost = np.zeros(len(ang))
    pars = np.linspace(-0.74, 0.74, 9)[None, :, None]
    for v, (cam, im, blobs) in enumerate(zip(cams, imgs, marks)):
        view = camera_center(cam) - center
        view /= np.linalg.norm(view)
        face = ex @ view
        for i, position in enumerate([center + ex * g.mark_radius + axis * g.mark_z_from_tips, center - ex * g.connector_radius + axis * g.connector_z_from_tips]):
            if not len(blobs):
                continue
            if i == 0:
                b = blobs[(blobs[:, 2] >= 7) & (blobs[:, 2] <= 23) & (blobs[:, 3] <= 15) & (blobs[:, 4] < 151)]
                valid = face > 0.38
            else:
                b = blobs[(blobs[:, 4] > 99) & (np.maximum(blobs[:, 2], blobs[:, 3]) >= 18)]
                valid = face < 0.27
            if not len(b):
                continue
            pix = project(position, cam)
            d2 = np.min(np.sum((pix[:, None, :] - b[None, :, :2]) ** 2, axis=-1), axis=1)
            cost -= (170 if i == 0 else 50) * np.exp(-d2 / 65) * valid * on_screen(pix, v)
        half = [g.palm_half_length * ex, g.palm_half_depth * ey]
        for k in range(2):
            other = half[1 - k]
            base = bottom + np.sign(other @ view)[:, None] * other
            pts = base[:, None, :] + pars * half[k][:, None, :]
            uv = project(pts, cam)
            tan = uv[:, -1] - uv[:, 0]
            width = np.linalg.norm(tan, axis=1)
            n = tan[:, ::-1].copy()
            n[:, 0] *= -1
            n /= np.maximum(width[:, None], 1e-06)
            n *= np.where(np.sum(n * (project(base + 0.02 * axis, cam) - project(base, cam)), axis=1) > 0, 1, -1)[:, None]
            n = n[:, None, :]
            best = np.zeros(width.shape + (uv.shape[1],))
            for delta in [-4.0, 0.0, 4.0]:
                grad = bilinear_sample(im, uv + (delta - 2) * n) - bilinear_sample(im, uv + (delta + 2) * n)
                best = np.maximum(best, np.clip(grad / 52.0, 0, 1.5) - abs(delta) * 0.04)
            cost -= 50 * np.mean(best * on_screen(uv, v), axis=1) * (width > 12)
    return cost


def temporal_step(qs, systems):
    # Block pentadiagonal Gauss-Newton system for all frames, with a penalty
    # on angular acceleration. The endpoint rows have one-sided support.
    H = np.stack([s[0] for s in systems]) + np.eye(7) * 2.0
    b = -np.stack([s[1] for s in systems])
    N = len(qs)
    acc = np.array([1450, 1050, 1150, 1100, 680, 750, 370.0]) ** 2
    A = np.diag(acc)
    U = np.zeros((N - 1, 7, 7))
    V = np.broadcast_to(A, (N - 2, 7, 7)).copy()
    H[:-2] += A
    H[1:-1] += 4 * A
    H[2:] += A
    U[:-1] -= 2 * A
    U[1:] -= 2 * A
    ae = np.diff(qs, n=2, axis=0) * acc
    b[:-2] -= ae
    b[1:-1] += 2 * ae
    b[2:] -= ae
    # Block Cholesky elimination, followed by backward substitution.
    for t in range(N):
        factor = np.linalg.cholesky(H[t])
        H[t] = factor
        b[t] = np.linalg.solve(factor, b[t])
        if t + 1 < N:
            U[t] = np.linalg.solve(factor, U[t])
            H[t + 1] -= U[t].T @ U[t]
            b[t + 1] -= U[t].T @ b[t]
        if t + 2 < N:
            V[t] = np.linalg.solve(factor, V[t])
            H[t + 2] -= V[t].T @ V[t]
            U[t + 1] -= U[t].T @ V[t]
            b[t + 2] -= V[t].T @ b[t]
    for t in range(N - 1, -1, -1):
        if t + 1 < N:
            b[t] -= U[t] @ b[t + 1]
        if t + 2 < N:
            b[t] -= V[t] @ b[t + 2]
        b[t] = np.linalg.solve(H[t].T, b[t])
    return qs + np.clip(b, -0.18, 0.18)


def coarse_track(images, colors):
    """从首帧的粗略姿态开始，以关节端盖、接缝和手部标记逐帧跟踪。"""
    qs = []
    marks = []
    q = np.radians([0.0, -30.0, 5.0, -130.0, 5.0, 110.0, 70.0])
    vel = np.zeros(7)
    for t in range(len(images[0])):
        ims = [a[t] for a in images]
        blobs = [a[t] for a in colors]
        previous = q.copy()
        pred = q + vel
        q = pred.copy()
        _, _, _, tips, _, axes = geometry(q, SHAPE)
        p = tips.mean(axis=0) - 0.13 * axes[6]
        marks.append([grip_candidates(im, project(p, cam)) for im, cam in zip(ims, CAMERAS)])
        for k in range(6 if t == 0 else 3):
            found = match_projected_features(q, SHAPE, CAMERAS, ims, blobs, 8 if k == 0 else 5)
            found.extend(grip_matches(q, SHAPE, CAMERAS, ims, marks[t]))
            obs = finger_measurements(q, SHAPE, CAMERAS, blobs)
            append_landmarks(found, [], obs)
            H, gradient = pose_system(q, SHAPE, CAMERAS, found)
            precision = 22.0 ** 2
            step = np.linalg.solve(H + precision * np.eye(7), -gradient - precision * (q - pred))
            q += np.clip(step, -0.12, 0.12)
        vel = 0.55 * (q - previous) + 0.45 * vel
        qs.append(q.copy())
    return (np.array(qs), marks)


def measure_visible_disks(qs, images):
    all_disks = []
    for t, q in enumerate(qs):
        rings, centers, axes, *_ = geometry(q, SHAPE)
        frame = []
        for v, cam in enumerate(CAMERAS):
            ray = camera_center(cam) - centers
            ray /= np.linalg.norm(ray, axis=1)[:, None]
            for k in [3, 4, 5]:
                if axes[k] @ ray[k] < (0.37 if k < 5 else 0.06):
                    continue
                measurement = measure_disk(images[v][t], project(rings[k], cam), v, k == 5)
                if measurement is not None:
                    frame.append((v, k, measurement))
        all_disks.append(frame)
    return all_disks


def reconstruct(images, colors):
    """重测可见端盖的椭圆，然后同时修正两个视角下所有帧的七轴角。"""
    qs, marks = coarse_track(images, colors)
    for iteration in range(12):
        if iteration in (0, 5):
            disks = measure_visible_disks(qs, images)
            reestimate_roll(qs, SHAPE, CAMERAS, colors, images, marks)
        systems = []
        for t, q in enumerate(qs):
            ims = [a[t] for a in images]
            bs = [a[t] for a in colors]
            found = match_projected_features(q, SHAPE, CAMERAS, ims, bs, 5 if iteration < 3 else 4)
            found.extend(grip_matches(q, SHAPE, CAMERAS, ims, marks[t]))
            obs = finger_measurements(q, SHAPE, CAMERAS, bs)
            append_landmarks(found, disks[t], obs)
            systems.append(pose_system(q, SHAPE, CAMERAS, found))
        qs = temporal_step(qs, systems)
    return qs


def read_view(path, view):
    command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
               'stream=width,height', '-of', 'csv=p=0', str(path)]
    dims = subprocess.check_output(command, text=True).strip()
    if dims != '960,720':
        raise ValueError(f'{path} must have the calibrated frame size 960 by 720')
    frames = np.empty((600, 570, 780), dtype=np.uint8)
    color = []
    for t, rgb in enumerate(decode_rgb(path)):
        if t >= len(frames):
            raise ValueError(f'{path} has more than 600 frames')
        frames[t] = rgb[30:600, 95:875, 1]
        color.append(color_components(rgb, view))
    if len(color) != len(frames):
        raise ValueError(f'{path}: decoded {len(color)} of 600 frames')
    return (frames, color)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('camera_a', type=Path)
    parser.add_argument('camera_b', type=Path)
    args = parser.parse_args()
    images, colors = zip(*(read_view(path, v) for v, path in enumerate([args.camera_a, args.camera_b])))
    angle = np.degrees(reconstruct(images, colors))
    # J1 以首帧为零。J7 的零位采用腕部参考 +X 到红指尖径向正转 45° 的约定。
    angle[:, 0] -= angle[0, 0]
    angle[:, 6] -= 45.0
    if angle.shape != (600, 7) or not np.isfinite(angle).all():
        raise ValueError('Incomplete angle reconstruction')
    with Path('joint_angles.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['frame_index'] + [f'j{k}_deg' for k in range(1, 8)])
        for t, row in enumerate(angle):
            writer.writerow([t] + [f'{a:.4f}' for a in row])

if __name__ == '__main__':
    main()
