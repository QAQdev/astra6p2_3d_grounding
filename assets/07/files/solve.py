"""Solve Case 08 from the two supplied videos and bundled image annotations."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import warnings

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / 'reconstruction'))
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
warnings.filterwarnings('ignore', message=r'.* encountered in matmul', category=RuntimeWarning)

import numpy as np
from vision import video_info, logrot
from scene import reconstruct_eye, project
from arm_image import extract_arm
from arm_detail import tool_features, seam_points, trace_seams, disk_evidence, recover_caps
from arm import fit_arm, kinematics, arm_measure
from inverse import model_from_home, inverse_trajectory
from validation import image_holdout, poe, verify

ANGLE_HEADER = 'frame_index,j1_deg,j2_deg,j3_deg,j4_deg,j5_deg,j6_deg,j7_deg'
POSE_HEADER = 'frame_index,x_mm,y_mm,z_mm,r00,r01,r02,r10,r11,r12,r20,r21,r22'

def write_csv(path, data, header):
    indices = np.arange(len(data))
    np.savetxt(path, np.column_stack([indices, data]), delimiter=',', header=header,
               comments='', fmt=['%d'] + ['%.10f'] * data.shape[1])

def read_csv(path, header, rows):
    with path.open() as stream:
        if stream.readline().strip() != header:
            raise ValueError(f'Unexpected header in {path.name}')
        data = np.loadtxt(stream, delimiter=',')
    if data.shape != (rows, len(header.split(','))) or not np.isfinite(data).all():
        raise ValueError(f'Invalid data in {path.name}')
    if not np.array_equal(data[:, 0], np.arange(rows)):
        raise ValueError(f'Frame indices do not match the video in {path.name}')
    return data[:, 1:]

def report_text(scene, holdout, reproj, joint_reproj, ik_err, max_step, model):
    count, med, p90 = holdout
    fx, fe = scene['F']
    xyz = np.array(model['home'])[:3, 3]
    return f'''# Case 08 · 七轴机械臂重建报告

两段运动独立编号。外部视频的 576 帧用于标定同一条运动链，末端视频的 432 帧用于恢复光心轨迹。外部第 0 帧的七个关节角均为零，估计的镜头前端中心为 **({xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}) mm**。

## 世界系与相机位姿

把红、蓝环中心分别固定在 (0, 0, 0) 和 (400, 0, 0) mm，台面朝上为 +Z。以两段视频都能辨认的齿轮中心、板角螺钉、电容和按钮等为同名点。稀疏人工读点给出初值，金字塔光流、局部亮度或颜色质心将点细化到原始分辨率。联合优化固定零件的三维位置、两台相机的焦距、外部相机位姿和末端关键帧位姿。环的椭圆形状、柜体消失线、同一水平面上的螺钉为标定提供额外约束。最后用每帧可见的零件细化相机位姿，对位移和旋转的二阶差分施加平滑约束。

采用主点居中、方形像素、无畸变的针孔模型。估计外部相机焦距为 {fx:.1f} px，末端相机焦距为 {fe:.1f} px。eye_pose.csv 中的位置是光心世界坐标，旋转是相机系到世界系，按行展开。

## 共享运动链与零位

外部画面中，肩、肘、腕的端盖中心和椭圆形状约束转轴位置与朝向。上臂、前臂和腕部的环形接缝提供轴向证据。相机橙色面、青绿色侧标、夹具黑槽和可辨认的镜头前缘约束腕部旋转及相机安装关系。拟合时区分了橙色大面和延伸到相邻面上的窄条。

用七转动关节的修正 DH 链作为结构假设，取相邻轴正交、J1 竖直、肩部若干轴相交，并对长度和偏置设置有限权重的先验。底部黑色圆盘与基座近似同轴。连杆尺寸、端盖半径、安装偏移和七条角度时间序列由重投影共同拟合。程序将拟合链转换为题目给定的空间轴乘积形式，并使每根零位轴绝对值最大的分量为正。模型的 home 同时包含从最后一个转轴到镜头前端的平移和旋转。

末端视频的逆解从外部零位附近开始逐帧求解。用上帧角度作初值，雅可比矩阵同时校正位置和姿态，在冗余自由度上优先选择靠近上帧和零位的姿态。整段逆解中，任一关节最大的相邻帧变化为 {max_step:.2f}°。

## 量化核对

| 核对项目 | 结果 |
|---|---|
| 未参与拟合的 IC 7 芯片封装中心 | 只用两段视频各自第 0 帧的观测三角化其固定位置。随后每四帧抽检一次，在芯片完整可测的 {count} 个末端视频帧上，预测与实测中心相差中位数 **{med:.2f} px**，第 90 百分位 **{p90:.2f} px**。 |
| 参与末端位姿拟合的场景点 | 使用最终平滑位姿，重投影误差中位数 {reproj[0]:.2f} px，第 90 百分位 {reproj[1]:.2f} px。 |
| 外部视频的肘部圆盖中心 | 最终运动链的投影与画面测量相差中位数 {joint_reproj[0]:.2f} px，第 90 百分位 {joint_reproj[1]:.2f} px。 |
| 导出文件的正运动学回代 | 读回 model.json 和关节角，用题面轴乘积重算全部 432 帧。与 eye_pose.csv 相比，最大位置差 {ik_err[0]:.2e} mm，最大旋转差 {ik_err[1]:.2e}°。这项检查衡量文件间的一致性。 |

## 精度边界

单一外部视角只能间接约束朝深度方向的轴线位置。端盖接近正视、腕部被夹具遮挡或镜头玻璃前缘难以辨认时，轴线深度和安装偏移更依赖结构与连续性假设。末端视频中可见固定件较少的帧更依赖邻帧。题面未提供编码器、相机内参或隐藏构型真值，因此无法从上述像素残差直接推得真实机械臂的毫米或角度误差。
'''

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('external', type=Path)
    parser.add_argument('eye', type=Path)
    args = parser.parse_args()
    external, eye = args.external.resolve(), args.eye.resolve()
    if video_info(external) != (1280, 960, 576) or video_info(eye) != (960, 720, 432):
        parser.error('The bundled pixel annotations refer to the two supplied Case 08 videos.')
    output = Path.cwd()
    with tempfile.TemporaryDirectory(dir=output, prefix='.case08-') as temp:
        work = Path(temp)
        print('Calibrating the shared scene and moving camera', flush=True)
        scene = reconstruct_eye(eye, work)
        print('Measuring arm contours and tool features', flush=True)
        observed = extract_arm(external, work)
        tool = tool_features(external, work, len(observed))
        seams = seam_points(external, len(observed))
        disk, base = disk_evidence(external, observed, scene)
        q, geom = fit_arm(observed, scene, tool, seams, disk, base)
        seams = trace_seams(external, q, geom, scene, seams)
        q, geom = fit_arm(observed, scene, tool, seams, disk, base, resume=(q, geom))
        measured = recover_caps(external, observed, q, geom, scene)
        q, geom = fit_arm(measured, scene, tool, seams, disk, base, resume=(q, geom), only_angles=True)
        model, sign = model_from_home(q[0], geom)
        centers = scene['C'][1:]
        rotations = scene['R'][1:].transpose(0, 2, 1)
        q_eye = inverse_trajectory(centers, rotations, q[0], geom)
        q_external_deg = np.degrees((q-q[0])*sign)
        q_eye_deg = np.degrees((q_eye-q[0])*sign)
        (work/'model.json').write_text(json.dumps(model, indent=2, allow_nan=False)+'\n')
        write_csv(work/'external.csv', q_external_deg, ANGLE_HEADER)
        write_csv(work/'joint_angles.csv', q_eye_deg, ANGLE_HEADER)
        write_csv(work/'eye_pose.csv', np.c_[100*centers, rotations.reshape(-1, 9)], POSE_HEADER)
        # Read the serialized outputs through the public format before publishing.
        model = json.loads((work/'model.json').read_text())
        ext = read_csv(work/'external.csv', ANGLE_HEADER, 576)
        joints = read_csv(work/'joint_angles.csv', ANGLE_HEADER, 432)
        poses = read_csv(work/'eye_pose.csv', POSE_HEADER, 432)
        mismatch = verify(model, ext, joints, poses[:, :3], poses[:, 3:].reshape(-1, 3, 3))
        pos, ori = poe(model, ext)
        _, _, _, lens, camera = kinematics(q, geom)
        if not np.allclose(pos, 100*lens, atol=1e-5) or not np.allclose(ori, camera, atol=1e-8):
            raise ValueError('External joint trajectory failed the axis-convention check')
        holdout = image_holdout(external, eye, scene)
        rows = scene['obs'][scene['obs'][:, 0]>0]
        ids = rows[:, :2].astype(int).T
        projected = project(scene['P'], scene['R'], scene['C'], scene['F'], *ids)
        reproj = np.percentile(np.linalg.norm(projected-rows[:, 2:4], axis=1), [50, 90])
        predicted = arm_measure(q, geom, scene['R'][0], scene['C'][0], scene['F'][0])
        residual = np.linalg.norm(predicted[:, 5:7]-measured[:, 1, :2], axis=1)
        joint_reproj = np.nanpercentile(residual, [50, 90])
        report = report_text(scene, holdout, reproj, joint_reproj, mismatch,
                             np.max(abs(np.diff(joints, axis=0))), model)
        (work/'report.md').write_text(report, encoding='utf-8')
        for name in ['model.json','external.csv','joint_angles.csv','eye_pose.csv','report.md']:
            (work/name).replace(output/name)
    print('Verified 576 external frames and 432 eye-camera frames.')
    print(f'Independent image check: {holdout[0]} frames, median {holdout[1]:.2f} px.')

if __name__ == '__main__':
    main()
