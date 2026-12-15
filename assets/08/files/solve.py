"""Rebuild all Case 09 submissions from the two supplied videos and local annotations."""
import argparse
from pathlib import Path
import warnings

import numpy as np

from reconstruction.arm import Arm, prepare
from reconstruction.arm_obs import structure
from reconstruction.common import frames
from reconstruction.detect import eye_detect
from reconstruction.ext_detect import external_features
from reconstruction.eye_fit import associations
from reconstruction.motion import tracks
from reconstruction.oriented import oriented_fit
from reconstruction.output import outputs
from reconstruction.precision import precision
from reconstruction.rigid_fit import train_tracks
from reconstruction.scene import refine_scene
from reconstruction.trajectory import eye_smooth
from reconstruction.validation import exported_pose_check, needle_check


def report(checks, model, x, lens):
    eye_f, outside_f = checks['focals']
    eye, box = checks['eye_pixels'], checks['box_pixels']
    held, tip = checks['track_holdout_px'], checks['needle_px']
    size = model.decode(x)[-1] * 400
    return f"""# Case 09 双视频重建报告

外部视频解码得到 600 帧，末端视频得到 456 帧。两条关节轨迹共用一组空间轴线和一个零位安装变换。只有外部视频第 0 帧的七个角为零。坐标原点取红环中心在台面上的投影，蓝环位于正 X 方向 400 mm 处。

## 从画面得到的约束

- **工作台与相机位姿。** 在两段视频中辨认同一组圆环、齿轮轴心、安装螺钉、料盒孔、按钮与表盘数字。按颜色提取连通区域，从人工种子双向关联。联合优化静态三维点、两个焦距、外部相机固定外参和末端相机逐帧外参，再用位姿的二阶差分约束标记稀少帧。拟合焦距为外部 {outside_f:.1f} px、末端 {eye_f:.1f} px。
- **关节与安装关系。** 从基座与桌面接触的圆弧确定 J1 轴的位置。用转盘顶面金色小标记恢复 J1 转动。用 J2 至 J7 外壳的金色圆弧初始化轴线，再按刚体连杆分配跨帧纹理点轨迹，联合拟合七轴模型和关键帧关节角。用金色条带的局部颜色峰值细化圆弧，用相机箱体角点、橙色面、青绿色标记和镜片中心约束末端坐标系。拟合箱体三边约为 {2*size[0]:.1f}、{2*size[1]:.1f}、{2*size[2]:.1f} mm，镜片比箱体前表面伸出约 {400*lens:.1f} mm。
- **逐帧角度。** 外部轨迹以关键帧插值起步，再对每个解码帧用纹理点投影、金色圆弧及相邻帧运动约束修正。导出前把全部轴转到世界系，按零位最大绝对分量取正，同时调整角度符号。

## 连续逆解

末端视频的首帧独立求解。从零位及固定随机种子的 47 组扰动出发，用阻尼雅可比逆迭代拟合位置和朝向，保留不同的可行首帧解。对每个候选分支，以上一帧角度为下一帧初值，把弱关节姿态偏好投影到雅可比零空间中。整段按位姿残差、角度大小与最大步长选解，不按帧折回到 ±180°。选出的轨迹中，单关节相邻两帧的最大变化为 {checks['q_step_deg']:.2f}°。

## 画面验证

| 检查量 | 样本 | 中位误差 | 95% 分位误差 |
|---|---:|---:|---:|
| 末端视角静态标记重投影 | {checks['eye_obs_n']} 次二维观测 | {eye[0]:.2f} px | {eye[2]:.2f} px |
| 外部视角箱体角点与镜片标注重投影 | 可辨认的标注 | {box[0]:.2f} px | {box[2]:.2f} px |
| 外部视角纹理点在中间帧的投影 | {checks['track_holdout_n']} 次二维观测 | {held[0]:.2f} px | {held[2]:.2f} px |
| 压力表指针尖端的独立重投影 | {checks['needle_test']} 个留出帧 | {tip[0]:.2f} px | {tip[2]:.2f} px |

外部纹理检查按轨迹编号模 11 留出一组。这些点只用关键帧估计三维位置，中间帧的像素不参与逐帧关节角修正。压力表指针尖端从未参与相机位姿拟合。固定所有相机位姿后，用 {checks['needle_train']} 帧三角化尖端，投影到其余 {checks['needle_test']} 帧，与红色指针的实测末端比较。

从四份提交文件读回数值，按题给齐次矩阵连乘公式复算全部末端帧，最大位置差为 {checks['export_mm']:.2e} mm，最大朝向差为 {checks['export_deg']:.2e}°。这项检查验证模型、角度和位姿文件之间的数值一致性。

## 假设、标注与误差来源

采用方形像素、主点居中、零畸变的针孔模型。将红蓝环中心视为同处台面，将同一平板上的螺钉中心约束到同一高度。假设 J1 竖直、各金色环与对应转轴同轴、箱体各面正交。背景柜体边线给出竖直消失点的大致位置（像素约 640、5900），以及外部焦距约 2400 px 的初值与弱先验。首帧参照边包括柜门从 (913, 1) 到 (908, 149) 的竖边、柜底从 (732, 132) 到 (899, 152) 的横边，以及左柜从 (2, 484) 到 (288, 316) 的底边，各点均为原图像素。金环半径、轴间距离、箱体尺寸和工作台物件高度均从拟合得到或细化。

手工读点、画面编号和坐标换算保存在 `reconstruction/annotations.py` 和 `reconstruction/arm_marks.py`。前者列出静态标记、颜色类别和粗略高度初值。后者给出关节圆带区域、外壳朝向初值、箱体及玻璃读点。`reconstruction/arm.py` 中的像素半径和轴心种子来自外部首帧轮廓。外壳互相遮挡时，轴线深度和镜片沿光轴的偏移更多依赖其他帧。表中像素误差检验画面一致性。真实机械臂上的毫米、角度误差需要独立真值才能测量。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('external', type=Path)
    parser.add_argument('eye', type=Path)
    args = parser.parse_args()
    # Check numerical validity on the exported arrays and native rotation matrices.
    warnings.filterwarnings('ignore', message=r'.* encountered in matmul', category=RuntimeWarning)
    print('正在估计台面标记和两台相机的参数。', flush=True)
    detections = eye_detect(args.eye)
    measured = associations(detections)
    scene, refined = refine_scene(detections, measured)
    scene, image_points = eye_smooth(scene, refined, measured)
    del detections
    print('正在拟合关节轴线、刚体纹理轨迹与相机机身。', flush=True)
    first_image, = frames(args.external, frame_limit=1)
    model = Arm(scene, first_image)
    observations = prepare(structure(external_features(args.external)))
    material_tracks = tracks(args.external)
    coarse = oriented_fit(model, observations)
    shared = train_tracks(model, observations, material_tracks, coarse)
    x, key_angles, keyframes, lens = precision(model, observations, material_tracks, shared, args.external)
    print('正在恢复逐帧角度并检查保留的画面观测。', flush=True)
    checks = outputs(scene, model, x, key_angles, keyframes, lens, observations, material_tracks, args.external, image_points)
    checks.update(needle_check(args.eye, scene))
    checks.update(exported_pose_check())
    for key in ('ik_pos_mm', 'ik_rot_deg', 'q_step_deg'):
        if not np.isfinite(checks[key]):
            raise ArithmeticError('导出验证中出现非有限值')
    Path('REPORT.md').write_text(report(checks, model, x, lens), encoding='utf-8')


if __name__ == '__main__':
    main()
