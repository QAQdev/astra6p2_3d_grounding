"""Reconstruct the blind-test deliverables using only the adjacent video."""
import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "代码"))
sys.dont_write_bytecode = True


def reconstruct(sensitivity_check):
    import numpy as np
    from measure import WORK, video, bowl_ellipses
    from bowl import refine as fit_bowl
    from rotation import rotation_tracks
    from landmarks import fixed_tracks
    from observations import measurements, disk_geometry
    from palm import refine_palms
    from bearings import ellipse
    from poses import get_bowl, hand_data
    from rim_views import refine_views
    from stereo import measured, refine, joint_refine
    from kinematics import armfit
    from deliver import finish

    np.seterr(all="ignore")
    frames = video()
    print("1/4  标定固定相机，跟踪碗沿和碗身环带", flush=True)
    ellipses = bowl_ellipses(frames)
    raw_bowl, _, _, _ = fit_bowl(frames, ellipses)
    bowl = get_bowl(frames, raw_bowl, ellipses)

    print("2/4  跟踪两臂的轴端、手掌和腕部视野", flush=True)
    for arm in range(2):
        rot, features, matches = rotation_tracks(frames, arm, 245.0)
        np.savez(WORK / f"rot{arm}.npz", D=rot, xy=features, m=matches)
    marked = measurements(frames, fixed_tracks(frames))
    disk = disk_geometry(frames, marked)
    palms = refine_palms(frames, marked)
    np.save(WORK / "logo.npy", ellipse(frames, palms))

    print("3/4  联合三视角估计工具位置和腕部相机位姿", flush=True)
    tips, dirs, rotations = hand_data(frames, palms, bowl)
    bowl, tips, rotations = refine_views(frames, bowl, tips, rotations, dirs, palms)
    initial = dict(bowl=bowl, tips=tips, R=rotations, dirs=dirs)
    lenses = measured(frames)
    prior = refine(frames, bowl, tips, rotations, lenses)
    tips, rotations = joint_refine(frames, initial, lenses, prior)
    scene = dict(bowl=bowl, tips=tips, R=rotations, dirs=dirs, lens=lenses)

    print("4/4  拟合两条七轴运动链并复算提交文件", flush=True)
    chains, solution = {}, {}
    for arm in range(2):
        chain, q, tip, geometry = armfit(arm, scene, palms, disk)
        chains[f"a{arm+1}"] = chain
        solution[f"q{arm}"] = q
        solution[f"t{arm}"] = tip
        solution[f"g{arm}"] = geometry
    finish(frames, scene, chains, solution)

    if sensitivity_check:
        for arm in range(2):
            for direction in (-1, 1):
                _, q, _, g = armfit(arm, scene, palms, disk, perturb=direction)
                lengths = np.hypot(g[[1, 3]], g[[2, 4]])
                q_delta = np.max(np.abs(q - solution[f"q{arm}"]), axis=0)
                print(f"arm {arm+1}, perturbation {direction:+d}, "
                      f"lengths {lengths.round(4)}, angle changes {q_delta.round(1)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity", action="store_true", help="repeat with perturbed geometry priors")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix=".重建-", dir=ROOT) as cache:
        os.environ["BOWL_RECON_TMP"] = cache
        reconstruct(args.sensitivity)

