# 6.2 Astra 3D Grounding — Interactive Evaluation Showcase

> **Live Demo (GitHub Pages):** https://qaqdev.github.io/astra6p2_3d_grounding/
>
> - **中文版:** https://qaqdev.github.io/astra6p2_3d_grounding/?lang=zh
> - **English:** https://qaqdev.github.io/astra6p2_3d_grounding/?lang=en

Interactive bilingual (中文 / English) web showcase of **GPT-6.2 Astra** solving millimeter-level 3D robotic motion directly from raw video pixels via autonomous 2D grounding, semantic segmentation, and numerical optimization across **12 benchmark cases**.

## Highlights
- **01 · 3D Coverflow Grounding CoT**: Hardware-accelerated 3D gallery inspecting pixel-grid calibration, semantic masks, and reprojection checks (curated steps + all session frames, 4× Lightbox with wheel zoom & drag-to-pan).
- **02 · Raw Video ⇄ Live 3D Trajectory**: Frame-accurate HTML5 video synced with interactive 3D orbit plots, equal-scale 3-view orthogonal projections, joint curves, and MuJoCo contact forces.
- **03 · Curtain Wipe (`Raw Pixels ⇄ 3D Reprojection`)**: Interactive before/after slider with 1× / 1.5× / 2× zoom and independent 2D observation / 3D projection toggles.
- **04 · Ground Truth & Physics Evaluation**: Complete 12/12 GT verification scorecards, anti-mismatch cross-check matrices, GT-vs-Submission vector curves, and live 1200 Hz MuJoCo re-simulation audit for Case 09.

## Local Preview
```bash
python3 serve.py 8765
# Open http://localhost:8765/
```
