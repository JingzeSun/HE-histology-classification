"""One command to rebuild every report figure from committed result files.

    python scripts/make_all_figures.py

No ``Data/`` and no model checkpoints are required: each figure is
regenerated purely from the result files committed under ``results/`` (and
``pca/features/`` for the PCA panel). This is the "click of a button"
reproduction path for the report's figures and tables — only the figures
that recompute from raw images/weights (Fig 3 PCA, Appendix E Score-CAM)
are left as their committed PNGs and documented separately below.

Each step is run in its own subprocess; a failure is reported but does not
abort the remaining steps. The committed source figure is also mirrored
into ``latex_template/figures/`` under its Overleaf filename so the LaTeX
build picks it up without a manual copy.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LATEX_FIGS = ROOT / "latex_template" / "figures"

# (figure id, description, command, source png, overleaf filename or None)
STEPS = [
    ("Fig 1", "Hierarchical pipeline diagram",
     [PY, "scripts/plot_pipeline_figure.py"],
     ROOT / "results" / "findings" / "fig1_hierarchical_pipeline.png", "fig1_hierarchical_pipeline.png"),
    ("Fig 2", "Five-model comparison (reads evaluation_summary files)",
     [PY, "scripts/plot_model_comparison.py"],
     ROOT / "results" / "findings" / "model_comparison.png", "fig2_model_comparison.png"),
    ("Fig 4", "Cross-model per-class ambiguity",
     [PY, "scripts/plot_consultation_figures.py"],
     ROOT / "results" / "findings" / "per_class_ambiguity.png", "fig4_cross_model_agreement.png"),
    ("Fig 5", "Gene-vs-image ceiling",
     [PY, "scripts/plot_gene_vs_image_ceiling.py"],
     ROOT / "results" / "findings" / "gene_vs_image_ceiling.png", "fig5_gene_vs_image.png"),
    ("Fig 3", "PCA: ViT vs Phikon immune features",
     [PY, "pca/compare_phikon_vit.py"],
     ROOT / "pca" / "plots" / "immune" / "12_phikon_vs_vit_scatter.png", "fig3_pca_phikon_vit.png"),
    ("App D", "Phikon spatial-feature ablation (supplementary)",
     [PY, "scripts/plot_phikon_spatial_ablation.py"],
     ROOT / "results" / "findings" / "phikon_spatial_ablation.png", None),
]

# Figures that recompute from raw images and model weights, so they cannot be
# regenerated from the committed metric files. Their committed PNGs are the
# versions used in the report; the command below regenerates them only when
# the Data/ folder and the trained checkpoints are available.
MANUAL = [
    ("App E", "Score-CAM central-focus distributions and exemplars",
     "python scripts/evaluate_cam_focus.py --pipeline e2e --backbone phikon "
     "--data-root Data --save-dir results/findings/cam_focus_phikon"),
]


def run(step) -> tuple[str, str]:
    fid, desc, cmd, src, overleaf = step
    print(f"\n=== {fid}: {desc} ===")
    print("    $ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-6:]
        for line in tail:
            print("    | " + line)
        return fid, "FAILED"
    if not src.exists():
        return fid, "RAN but output missing"
    if overleaf:
        dst = LATEX_FIGS / overleaf
        if LATEX_FIGS.exists():
            shutil.copyfile(src, dst)
            print(f"    mirrored -> latex_template/figures/{overleaf}")
    return fid, "ok"


def main() -> int:
    print("Rebuilding report figures from committed result files "
          "(no Data/ or checkpoints needed).")
    results = [run(s) for s in STEPS]

    print("\n" + "=" * 56)
    print("Summary")
    print("=" * 56)
    failed = 0
    for fid, status in results:
        flag = "OK " if status == "ok" else "!! "
        if status != "ok":
            failed += 1
        print(f"  {flag}{fid:6s} {status}")

    print("\nNot auto-built (committed PNGs; regenerate manually if needed):")
    for fid, desc, how in MANUAL:
        print(f"  -- {fid:6s} {desc}")
        print(f"        {how}")

    if failed:
        print(f"\n{failed} step(s) failed — see logs above.")
    else:
        print("\nAll report figures rebuilt from saved result files.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
