#!/usr/bin/env python3
"""
Visualize the continual-adaptation evaluation matrix (BWT/FWT) for our method.

Loads the (T+1)xT mAP matrix produced by TEST.EVAL_MATRIX and renders:
  (left)  the R-matrix heatmap  a[j][i] = mAP on domain i after adapting 1..j,
          with the diagonal (domain just learned) outlined; reading DOWN a
          column shows forgetting.
  (right) per-domain forgetting bars  (final - diagonal).

Usage:
    python plot_bwt_fwt_matrix.py \
        --matrix ../results/bwt_fwt/eval_matrix_solB_ewc_a0_4.npy \
        --out-dir ../fig --tag solB_ewc_a0_4
"""
import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

SEQ = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
       "motion_blur", "zoom_blur", "snow", "frost", "fog",
       "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
ABBR = ["GN", "SN", "IN", "DB", "GB", "MB", "ZB", "Snw", "Frs", "Fog",
        "Brt", "Cnt", "Els", "Pix", "JPG"]
NAMES = ["Gauss", "Shot", "Impulse", "Defocus", "Glass", "Motion", "Zoom",
         "Snow", "Frost", "Fog", "Bright", "Contrast", "Elastic", "Pixel", "JPEG"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="../results/bwt_fwt/eval_matrix_solB_ewc_a0_4.npy")
    ap.add_argument("--out-dir", default="../fig")
    ap.add_argument("--tag", default="solB_ewc_a0_4")
    args = ap.parse_args()

    A = np.load(args.matrix)              # (T+1, T)
    T = A.shape[1]
    assert A.shape == (T + 1, T), f"unexpected matrix shape {A.shape}"

    src = A[0]
    diag = np.array([A[i + 1, i] for i in range(T)])     # just-learned
    final = A[T]                                          # final model
    forget = final - diag                                # negative = forgetting

    # metrics as defined in detectron2/engine/defaults.py
    BWT = float(np.mean([A[T, i] - A[i + 1, i] for i in range(T - 1)]))
    FWT = float(np.mean([A[i + 1, i] - A[0, i] for i in range(1, T)]))
    avg = float(np.mean(A[T]))

    fig = plt.figure(figsize=(18, 7.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.0, 1.4], wspace=0.22)

    # ── left: R-matrix heatmap ────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(A, cmap="viridis", aspect="auto", vmin=0, vmax=np.nanmax(A))
    ax.set_xticks(range(T))
    ax.set_xticklabels(ABBR, fontsize=9)
    ax.set_yticks(range(T + 1))
    ax.set_yticklabels(["source"] + [f"+{ABBR[j]}" for j in range(T)], fontsize=9)
    ax.set_xlabel("evaluation domain")
    ax.set_ylabel("model state  (after adapting through ↓)")
    ax.set_title(f"Continual eval matrix  —  Sol-B + EWC (α=0.4)\n"
                 f"BWT={BWT:+.2f}   FWT={FWT:+.2f}   final avg_mAP={avg:.2f}")

    # annotate every cell
    for r in range(T + 1):
        for c in range(T):
            v = A[r, c]
            ax.text(c, r, f"{v:.0f}", ha="center", va="center",
                    fontsize=7, color="white" if v < 0.55 * np.nanmax(A) else "black")
    # outline the diagonal (domain just learned: row i+1, col i)
    for i in range(T):
        ax.add_patch(Rectangle((i - 0.5, i + 1 - 0.5), 1, 1,
                               fill=False, edgecolor="red", lw=1.8))
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label("mAP")

    # ── right: per-domain forgetting bars ─────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ypos = np.arange(T)
    colors = ["#c0392b" if f < 0 else "#27ae60" for f in forget]
    ax2.barh(ypos, forget, color=colors)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(ABBR, fontsize=9)
    ax2.invert_yaxis()
    ax2.axvline(0, color="gray", lw=0.8)
    ax2.set_xlabel("forgetting  (final − just-learned)")
    ax2.set_title("Per-domain forgetting")
    for i, f in enumerate(forget):
        ax2.text(f + (-0.3 if f < 0 else 0.3), i, f"{f:+.1f}",
                 va="center", ha="right" if f < 0 else "left", fontsize=7.5)
    # leave room on both ends so the value labels clear the bars / y-tick labels
    ax2.set_xlim(forget.min() - 4.0, forget.max() + 2.0)
    ax2.grid(True, axis="x", alpha=0.3)

    fig.text(0.01, 0.005,
             "red box = domain just adapted (just-learned); reading a column downward shows forgetting as later domains are adapted",
             fontsize=8, color="#c0392b")
    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.join(args.out_dir, f"fig_bwt_fwt_matrix_{args.tag}")
    fig.savefig(base + ".png", dpi=160, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {base}.png and {base}.pdf")

    # ── standalone: per-domain forgetting only ────────────────────────────────
    figf, axf = plt.subplots(figsize=(5.5, 7.0))
    axf.barh(ypos, forget, color=colors)
    axf.set_yticks(ypos)
    axf.set_yticklabels(NAMES, fontsize=10)
    axf.invert_yaxis()
    axf.axvline(0, color="gray", lw=0.8)
    axf.set_xlabel("forgetting  (final − just-learned)")
    axf.set_title("Per-domain forgetting: DDAS")
    for i, f in enumerate(forget):
        axf.text(f + (-0.3 if f < 0 else 0.3), i, f"{f:+.1f}",
                 va="center", ha="right" if f < 0 else "left", fontsize=8)
    axf.set_xlim(forget.min() - 4.0, forget.max() + 2.0)
    axf.grid(True, axis="x", alpha=0.3)
    fbase = os.path.join(args.out_dir, f"fig_forgetting_{args.tag}")
    figf.savefig(fbase + ".png", dpi=160, bbox_inches="tight")
    figf.savefig(fbase + ".pdf", bbox_inches="tight")
    plt.close(figf)
    print(f"Saved {fbase}.png and {fbase}.pdf")
    print(f"  BWT={BWT:+.4f}  FWT={FWT:+.4f}  avg_mAP={avg:.4f}")


if __name__ == "__main__":
    main()
