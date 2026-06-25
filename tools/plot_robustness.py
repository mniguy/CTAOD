#!/usr/bin/env python3
"""Regenerate the robustness figures (order + multiround) from exp22 data,
WITHOUT the top suptitle (the in-figure claim belongs in the LaTeX caption).

Reads:  results/exp22/exp22_summary.json
Writes: fig/fig_order_robustness.{png,pdf}, fig/fig_multiround.{png,pdf}

Usage:  python tools/plot_robustness.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY = os.path.join(ROOT, "results", "exp22", "exp22_summary.json")
FIGDIR = os.path.join(ROOT, "fig")

BASE = "#5f6672"   # baseline gray
OURS = "#e23b2e"   # ours red

plt.rcParams.update({
    "font.size": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(os.path.join(FIGDIR, name + ".png"), dpi=160, bbox_inches="tight")
    fig.savefig(os.path.join(FIGDIR, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(FIGDIR, name + ".{png,pdf}"))


def plot_order(t1):
    orders = ["default", "reverse", "random1", "random2"]
    labels = ["default", "reverse", "random-1", "random-2"]

    def col(cfg, metric):
        return [t1[f"{cfg}_{o}"][metric] for o in orders]

    b_corr, o_corr = col("baseline", "corr_AvgAP"), col("ours", "corr_AvgAP")
    b_cln, o_cln = col("baseline", "clean_AP"), col("ours", "clean_AP")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(orders))
    w = 0.38

    for ax, b, o, ylab, ptitle in [
        (ax1, b_corr, o_corr, "Corruption AvgAP", "(a) Corruption AP across orders"),
        (ax2, b_cln, o_cln, "Clean AP", "(b) Clean AP across orders"),
    ]:
        ax.bar(x - w / 2, b, w, color=BASE, label="Baseline")
        ax.bar(x + w / 2, o, w, color=OURS, label="Ours (DDAS)")
        mb, sb = np.mean(b), np.std(b)
        mo, so = np.mean(o), np.std(o)
        ax.axhline(mb, ls="--", lw=1.3, color=BASE, alpha=0.8)
        ax.axhline(mo, ls="--", lw=1.3, color=OURS, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylab)
        ax.set_title(ptitle)
        lo = min(b + o) - 0.25
        hi = max(b + o) + 0.22
        ax.set_ylim(lo, hi)
        ax.grid(axis="y", ls=":", alpha=0.5)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", ncol=2, frameon=False)
        ax.text(0.02, 0.03, f"base {mb:.2f}±{sb:.2f}\nours {mo:.2f}±{so:.2f}",
                transform=ax.transAxes, va="bottom", ha="left", fontsize=12,
                bbox=dict(boxstyle="round", fc="#fbeaea", ec="#bbbbbb", alpha=0.9))

    fig.tight_layout()
    save(fig, "fig_order_robustness")


def plot_multiround(t2):
    rb = t2["baseline"]["per_round_corr_AvgAP"]
    ro = t2["ours"]["per_round_corr_AvgAP"]
    rounds = sorted(int(k) for k in rb)
    b = [rb[str(r)] for r in rounds]
    o = [ro[str(r)] for r in rounds]
    b_cln = t2["baseline"]["clean_AP"]
    o_cln = t2["ours"]["clean_AP"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5),
                                   gridspec_kw={"width_ratios": [1.7, 1]})

    ax1.plot(rounds, b, "-o", color=BASE, lw=2.5, ms=9, label="Baseline")
    ax1.plot(rounds, o, "-o", color=OURS, lw=2.5, ms=9, label="Ours (DDAS)")
    drop_b = (b[-1] - b[0]) / b[0] * 100
    drop_o = (o[-1] - o[0]) / o[0] * 100
    ax1.annotate(f"{drop_b:.0f}%", (rounds[-1], b[-1]), textcoords="offset points",
                 xytext=(10, -2), color=BASE, fontweight="bold", va="center")
    ax1.annotate(f"{drop_o:.0f}%", (rounds[-1], o[-1]), textcoords="offset points",
                 xytext=(10, 0), color=OURS, fontweight="bold", va="center")
    gap = o[-1] - b[-1]
    ax1.annotate("", xy=(rounds[-1], o[-1]), xytext=(rounds[-1], b[-1]),
                 arrowprops=dict(arrowstyle="<->", color="#888888", lw=1.5))
    ax1.text(rounds[-1] - 0.04, (b[-1] + o[-1]) / 2, f"+{gap:.1f} AP",
             color="#888888", ha="right", va="center", fontsize=12)
    ax1.set_xticks(rounds)
    ax1.set_xlabel("Stream repetition (round)")
    ax1.set_ylabel("Corruption AvgAP")
    ax1.set_title("(a) Long-horizon corruption AP")
    ax1.grid(ls=":", alpha=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower left", frameon=False)

    xb = np.arange(2)
    ax2.bar(xb, [b_cln, o_cln], 0.6, color=[BASE, OURS])
    for xi, v in zip(xb, [b_cln, o_cln]):
        ax2.text(xi, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["Baseline", "Ours"])
    ax2.set_ylabel("Clean AP")
    ax2.set_title("(b) Clean AP after 3 rounds")
    ax2.set_ylim(0, max(b_cln, o_cln) + 6)
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    save(fig, "fig_multiround")


def main():
    d = json.load(open(SUMMARY))
    plot_order(d["tier1_order"])
    plot_multiround(d["tier2_multiround"])


if __name__ == "__main__":
    main()
