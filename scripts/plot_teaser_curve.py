"""Full per-layer trajectory curve for the supplementary (teaser scene 0054):
unrolled layers t=0..8 (all points, including the t=1 transient) vs the
no-prior amplitude-flow iterations. Reads the included trajectory CSV and writes
figures/teaser_traj_0054.{pdf,png} sized for one column, 9pt text.
"""
import os, csv
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42; matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
SRC = os.path.join(HERE, "..", "results", "tpanels_0054", "trajectory.csv")
OUT = os.path.join(HERE, "..", "figures", "teaser_traj_0054")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

ours, nopr = [], []
with open(SRC) as f:
    for row in csv.DictReader(f):
        (ours if row["method"] == "unrolled" else nopr).append(float(row["srmse"]))

plt.rcParams.update({"font.size": 9, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(3.3, 2.3))
ax.semilogy(range(len(nopr)), nopr, color="0.55", lw=1.2,
            label="no-prior amplitude flow")
ax.semilogy(range(len(ours)), ours, "o-", color="#2B6CB0", lw=1.4, ms=3.5,
            label="unrolled (ours), $T=8$ layers")
ax.set_xlabel("iteration (no-prior) / layer $t$ (unrolled)")
ax.set_ylabel("sRMSE")
ax.set_xlim(-8, len(nopr) - 1)
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8, loc="center right")
fig.tight_layout()
fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=300)
print("wrote", OUT + ".{pdf,png}",
      f"ours: {ours[0]:.3f}->{ours[-1]:.3f} (t=1: {ours[1]:.3f}); no-prior best {min(nopr):.3f}")
