"""Figures 1-2 from runs/new.jsonl.

    python3 analysis/figs.py
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary import D, ROOT, SFT, F, C, tag, sel, sel0

FD = os.path.join(ROOT, "figs"); os.makedirs(FD, exist_ok=True)
STARTS = [(500, 0.2, "#93c5fd", "o-"), (500, 0.5, "#1d4ed8", "s-"), (1000, 0.2, "#fca5a5", "^-"), (1000, 0.5, "#b91c1c", "D-")]
lab = lambda s, f: f"SFT {s}, {int(f * 100)}% call"

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
# (a) uniform start: final call rate against cost
for s, f, c, st in STARTS:
    ax[0].plot(C, [D[tag(s, f, "k1.0", 0.0003, x)]["call_rate"] for x in C], st, ms=3.5, lw=1.2, color=c, label=lab(s, f))
ax[0].set_title("(a) uniform start: call rate", fontsize=9); ax[0].set_xlabel("call cost"); ax[0].set_ylabel("share of answers that call")
ax[0].set_ylim(-0.03, 1.03); ax[0].legend(fontsize=6, frameon=False, loc="center right")
# (b) selectivity against cost, selective and masked starts
for k, ls, name in (("k0.5", "-", "selective start"), ("k0.5m", "--", "masked start")):
    for s, f, c, st in STARTS:
        ax[1].plot(C, [sel(D[tag(s, f, k, 0.0003, x)]) for x in C], st.replace("-", ls), ms=3, lw=1.1, color=c)
ax[1].plot([], [], "k-", lw=1, label="selective start"); ax[1].plot([], [], "k--", lw=1, label="masked start")
ax[1].set_title("(b) call rate a>=50 minus a<50", fontsize=9); ax[1].set_xlabel("call cost"); ax[1].set_ylim(-0.1, 1.03)
ax[1].legend(fontsize=6, frameon=False, loc="upper left")
# (c) value at each cost, SFT 1000 with 50% call examples: trained policy against fixed rules
x = [c for c in C if c > 0]
for k, col, name in (("k0.5", "#1d4ed8", "RL, selective start"), ("k0.5m", "#b91c1c", "RL, masked start")):
    ax[2].plot(x, [D[tag(1000, 0.5, k, 0.0003, c)]["value_policy"] for c in x], "o-", ms=3.5, lw=1.2, color=col, label=name)
d = lambda c: D[tag(1000, 0.5, "k0.5m", 0.0003, c)]
ax[2].plot(x, [d(c)["value_always"] for c in x], ":", color="#6b7280", lw=1.2, label="always call")
ax[2].plot(x, [d(c)["value_known_rule"] for c in x], "--", color="#111827", lw=1.2, label="call where a>=50")
ax[2].set_title("(c) reward minus cost", fontsize=9); ax[2].set_xlabel("call cost"); ax[2].legend(fontsize=6, frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(FD, "fig1_main.png"), dpi=150); plt.close(fig)

# Figure 2: need-aware cost and tool-free answers
ARMS = [("", "call cost", "#111827", "o-"), ("na", "need-aware cost", "#0d9488", "s-"), ("nc", "tool-free answers", "#d97706", "^-"), ("nanc", "both", "#7c3aed", "D-")]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
cm = (0.2, 0.3, 0.5)
for arm, name, col, st in ARMS:
    ys = [np.mean([sel(D[t]) for t in (tag(s, f, "k0.5m", lr, c, arm) for s in SFT for f in F for lr in (0.0003, 0.001)) if t in D]) for c in cm]
    ax[0].plot(cm, ys, st, ms=3.5, lw=1.2, color=col, label=name)
ax[0].set_title("(a) masked start", fontsize=9); ax[0].set_xlabel("call cost"); ax[0].set_ylabel("call rate a>=50 minus a<50"); ax[0].set_ylim(-0.1, 1.03)
ax[0].legend(fontsize=6, frameon=False, loc="upper left")
cs = (0.05, 0.1, 0.2, 0.3)
for arm, name, col, st in ARMS:
    ys = [np.mean([sel(D[t]) for t in (tag(s, f, "k0.5", 0.0003, c, arm) for s in SFT for f in F) if t in D]) for c in cs]
    ax[1].plot(cs, ys, st, ms=3.5, lw=1.2, color=col, label=name)
ax[1].axhline(np.mean([sel0(D[tag(s, f, "k0.5", 0.0003, 0)]) for s in SFT for f in F]), color="#9ca3af", ls=":", lw=1)
ax[1].set_title("(b) selective start", fontsize=9); ax[1].set_xlabel("call cost"); ax[1].set_ylim(-0.1, 1.03)
fig.tight_layout(); fig.savefig(os.path.join(FD, "fig2_arms.png"), dpi=150); plt.close(fig)
print("figs written")
