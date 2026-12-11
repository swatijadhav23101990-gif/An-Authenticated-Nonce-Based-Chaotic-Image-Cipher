"""Schematic diagrams (Figs 1-3). Axes are in inches, boxes are sized for their text, and every figure is saved at 400 dpi
with a margin so nothing is clipped."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIGS
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif"})
C1, C2, C3, GR, OR = "#1f4e79", "#c0504d", "#4f8f4f", "#6b6b6b", "#b7791f"
W = 5.15; FS = 6.9
def newfig(h):
    fig = plt.figure(figsize=(W, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, h); ax.axis("off"); return fig, ax
def box(ax, x, y, w, h, t, fc="#eef3f9", ec=C1, fs=FS, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=1.0))
    ax.text(x+w/2, y+h/2, t, ha="center", va="center", fontsize=fs, linespacing=1.25, weight="bold" if bold else "normal")
def arr(ax, x1, y1, x2, y2, c="black", ls="-", lw=0.9):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=lw, color=c, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=8))
def save(fig, name): fig.savefig(f"{FIGS}/{name}", dpi=400, bbox_inches="tight", pad_inches=0.08, facecolor="white"); plt.close(fig)

# ---------------- Fig 1: architecture ----------------
fig, ax = newfig(4.0)
box(ax, 0.05, 3.2, 1.0, 0.55, "Master key K\n(256 bit)")
box(ax, 0.05, 2.2, 1.0, 0.78, "Nonce\n128 bit, random,\npublic", fc="#fdf2e3", ec=OR)
box(ax, 1.3, 2.2, 1.5, 1.35, "HKDF-SHA-256\nExtract(salt = nonce, K)\nExpand(label, N, R)", fs=6.5)
arr(ax, 1.05, 3.47, 1.3, 3.25); arr(ax, 1.05, 2.59, 1.3, 2.8)
outs = [(3.3, "Chen seed (x$_0$, y$_0$, z$_0$)\n→ keystream k"), (2.77, "ACM parameters (a, b, t) per round"), (2.24, "Keyed S-boxes S$_1$, S$_2$ per round"), (1.71, "MAC key (HMAC-SHA-256)")]
for y, t in outs:
    box(ax, 3.05, y, 2.05, 0.45, t, fs=6.5); arr(ax, 2.8, 2.88, 3.05, y+0.225)
box(ax, 0.05, 0.95, 0.9, 0.6, "Plain image P\nN×N, 8 bit", fc="#eef7ee", ec=C3)
box(ax, 1.1, 0.95, 1.05, 0.6, "Round r = 1 … R:\nACM permutation", fs=6.5)
box(ax, 2.3, 0.95, 1.4, 0.6, "Chained diffusion\nforward + backward\nS-box and keystream k", fs=6.5)
box(ax, 3.85, 0.95, 1.0, 0.6, "Ciphertext C\n(after R rounds)", fs=6.5)
arr(ax, 0.95, 1.25, 1.1, 1.25); arr(ax, 2.15, 1.25, 2.3, 1.25); arr(ax, 3.7, 1.25, 3.85, 1.25)
arr(ax, 2.05, 2.2, 2.05, 1.58, GR, "--"); ax.text(1.97, 1.9, "per-round parameters,\nkeystream, S-boxes", fontsize=6.2, style="italic", color=GR, va="center", ha="right")
box(ax, 3.2, 0.08, 1.9, 0.55, "HMAC-SHA-256 over\nheader ‖ C (encrypt-then-MAC)", fc="#fbeaea", ec=C2, fs=6.2)
box(ax, 0.6, 0.08, 2.1, 0.55, "Sealed container:\nheader ‖ nonce ‖ C ‖ tag", fc="#f3f3f3", ec=GR, fs=6.5)
arr(ax, 4.35, 0.95, 4.35, 0.63, C2); arr(ax, 3.2, 0.355, 2.7, 0.355, C2)
ax.plot([5.1, 5.16, 5.16], [1.935, 1.935, 0.355], color=C2, lw=0.9, clip_on=False); arr(ax, 5.16, 0.355, 5.1, 0.355, C2)
save(fig, "fig1_architecture.png")

# ---------------- Fig 2: diffusion round ----------------
fig, ax = newfig(3.3)
ax.text(0.03, 3.15, r"Forward pass, position $i$:  $m_i = S_1[\,((p_i + m_{i-1})\ \mathrm{mod}\ 256) \oplus k_{1,i}\,]$", fontsize=7, weight="bold", va="center")
box(ax, 0.05, 2.3, 0.65, 0.4, "$p_i$", fc="#eef7ee", ec=C3, fs=7.5)
box(ax, 0.05, 1.7, 0.65, 0.4, "$m_{i-1}$", fc="#fdf2e3", ec=OR, fs=7.5)
ax.text(0.38, 1.52, "previous output", fontsize=5.9, color=OR, ha="center", va="center", style="italic")
box(ax, 1.0, 1.85, 0.85, 0.6, "add\nmod 256", fs=6.5); box(ax, 2.1, 1.85, 0.75, 0.6, "⊕ $k_{1,i}$", fs=7); box(ax, 3.1, 1.85, 1.4, 0.6, "keyed S-box $S_1$\n(byte permutation)", fs=6.5); box(ax, 4.7, 1.85, 0.4, 0.6, "$m_i$", fc="#eef7ee", ec=C3, fs=7.5)
arr(ax, 0.7, 2.5, 1.0, 2.3); arr(ax, 0.7, 1.9, 1.0, 2.0); arr(ax, 1.85, 2.15, 2.1, 2.15); arr(ax, 2.85, 2.15, 3.1, 2.15); arr(ax, 4.5, 2.15, 4.7, 2.15)
ax.plot([4.9, 4.9, 0.38], [1.85, 1.3, 1.3], color=OR, lw=0.9); arr(ax, 0.38, 1.3, 0.38, 1.7, OR)
ax.text(2.6, 1.15, "$m_i$ is fed back as $m_{i-1}$ for position $i+1$", fontsize=6.4, color=OR, ha="center", va="center", style="italic")
ax.text(0.03, 0.88, r"Backward pass:  $c_i = S_2[\,((m_i + c_{i+1})\ \mathrm{mod}\ 256) \oplus k_{2,i}\,]$,  $c_n$ = IV$_2$", fontsize=7, weight="bold", va="center")
notes = ["A change at $p_j$ alters $m_i$\nfor $i \\geq j$, then $c_i$ for all $i$", "The S-box breaks the bit-level\nlinearity of add–XOR chains", "Each of the R = 2 rounds uses\nnew ACM, $k_1$, $k_2$, $S_1$, $S_2$"]
for i, (t, ec, fc) in enumerate(zip(notes, [OR, C1, C1], ["#fdf2e3", "#eef3f9", "#eef3f9"])): box(ax, 0.03+i*1.7, 0.05, 1.62, 0.6, t, fc=fc, ec=ec, fs=6.1)
save(fig, "fig_round.png")

# ---------------- Fig 3: protocol ----------------
fig, ax = newfig(3.4)
ax.text(0.05, 3.28, "Sender: seal", fontsize=7.5, weight="bold", va="center"); ax.text(0.05, 1.85, "Receiver: open", fontsize=7.5, weight="bold", va="center")
bw, gap = 0.9, 0.125
sx = [("Draw random\nnonce\n(OS generator)", "#fdf2e3", OR), ("HKDF → seed,\nACM, S-boxes,\nMAC key", "#eef3f9", C1), ("R rounds:\nACM + keyed\ndiffusion", "#eef3f9", C1), ("tag = HMAC(\nheader ‖ C)", "#fbeaea", C2), ("Send\nheader ‖ C ‖ tag", "#f3f3f3", GR)]
for i, (t, fc, ec) in enumerate(sx):
    x = 0.05+i*(bw+gap); box(ax, x, 2.45, bw, 0.7, t, fc, ec, fs=6.3)
    if i < 4: arr(ax, x+bw, 2.8, x+bw+gap, 2.8)
rx = [("Validate header\n(version, N, R,\nlength)", "#f3f3f3", GR), ("HKDF → MAC key\nonly (cheap)", "#eef3f9", C1), ("Recompute tag;\nconstant-time\ncompare", "#fbeaea", C2), ("Tag valid?", "#fff8e1", OR), ("Key schedule,\ninvert rounds\n→ image P", "#eef7ee", C3)]
for i, (t, fc, ec) in enumerate(rx):
    x = 0.05+i*(bw+gap); box(ax, x, 0.95, bw, 0.7, t, fc, ec, fs=6.3)
    if i < 4: arr(ax, x+bw, 1.3, x+bw+gap, 1.3)
ax.text(0.05+3*(bw+gap)+bw+gap/2, 1.38, "✓", fontsize=7.5, color=C3, family="DejaVu Sans", ha="center", va="bottom")
arr(ax, 4.4, 2.45, 0.5, 1.68, GR)
box(ax, 0.05, 0.05, 2.5, 0.42, "any failure → reject: one generic error, no output", fc="#fbeaea", ec=C2, fs=6.2)
arr(ax, 0.5, 0.95, 0.5, 0.47, C2); arr(ax, 3.7, 0.95, 2.4, 0.47, C2)
ax.text(3.2, 0.66, "no", fontsize=6.4, color=C2, ha="center")
save(fig, "fig_protocol.png"); print("diagrams ok")
