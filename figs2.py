from common import *
import csv, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
FD = FIGS + "/"; NONCE0 = bytes(range(16)); IM = load()
C1, C2, C3, GR, OR = "#1f4e79", "#c0504d", "#4f8f4f", "#888888", "#b7791f"
r1 = json.load(open(f"{OUT}/results1.json")); r2 = json.load(open(f"{OUT}/results2.json"))
sol = H.Soleymani2014(N); par = H.Parida2025(N); im = IM["Cameraman"]
def box(ax, x, y, w, h, t, fc="#eef3f9", ec=C1, fs=6.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.7", fc=fc, ec=ec, lw=0.9)); ax.text(x+w/2, y+h/2, t, ha="center", va="center", fontsize=fs)
def arr(ax, x1, y1, x2, y2, c="black"): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=0.8, color=c))
# ---- C: correlation scatter ----
encs = [("Plain", im), ("S-Hénon", sol.encrypt(im)), ("S0 (ACM+Chen XOR)", H.s0_encrypt(im)), ("HCC-2", H.encrypt_core(im, K, NONCE0))]
rng = np.random.default_rng(3); ii = rng.integers(0, N, 3000); jj = rng.integers(0, N-1, 3000)
fig, axs = plt.subplots(1, 4, figsize=(5.15, 2.0))
for a, (t, c) in zip(axs, encs):
    a.scatter(c[ii, jj], c[ii, jj+1], s=0.6, color=C1 if t != "HCC-2" else C3, alpha=0.5, linewidths=0); a.set_title(f"{t}\nr = {corr(c, 'H'):+.3f}", fontsize=7); a.set_xlim(0, 255); a.set_ylim(0, 255); a.set_xticks([0, 255]); a.set_yticks([0, 255]); a.set_xlabel("pixel (x, y)", fontsize=6.5)
axs[0].set_ylabel("pixel (x+1, y)", fontsize=6.5); plt.tight_layout(); plt.savefig(FD+"fig_corr.png", dpi=400, bbox_inches="tight", pad_inches=0.08); plt.close()
# ---- D: differential distributions ----
rows = list(csv.DictReader(open(f"{OUT}/differential_trials.csv"))); G = {}
for r in rows: G.setdefault(r["scheme"], []).append((float(r["NPCR"]), float(r["UACI"])))
d = r1["diff"]; names = [("Parida 2025 (Tinkerbell LSB + ACM)", "S-Tinkerbell"), ("S0: ACM + Chen XOR (Guan-style)", "S0"), ("AES-128-CBC (fixed IV)", "AES-CBC"), ("AES-128-GCM (fixed nonce)", "AES-GCM"), ("Soleymani 2014 (Henon + ACM, p=3)", "S-Hénon"), ("HCC-2 (R=2, fixed nonce)", "HCC-2")]
fig = plt.figure(figsize=(5.15, 4.1)); _gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1], hspace=0.55, wspace=0.35); axs = [fig.add_subplot(_gs[0, :]), fig.add_subplot(_gs[1, 0]), fig.add_subplot(_gs[1, 1])]
ax = axs[0]; ax.barh(range(len(names)), [d[a]["NPCR"] for a, _ in names], color=[C1]*(len(names)-1)+[C3]); ax.axvline(I["npcr_crit"] if False else r1["ideal"]["npcr_crit"], color=C2, ls="--", lw=0.8); ax.set_yticks(range(len(names))); ax.set_yticklabels([b for _, b in names]); ax.set_xlabel("mean NPCR (%)"); ax.set_title("(a) NPCR, all schemes", fontsize=7.5); ax.set_xlim(0, 112)
for k_, (a_, _) in enumerate(names): ax.text(d[a_]["NPCR"]+1.5, k_, f"{d[a_]['NPCR']:.2f}", va="center", fontsize=6.3)
hv = [("HCC-2 (R=2, fixed nonce)", "fixed"), ("HCC-2 (fresh nonce each call)", "fresh"), ("R=3", "R=3"), ("R=1", "R=1"), ("add-XOR chain, no S-box (R=2)", "no\nS-box")]
ax = axs[1]; ax.boxplot([[v[0] for v in G[a]] for a, _ in hv], showfliers=False, widths=0.6, medianprops=dict(color=C2)); ax.set_xticklabels([b for _, b in hv], fontsize=6.2); ax.axhline(r1["ideal"]["npcr_crit"], color=C2, ls="--", lw=0.8); ax.set_ylim(99.2, 100.0); ax.set_ylabel("NPCR (%)"); ax.set_xlabel("HCC-2: fixed / fresh nonce, R rounds", fontsize=6.3); ax.set_title("(b) NPCR over 800 trials", fontsize=7.5)
ax = axs[2]; ax.boxplot([[v[1] for v in G[a]] for a, _ in hv], showfliers=False, widths=0.6, medianprops=dict(color=C2)); ax.set_xticklabels([b for _, b in hv], fontsize=6.2); ax.axhspan(r1["ideal"]["uaci_lo"], r1["ideal"]["uaci_hi"], color="#dfeedd", zorder=0); ax.set_ylim(32.4, 34.1); ax.set_ylabel("UACI (%)"); ax.set_xlabel("HCC-2: fixed / fresh nonce, R rounds", fontsize=6.3); ax.set_title("(c) UACI over 800 trials", fontsize=7.5)
plt.savefig(FD+"fig_diff.png", dpi=400, bbox_inches="tight", pad_inches=0.08); plt.close()
# ---- E: attack bars ----
a2 = r2["affinity_pct"]; c3 = r2["cpa3"]
fig, axs = plt.subplots(1, 2, figsize=(5.15, 2.4))
nm = ["S-Tinkerbell", "S-Hénon", "S0", "AES-CBC", "AES-GCM", "HCC-2"]; v = [a2["Parida 2025"], a2["Soleymani 2014"], a2["S0 (Guan-style)"], a2["AES-128-CBC"], a2["AES-128-GCM (fixed nonce)"], a2["HCC-2 (fixed nonce)"]]
axs[0].bar(nm, v, color=[C2, C2, C2, C1, C2, C3]); axs[0].set_ylabel("tests where E is GF(2)-affine (%)"); axs[0].set_title("(a) Affinity test (AES-GCM: nonce reused)", fontsize=7.5); axs[0].tick_params(axis="x", labelsize=6.3, rotation=20); axs[0].set_ylim(0, 112)
for r_, x_ in zip(axs[0].patches, v): axs[0].text(r_.get_x()+r_.get_width()/2, x_+2, f"{x_:.0f}", ha="center", fontsize=6.5)
nm2 = ["S0", "S-Tinkerbell", "HCC-2\nreused\nnonce", "HCC-2\nfresh\nnonces"]; v2 = [c3["S0 (Guan-style)"]["pixels_recovered_pct"], c3["Parida 2025"]["pixels_recovered_pct"], c3["HCC-2 fixed nonce (nonce reuse)"]["pixels_recovered_pct"], c3["HCC-2 fresh nonce per query"]["pixels_recovered_pct"]]
b = axs[1].bar(nm2, v2, color=[C2, C2, C3, C3]); axs[1].set_ylim(0, 112); axs[1].set_ylabel("pixels recovered (%)"); axs[1].set_title("(b) Three-query attack on an unseen image", fontsize=7.5); axs[1].tick_params(axis="x", labelsize=6.3)
for r_, x_ in zip(b, v2): axs[1].text(r_.get_x()+r_.get_width()/2, x_+2, f"{x_:.1f}", ha="center", fontsize=6.5)
plt.tight_layout(); plt.savefig(FD+"fig_attack_bars.png", dpi=400, bbox_inches="tight", pad_inches=0.08); plt.close()
# ---- F: seed sensitivity ----
sr = r2["seed_resolution_pct_bytes_changed(x0,y0,z0)"]; eps = [1e-10, 1e-12, 1e-13, 1e-14, 1e-15, 1e-16]
fig, ax = plt.subplots(figsize=(3.6, 2.2))
for k, (lab, c, mk, ms_) in enumerate(zip(["x$_0$", "y$_0$", "z$_0$"], [C1, C2, C3], ["s", "^", "o"], [6, 5, 3])): ax.plot(range(6), [sr[str(e)][k] for e in eps], marker=mk, ls="-", color=c, label=lab, ms=ms_, lw=1, mfc="none" if k == 0 else c)
ax.set_xticks(range(6)); ax.set_xticklabels(["1e−10", "1e−12", "1e−13", "1e−14", "1e−15", "1e−16"], fontsize=6.5); ax.set_xlabel("perturbation of one seed coordinate"); ax.set_ylabel("keystream bytes changed (%)"); ax.legend(frameon=False, fontsize=6.5); ax.set_title("Seed resolution of the Chen stream", fontsize=7.5)
plt.tight_layout(); plt.savefig(FD+"fig_seed.png", dpi=400, bbox_inches="tight", pad_inches=0.08); plt.close()
# ---- G: timing (median, encryption and decryption separately; results7_d.json) ----
r7 = json.load(open(f"{OUT}/results7_d.json"))["timing_enc_dec"]; sizes = [256, 512, 1024, 2048]
fig, ax = plt.subplots(figsize=(3.6, 2.4))
for lab, key_, c_, mk, ls_ in [("HCC-2 encrypt", "HCC-2 encrypt", C3, "o", "-"), ("HCC-2 decrypt", "HCC-2 decrypt", C3, "s", "--"), ("AES-128-CBC encrypt", "AES-128-CBC encrypt", C1, "^", "-"), ("AES-128-GCM encrypt", "AES-128-GCM encrypt", C2, "v", "-")]:
    ax.plot(sizes, [r7[str(s)][key_]["median"] for s in sizes], marker=mk, ls=ls_, color=c_, ms=3.5, lw=1, label=lab)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(sizes); ax.set_xticklabels([f"{s}²" for s in sizes], fontsize=6.5); ax.set_xlabel("image size (pixels)", fontsize=7); ax.set_ylabel("median time per image (ms)", fontsize=7)
ax.legend(frameon=False, fontsize=6.2, loc="lower right"); ax.set_title("Encryption and decryption time", fontsize=7.5)
plt.tight_layout(); plt.savefig(FD+"fig_time.png", dpi=400, bbox_inches="tight", pad_inches=0.08); plt.close()
# ---- H: NPCR by changed-pixel position (16x16 grid) ----
def grid(enc):
    base = enc(im); g = np.zeros((16, 16))
    for a in range(16):
        for b in range(16):
            i, j = a*16+8, b*16+8; im2 = im.copy(); im2[i, j] = (int(im2[i, j])+1) % 256; g[a, b] = npcr_uaci(base, enc(im2))[0]
    return g
V = [("HCC-2 (R=2)", lambda x: H.encrypt_core(x, K, NONCE0)), ("R=1", lambda x: H.encrypt_core(x, K, NONCE0, 1)), ("no S-box (add–XOR)", lambda x: H.encrypt_core(x, K, NONCE0, 2, "lin"))]
fig, axs = plt.subplots(1, 3, figsize=(5.15, 2.3)); vm = r1["ideal"]["npcr_crit"]
for a, (t_, e) in zip(axs, V):
    g = grid(e); m = a.imshow(g, cmap="viridis", vmin=99.3, vmax=100); a.set_title(f"{t_}\nmin {g.min():.2f}%, mean {g.mean():.2f}%", fontsize=6); a.set_xticks([0, 15]); a.set_yticks([0, 15]); a.set_xlabel("column block", fontsize=6.5)
fig.colorbar(m, ax=axs, fraction=0.02, pad=0.02).set_label("NPCR (%)", fontsize=6.5); plt.savefig(FD+"fig_position.png", dpi=400, bbox_inches="tight", pad_inches=0.08); plt.close()
print("figs2 ok")
