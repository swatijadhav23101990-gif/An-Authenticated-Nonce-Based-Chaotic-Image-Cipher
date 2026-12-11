from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
FD = FIGS + "/"; NONCE0 = bytes(range(16)); IM = load()
C1, C2, C3, GR = "#1f4e79", "#c0504d", "#4f8f4f", "#888888"
# ---- Fig 2: visual results ----
sol = H.Soleymani2014(N); par = H.Parida2025(N); im = IM["Cameraman"]
encs = [("Plain", im), ("S-Tinkerbell", par.encrypt(im)), ("S-Hénon", sol.encrypt(im)), ("S0", H.s0_encrypt(im)), ("HCC-2", H.encrypt_core(im, K, NONCE0))]
fig, axs = plt.subplots(2, 5, figsize=(5.15, 2.6))
for j, (nm, c) in enumerate(encs):
    axs[0, j].imshow(c, cmap="gray", vmin=0, vmax=255); axs[0, j].set_title(nm, fontsize=7); axs[0, j].axis("off")
    axs[1, j].hist(c.ravel(), bins=64, range=(0, 255), color=C1 if j != 4 else C3); axs[1, j].set_xticks([0, 128, 255]); axs[1, j].set_yticks([]); axs[1, j].set_xlabel(f"H = {entropy(c):.3f}", fontsize=7)
plt.tight_layout(); plt.savefig(FD+"fig2_visual.png", dpi=400, bbox_inches="tight", pad_inches=0.08); plt.close()
# ---- Fig 3: ablation ----
r1 = json.load(open(f"{OUT}/results1.json")); d = r1["diff"]; wc = r1["worst_case_positions"]
names = [("HCC-2 (R=2, fixed nonce)", "HCC-2 (R=2)"), ("R=1", "R=1"), ("R=3", "R=3"), ("add-XOR chain, no S-box (R=2)", "no S-box"), ("forward-only diffusion (R=2)", "forward only"), ("no diffusion (ACM+XOR, R=2)", "no diffusion")]
fig, axs = plt.subplots(1, 2, figsize=(5.15, 2.5))
ax = axs[0]; ax.bar(range(len(names)), [d[a]["NPCR_pass"] for a, _ in names], color=[C3]+[C1]*5); ax.axhline(95, color=C2, ls="--", lw=0.8); ax.text(5.4, 96.5, "95 % (ideal random)", color=C2, ha="right", fontsize=6.5)
ax.set_xticks(range(len(names))); ax.set_xticklabels([b for _, b in names], rotation=30, ha="right"); ax.set_ylabel("trials passing NPCR test (%)"); ax.set_title("(a) NPCR pass rate, 800 trials", fontsize=7.5)
ax = axs[1]; labs = ["first pixel", "centre", "last pixel"]; wn = ["R=1", "HCC-2 full (R=2)", "add-XOR chain, no S-box (R=2)"]; wl = ["R=1", "HCC-2 (R=2)", "no S-box (R=2)"]
for k, (w, l) in enumerate(zip(wn, wl)): ax.bar(np.arange(3)+k*0.27-0.27, [wc[w][p]["NPCR"] for p in labs], 0.26, label=l, color=[C1, C3, "#b7791f"][k])
ax.axhline(npcr_crit, color=C2, ls="--", lw=0.8); ax.set_ylim(99.3, 100.05); ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_ylabel("mean NPCR (%)"); ax.legend(fontsize=6, frameon=False, loc="upper left"); ax.set_title("(b) NPCR by changed-pixel position", fontsize=7.5)
plt.tight_layout(); plt.savefig(FD+"fig3_ablation.png", dpi=400, bbox_inches="tight", pad_inches=0.08); plt.close()
# ---- Fig 4: attack ----
tgt = IM["Astronaut"]; idx = np.arange(N*N); LO = (idx & 255).astype(np.uint8).reshape(N, N); HI = (idx >> 8).astype(np.uint8).reshape(N, N)
def atk(enc):
    c0 = enc(np.zeros((N, N), np.uint8)); lo = enc(LO) ^ c0; hi = enc(HI) ^ c0; src = (hi.ravel().astype(np.int64) << 8) | lo.ravel()
    rec = np.zeros(N*N, np.uint8); ok = src < N*N; rec[src[ok]] = (enc(tgt) ^ c0).ravel()[ok]; return rec.reshape(N, N)
fr = lambda x: H.encrypt_core(x, K, os.urandom(16))
res = [("Target\n(unseen image)", tgt), ("S0:\nrecovered", atk(H.s0_encrypt)), ("S-Tinkerbell:\nrecovered", atk(par.encrypt)), ("HCC-2 (fresh\nnonces): recovered", atk(fr))]
fig, axs = plt.subplots(1, 4, figsize=(5.15, 1.9))
for a, (t, x) in zip(axs, res): a.imshow(x, cmap="gray", vmin=0, vmax=255); a.set_title(t, fontsize=7); a.axis("off")
plt.tight_layout(); plt.savefig(FD+"fig4_attack.png", dpi=400, bbox_inches="tight", pad_inches=0.08); plt.close(); print("figs ok")
