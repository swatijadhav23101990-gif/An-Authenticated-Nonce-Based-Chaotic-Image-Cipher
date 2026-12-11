"""Experiment set 6 (response to review): independent keys/nonces with cluster-bootstrap intervals, extended image sets,
nonce-reuse differential uniformity, related nonces, integer-keystream ablation, enc/dec timing with breakdown, RGB set. -> results6.json"""
from common import *
import pickle, time, math, struct
from scipy.stats import chi2 as C2
from skimage import data, color, transform
SEED6 = 6060
def ck(name, fn):
    p = f"{OUT}/ck6_{name}.pkl"
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    sd = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16); reseed(sd); v = fn(); pickle.dump(v, open(p, "wb")); return v
def gray_set(M=256):
    out = {}; base = load(M)
    for k in ["Cameraman", "Astronaut", "Moon", "Coins", "Retina", "IHC", "Brick", "Grass"]: out[k] = base[k]
    extra = dict(Chelsea=color.rgb2gray(data.chelsea()), Rocket=color.rgb2gray(data.rocket()), Hubble=color.rgb2gray(data.hubble_deep_field()), Colorwheel=color.rgb2gray(data.colorwheel()),
                 Page=data.page(), Text=data.text(), Clock=data.clock(), Gravel=data.gravel(), Cell=data.cell())
    try: extra["Coffee"] = color.rgb2gray(data.coffee())
    except Exception: pass
    for k, v in extra.items():
        v = v.astype(float); v = v/255.0 if v.max() > 1.5 else v
        out[k] = np.clip(np.round(transform.resize(v, (M, M), anti_aliasing=True)*255), 0, 255).astype(np.uint8)
    return out
IMX = gray_set(); names = list(IMX); NK = 20; KEYS = [hashlib.sha256(b"HCC2 independent key %d" % i).digest() for i in range(NK)]
res = dict(images=names, n_keys=NK)
def pair(enc, im, rng_):
    i, j = rng_.integers(0, N, 2); im2 = im.copy(); im2[i, j] = (int(im2[i, j])+1) % 256; return im2
def boot(arr, nb=2000, seed=1):
    """arr: (keys, images, trials) -> hierarchical cluster bootstrap (resample keys, then images within a key); returns mean and 95% CI"""
    r = np.random.default_rng(seed); K_, I_, T_ = arr.shape; ms = np.empty(nb)
    for b in range(nb):
        ks = r.integers(0, K_, K_); tot = 0.0
        for k in ks: tot += arr[k, r.integers(0, I_, I_)].mean()
        ms[b] = tot/K_
    return float(arr.mean()), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))
# ---- 1. independent keys: fixed-nonce (one random nonce per key) and fresh-nonce experiments ----
def key_run(ki, fresh, T_):
    rr = np.random.default_rng(1000+ki+(500 if fresh else 0)); nn0 = RN(16); out = np.zeros((len(names), T_, 2))
    for ii, nm in enumerate(names):
        im = IMX[nm]; base = None if fresh else H.encrypt_core(im, KEYS[ki], nn0)
        for t in range(T_):
            im2 = pair(None, im, rr)
            if fresh: a = H.encrypt_core(im, KEYS[ki], RN(16)); b = H.encrypt_core(im2, KEYS[ki], RN(16))
            else: a = base; b = H.encrypt_core(im2, KEYS[ki], nn0)
            out[ii, t] = npcr_uaci(a, b)
    return out
def run_mode(fresh, T_):
    tag = "fresh" if fresh else "fixed"; allv = []
    for ki in range(NK): allv.append(ck(f"{tag}_key{ki}", lambda ki=ki: key_run(ki, fresh, T_)))
    return np.array(allv)                                           # (keys, images, trials, 2)
t0 = time.time(); modes = {}
for fresh, T_ in ((False, 8), (True, 4)):
    tag = "fresh" if fresh else "fixed"
    if time.time()-t0 > 200: print("time budget; rerun to continue", flush=True); break
    try: A_ = run_mode(fresh, T_)
    except KeyboardInterrupt: raise
    npc, uac = A_[..., 0], A_[..., 1]; pn = (npc >= npcr_crit); pu = (uac >= uaci_lo) & (uac <= uaci_hi)
    modes[tag] = dict(keys=NK, images=len(names), trials=int(npc.size), NPCR=boot(npc), UACI=boot(uac), NPCR_pass=boot(pn.astype(float)*100), UACI_pass=boot(pu.astype(float)*100), NPCR_min=float(npc.min()), UACI_range=[float(uac.min()), float(uac.max())],
                      NPCR_per_key_sd=float(npc.mean((1, 2)).std(ddof=1)))
    print(tag, modes[tag], flush=True)
res["independent_keys"] = modes
json.dump(res, open(f"{OUT}/results6.json", "w"), indent=1, default=float)
