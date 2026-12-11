"""Experiment set 1: statistics, differential (NPCR/UACI), ablation, key and nonce sensitivity."""
from common import *
import csv, time, ctypes, pickle
SEED = 20261208
rng = np.random.default_rng(SEED)
def ck(name, fn):
    """Checkpoint: each section is computed once and cached, so the script can be resumed after an interruption.
    Every section re-seeds its random sources from its own name, so results do not depend on resume points."""
    global rng
    p = f"{OUT}/ck_{name}.pkl"
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    sd = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16); rng = np.random.default_rng(sd); reseed(sd)
    v = fn(); pickle.dump(v, open(p, "wb")); return v
IM = load(); IM["Zeros"] = np.zeros((N, N), np.uint8)
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
AESK = hashlib.sha256(b"aes key").digest()[:16]; IV = bytes(range(16))
def aes_cbc(img):
    e = Cipher(algorithms.AES(AESK), modes.CBC(IV)).encryptor(); return np.frombuffer(e.update(img.tobytes())+e.finalize(), np.uint8).reshape(img.shape)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
GCMN = bytes(range(12))
def aes_gcm(img): return np.frombuffer(AESGCM(AESK).encrypt(GCMN, img.tobytes(), None)[:-16], np.uint8).reshape(img.shape)
sol = H.Soleymani2014(N); par = H.Parida2025(N); NONCE0 = bytes(range(16))
def hcc(R=2, diff="full", acm=True, stream="chen", fresh=False):
    return lambda im: H.encrypt_core(im, K, RN(16) if fresh else NONCE0, R, diff, acm, stream)
SCHEMES = {                                   # name -> encrypt (deterministic unless 'fresh')
    "Parida 2025 (Tinkerbell LSB + ACM)": par.encrypt,
    "Soleymani 2014 (Henon + ACM, p=3)": sol.encrypt,
    "S0: ACM + Chen XOR (Guan-style)": H.s0_encrypt,
    "AES-128-CBC (fixed IV)": aes_cbc,
    "AES-128-GCM (fixed nonce)": aes_gcm,
    "HCC-2 (R=2, fixed nonce)": hcc(),
}
ABL = {
    "HCC-2 full (R=2)": hcc(),
    "R=1": hcc(R=1), "R=3": hcc(R=3),
    "add-XOR chain, no S-box (R=2)": hcc(diff="lin"),
    "no diffusion (ACM+XOR, R=2)": hcc(diff="xor"),
    "forward-only diffusion (R=2)": hcc(diff="fwd"),
    "no ACM (diffusion only, R=2)": hcc(acm=False),
    "Logistic keystream (R=2)": hcc(stream="logistic"),
}
ALL = {**SCHEMES, **{k: v for k, v in ABL.items() if k not in ("HCC-2 full (R=2)",)}}
res = dict(ideal=ideal, images=list(IM))
# ---- 1. statistics (ciphertext of every image) ----
def _stat():
    stat = {"Plaintext": {}}
    for nm, im in IM.items(): stat["Plaintext"][nm] = dict(entropy=entropy(im), chi2=chi2(im), **{d: corr(im, d) for d in "HVD"})
    for s, f in {**SCHEMES, "HCC-2 (fresh nonce)": hcc(fresh=True)}.items():
        stat[s] = {nm: (lambda c: dict(entropy=entropy(c), chi2=chi2(c), **{d: corr(c, d) for d in "HVD"}))(f(im)) for nm, im in IM.items()}
    return stat
res["stat"] = ck("stat", _stat)
# ---- 2. differential: +1 change at one random pixel, 100 per image (800 trials) ----
def diff_trials(enc, im, n=100, pos=None):
    base = enc(im); out = []
    for k in range(n):
        i, j = (rng.integers(0, N, 2) if pos is None else pos)
        im2 = im.copy(); im2[i, j] = (int(im2[i, j]) + 1) % 256
        c2 = enc(im2); a, b = npcr_uaci(base, c2); out.append((a, b, bitdiff(base, c2)))
    return np.array(out)
rows = []; diff = {}
DIFFS = {**ALL, "HCC-2 (fresh nonce each call)": hcc(fresh=True)}
def _scheme_trials(f):
    out = {}
    for nm, im in IM.items():
        if nm == "Zeros": continue
        out[nm] = diff_trials(f, im)
    return out
for s_, f in DIFFS.items():
    T = ck("diff_" + hashlib.md5(s_.encode()).hexdigest()[:8], lambda f=f: _scheme_trials(f)); allv = []
    for nm, v in T.items():
        allv.append(v)
        for a_, b_, c_ in v: rows.append((s_, nm, a_, b_, c_))
    v = np.vstack(allv); pn = (v[:, 0] >= npcr_crit); pu = (v[:, 1] >= uaci_lo) & (v[:, 1] <= uaci_hi)
    mN, hN = ci95(v[:, 0]); mU, hU = ci95(v[:, 1]); mB, hB = ci95(v[:, 2])
    diff[s_] = dict(trials=len(v), NPCR=mN, NPCR_ci=hN, UACI=mU, UACI_ci=hU, bits=mB, bits_ci=hB,
                   NPCR_pass=float(pn.mean()*100), UACI_pass=float(pu.mean()*100), NPCR_min=float(v[:, 0].min()), UACI_min=float(v[:, 1].min()), UACI_max=float(v[:, 1].max()))
    print(s_, {k: round(x, 4) if isinstance(x, float) else x for k, x in diff[s_].items()}, flush=True)
res["diff"] = diff
with open(f"{OUT}/differential_trials.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["scheme", "image", "NPCR", "UACI", "bits_changed_pct"]); w.writerows(rows)
# worst-case positions (first / last pixel) for ablation of diffusion rounds
def _wc():
    wc = {}
    for s_ in ["R=1", "HCC-2 full (R=2)", "R=3", "add-XOR chain, no S-box (R=2)"]:
        f = ABL[s_]; r = {}
        for lab, pos in [("first pixel", (0, 0)), ("last pixel", (N-1, N-1)), ("centre", (N//2, N//2))]:
            v = np.vstack([diff_trials(f, im, 20, pos) for nm, im in IM.items() if nm != "Zeros"])
            r[lab] = dict(NPCR=float(v[:, 0].mean()), NPCR_min=float(v[:, 0].min()), UACI=float(v[:, 1].mean()))
        wc[s_] = r
    return wc
wc = ck("wc", _wc)
res["worst_case_positions"] = wc; print(wc, flush=True)
# ---- 3. key sensitivity ----
def _key():
    ks = {}
    im = IM["Cameraman"]; base = H.encrypt_core(im, K, NONCE0)
    v = []; vd = []
    for k in range(200):
        K2 = bytearray(K); bit = int(rng.integers(0, 256)); K2[bit//8] ^= 1 << (bit % 8); K2 = bytes(K2)
        c2 = H.encrypt_core(im, K2, NONCE0); v.append(npcr_uaci(base, c2)); d2 = H.decrypt_core(base, K2, NONCE0)
        vd.append((npcr_uaci(d2, im)[0], psnr(d2, im)))
    v = np.array(v); vd = np.array(vd)
    ks["HCC-2 master key, 1 flipped bit, encryption (200 flips)"] = dict(NPCR=float(v[:, 0].mean()), UACI=float(v[:, 1].mean()), NPCR_min=float(v[:, 0].min()))
    ks["HCC-2 wrong key (1 bit) decrypt: pixel mismatch % / PSNR dB"] = dict(mismatch=float(vd[:, 0].mean()), PSNR=float(vd[:, 1].mean()))
    def perturb(name, mk):
        out = {}
        for eps in [1e-10, 1e-13, 1e-14, 1e-15, 1e-16]:
            c1, c2 = mk(0.0), mk(eps); out[str(eps)] = float(npcr_uaci(c1, c2)[0])
        ks[name] = out
    perturb("Soleymani x0 + eps: NPCR %", lambda e: H.Soleymani2014(N, x0=1.21000001+e, y0=0.36000001).encrypt(im))
    perturb("Parida x0 + eps: NPCR %", lambda e: H.Parida2025(N, x0=-0.72+e).encrypt(im))
    perturb("S0 Chen x0 + eps: NPCR %", lambda e: H.s0_encrypt(im, dict(H.S0_KEY, x0=0.3+e)))
    
    return ks
ks = ck("key", _key)
res["key"] = ks
# ---- 4. nonce: same image, 100 nonces ----
reseed(4); rng = np.random.default_rng(4); im = IM["Cameraman"]
cs = [H.encrypt_core(im, K, RN(16)) for _ in range(100)]
pr = [npcr_uaci(cs[i], cs[j]) for i in range(100) for j in range(i+1, 100) if (i+j) % 7 == 0]
pr = np.array(pr); res["nonce"] = dict(pairs=len(pr), NPCR=float(pr[:, 0].mean()), UACI=float(pr[:, 1].mean()), NPCR_min=float(pr[:, 0].min()),
    identical_fixed_nonce_S0=bool((H.s0_encrypt(im) == H.s0_encrypt(im)).all()), identical_fixed_nonce_HCC2=bool((H.encrypt_core(im, K, NONCE0) == H.encrypt_core(im, K, NONCE0)).all()),
    identical_pairs_fresh=int(sum((cs[i] == cs[j]).all() for i in range(100) for j in range(i+1, 100))))
# ---- 5. correctness over all images ----
res["lossless"] = {nm: bool((H.open_sealed(H.seal(i2, K, RN(16)), K) == i2).all()) for nm, i2 in IM.items()}
res["lossless_baselines"] = dict(soleymani=all((sol.decrypt(sol.encrypt(i2)) == i2).all() for i2 in IM.values()),
    parida=all((par.decrypt(par.encrypt(i2)) == i2).all() for i2 in IM.values()), s0=all((H.s0_decrypt(H.s0_encrypt(i2)) == i2).all() for i2 in IM.values()))

# ---- 6. other image sizes (fixed key, fresh nonce per encryption, 20 one-pixel trials per image, 4 images) ----
from scipy.stats import norm as _n
def crit(M):
    n = M*M; npc = (255-_n.ppf(0.95)*np.sqrt(255/n))/256*100; mu_ = 257/(3*256); v_ = 257*(255*255+2*255+3)/(18*256**2*255*n)
    return npc, (mu_-_n.ppf(0.975)*np.sqrt(v_))*100, (mu_+_n.ppf(0.975)*np.sqrt(v_))*100
def _sizes():
    sizes = {}
    for M in (128, 512):
        ims = {k: v for k, v in list(load(M).items())[:4]}; nc, ul, uh = crit(M); v = []
        for nm, im2 in ims.items():
            for _ in range(20):
                i, j = rng.integers(0, M, 2); im3 = im2.copy(); im3[i, j] = (int(im3[i, j])+1) % 256
                nn = RN(16); a = H.encrypt_core(im2, K, nn); b = H.encrypt_core(im3, K, nn); p_, q_ = npcr_uaci(a, b); v.append((p_, q_))
        v = np.array(v); sizes[str(M)] = dict(trials=len(v), NPCR=float(v[:, 0].mean()), UACI=float(v[:, 1].mean()), NPCR_pass=float((v[:, 0] >= nc).mean()*100), UACI_pass=float(((v[:, 1] >= ul) & (v[:, 1] <= uh)).mean()*100), NPCR_crit=nc, UACI_band=[ul, uh], NPCR_min=float(v[:, 0].min()))
    return sizes
res["sizes"] = ck("sizes", _sizes); print("sizes", res["sizes"], flush=True)
json.dump(res, open(f"{OUT}/results1.json", "w"), indent=1); print("done")
