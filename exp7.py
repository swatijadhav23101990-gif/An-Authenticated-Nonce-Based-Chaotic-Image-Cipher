"""Experiment set 7 (response to review, part 2): headline CI by cluster bootstrap, nonce-reuse differential uniformity, related nonces,
integer-keystream ablation, enc/dec timing with breakdown, extended statistics, RGB set. -> results7.json"""
from common import *
import time, csv, math, struct
from scipy.stats import chi2 as C2
from skimage import data, color, transform
import exp6helpers as X
res = {}; reseed(707); rng = np.random.default_rng(707); IMX = X.gray_set(); names = list(IMX)
which = sys.argv[1] if len(sys.argv) > 1 else "all"
part = lambda n: which in ("all", n)
if part("a"):
    # headline 800-trial result: cluster bootstrap over the 8 images (100 trials each), one key
    rows = list(csv.DictReader(open(f"{OUT}/differential_trials.csv"))); out = {}
    for sch in ["HCC-2 (R=2, fixed nonce)", "HCC-2 (fresh nonce each call)"]:
        g = {}
        for r in rows:
            if r["scheme"] == sch: g.setdefault(r["image"], []).append((float(r["NPCR"]), float(r["UACI"])))
        a = np.array([g[k] for k in g]); r_ = np.random.default_rng(5); nb = 4000; mn = np.empty((nb, 2))
        for b in range(nb): mn[b] = a[r_.integers(0, len(a), len(a))].mean((0, 1))
        out[sch] = dict(images=len(a), NPCR=[float(a[..., 0].mean()), *np.percentile(mn[:, 0], [2.5, 97.5]).tolist()], UACI=[float(a[..., 1].mean()), *np.percentile(mn[:, 1], [2.5, 97.5]).tolist()])
    res["headline_cluster_bootstrap"] = out; print(out, flush=True)
if part("b"):
    # nonce reuse: distribution of ciphertext differences for one-pixel plaintext changes (fixed key and nonce)
    nn = bytes(range(16)); pairs = 0; hs = np.zeros(256); hx = np.zeros(256); pv_s = []; pv_x = []
    for nm in names:
        for _ in range(2):
            im = IMX[nm]; i, j = rng.integers(0, N, 2); im2 = im.copy(); im2[i, j] = (int(im2[i, j])+1) % 256
            a = H.encrypt_core(im, K, nn); b = H.encrypt_core(im2, K, nn)
            ds = np.bincount(((a.astype(int)-b.astype(int)) % 256).ravel(), minlength=256); dx = np.bincount((a ^ b).ravel(), minlength=256); e = a.size/256
            hs += ds; hx += dx; pairs += 1; pv_s.append(float(C2.sf(((ds-e)**2/e).sum(), 255))); pv_x.append(float(C2.sf(((dx-e)**2/e).sum(), 255)))
    E = hs.sum()/256
    res["nonce_reuse_difference_uniformity"] = dict(pairs=pairs, positions_per_pair=N*N, chi2_add_diff_pooled=float(((hs-E)**2/E).sum()), p_add=float(C2.sf(((hs-E)**2/E).sum(), 255)),
        chi2_xor_diff_pooled=float(((hx-E)**2/E).sum()), p_xor=float(C2.sf(((hx-E)**2/E).sum(), 255)), share_pairs_p_below_0_01_add=float((np.array(pv_s) < 0.01).mean()*100), share_pairs_p_below_0_01_xor=float((np.array(pv_x) < 0.01).mean()*100))
    print(res["nonce_reuse_difference_uniformity"], flush=True)
    # related nonces: same key and image, nonces differing in one bit
    v = []
    for _ in range(100):
        n1 = bytearray(RN(16)); n2 = bytearray(n1); bit = int(rng.integers(0, 128)); n2[bit//8] ^= 1 << (bit % 8)
        im = IMX[names[int(rng.integers(0, len(names)))]]; v.append(npcr_uaci(H.encrypt_core(im, K, bytes(n1)), H.encrypt_core(im, K, bytes(n2))))
    v = np.array(v); res["related_nonce_1bit"] = dict(pairs=100, NPCR=float(v[:, 0].mean()), UACI=float(v[:, 1].mean()), NPCR_min=float(v[:, 0].min()))
    print(res["related_nonce_1bit"], flush=True)
if part("c"):
    # integer keystream (AES-CTR) replacing the Chen system: same 800-trial protocol (fixed key, fixed nonce)
    nn = bytes(range(16)); base_ims = {k: IMX[k] for k in list(IMX)[:8]}; vals = {"chen": [], "aesctr": []}
    for stream in vals:
        for nm, im in base_ims.items():
            base = H.encrypt_core(im, K, nn, stream=stream)
            for _ in range(100):
                i, j = rng.integers(0, N, 2); im2 = im.copy(); im2[i, j] = (int(im2[i, j])+1) % 256; vals[stream].append(npcr_uaci(base, H.encrypt_core(im2, K, nn, stream=stream)))
    out = {}
    for s_, v in vals.items():
        v = np.array(v); m1, h1 = ci95(v[:, 0]); m2, h2 = ci95(v[:, 1]); out[s_] = dict(NPCR=m1, NPCR_ci=h1, UACI=m2, UACI_ci=h2, NPCR_pass=float((v[:, 0] >= npcr_crit).mean()*100), UACI_pass=float(((v[:, 1] >= uaci_lo) & (v[:, 1] <= uaci_hi)).mean()*100), NPCR_min=float(v[:, 0].min()))
    ok = bool((H.decrypt_core(H.encrypt_core(IMX["Cameraman"], K, nn, stream="aesctr"), K, nn, stream="aesctr") == IMX["Cameraman"]).all())
    res["integer_keystream_ablation"] = dict(results=out, roundtrip=ok); print(res["integer_keystream_ablation"], flush=True)
if part("d"):
    # timing: encryption and decryption separately, fresh nonce (key schedule included), median / IQR / 95% CI, throughput, breakdown
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    AESK = hashlib.sha256(b"aes key").digest()[:16]
    def stats(fn, rep):
        fn(); t = []
        for _ in range(rep): s = time.perf_counter(); fn(); t.append((time.perf_counter()-s)*1000)
        t = np.array(t); return dict(median=float(np.median(t)), q1=float(np.percentile(t, 25)), q3=float(np.percentile(t, 75)), mean=float(t.mean()), ci95=float(1.96*t.std(ddof=1)/np.sqrt(len(t))), reps=rep)
    tim = {}
    for M, rep in ((256, 25), (512, 15), (1024, 8), (2048, 4)):
        im = load(M)["Cameraman"] if M <= 512 else np.clip(np.round(transform.resize(load(512)["Cameraman"].astype(float)/255, (M, M))*255), 0, 255).astype(np.uint8)
        nn = RN(16); c = H.encrypt_core(im, K, nn); g = AESGCM(AESK); gn = bytes(12); raw = im.tobytes(); gc = g.encrypt(gn, raw, None)
        def enc(): H._acm_cache.clear(); return H.encrypt_core(im, K, RN(16))
        def dec(): H._acm_cache.clear(); return H.decrypt_core(c, K, nn)
        row = {"HCC-2 encrypt": stats(enc, rep), "HCC-2 decrypt": stats(dec, rep),
               "AES-128-GCM encrypt": stats(lambda: AESGCM(AESK).encrypt(gn, raw, None), rep*4), "AES-128-GCM decrypt": stats(lambda: AESGCM(AESK).decrypt(gn, gc, None), rep*4),
               "AES-128-CBC encrypt": stats(lambda: Cipher(algorithms.AES(AESK), modes.CBC(bytes(16))).encryptor().update(raw), rep*4)}
        # breakdown of HCC-2 encryption
        def t_(f, r=rep):
            f(); a = []
            for _ in range(r): s = time.perf_counter(); f(); a.append((time.perf_counter()-s)*1000)
            return float(np.median(a))
        nn2 = RN(16); H._acm_cache.clear(); ks_ = t_(lambda: H.key_schedule(K, nn2, M, 2)); seed = H.key_schedule(K, nn2, M, 2)[0]
        chen = t_(lambda: H.chen_stream(seed["x0"], seed["y0"], seed["z0"], 4*M*M+4096)); rounds = H._prepare(K, nn2, M, 2, "full", "chen")
        dif = t_(lambda: [H._round_forward(im, rp, rp["k1"], rp["k2"], "full") for rp in rounds]); acm = t_(lambda: [H.acm_perm(im, rp["a"], rp["b"], rp["t"]) for rp in rounds])
        row["breakdown_median_ms"] = dict(key_schedule_incl_period_screen=ks_, chen_keystream_C=chen, diffusion_C=dif, acm_numpy=acm)
        for k_, v_ in list(row.items()):
            if isinstance(v_, dict) and "median" in v_: v_["MBps_median"] = M*M/1e6/(v_["median"]/1000)
        tim[str(M)] = row; print(M, {k: round(v["median"], 3) for k, v in row.items() if "median" in v}, row["breakdown_median_ms"], flush=True)
    res["timing_enc_dec"] = tim
if part("e"):
    # extended statistics on 18 gray images (fresh nonce) and an RGB set
    st = {}
    for nm, im in IMX.items():
        c = H.encrypt_core(im, K, RN(16)); st[nm] = dict(entropy=entropy(c), chi2=chi2(c), H=corr(c, "H"), V=corr(c, "V"), D=corr(c, "D"), plain_entropy=entropy(im))
    res["extended_gray_stats"] = dict(per_image=st, n=len(st), chi2_pass=int(sum(v["chi2"] < 293.25 for v in st.values())), mean_entropy=float(np.mean([v["entropy"] for v in st.values()])), max_abs_corr=float(max(abs(v[k]) for v in st.values() for k in "HVD")))
    rgbs = dict(Astronaut=data.astronaut(), Chelsea=data.chelsea(), Rocket=data.rocket(), Hubble=data.hubble_deep_field(), Colorwheel=data.colorwheel(), Retina=data.retina(), IHC=data.immunohistochemistry())
    try: rgbs["Coffee"] = data.coffee()
    except Exception: pass
    ro = {}
    for nm, v in rgbs.items():
        v = v[..., :3]; r_ = np.clip(np.round(transform.resize(v.astype(float)/255, (N, N), anti_aliasing=True)*255), 0, 255).astype(np.uint8); nn = RN(16)
        ch = [H.encrypt_core(r_[:, :, c], K, hashlib.sha256(nn+bytes([c])).digest()[:16]) for c in range(3)]
        dec = np.stack([H.decrypt_core(ch[c], K, hashlib.sha256(nn+bytes([c])).digest()[:16]) for c in range(3)], 2)
        ro[nm] = dict(lossless=bool((dec == r_).all()), entropy=[entropy(x) for x in ch], max_abs_corr=float(max(abs(corr(x, d)) for x in ch for d in "HVD")))
    res["rgb_set"] = dict(images=ro, n=len(ro), all_lossless=all(v["lossless"] for v in ro.values()), min_entropy=float(min(min(v["entropy"]) for v in ro.values())), max_abs_corr=float(max(v["max_abs_corr"] for v in ro.values())))
    print({k: v for k, v in res["rgb_set"].items() if k != "images"}, res["extended_gray_stats"]["chi2_pass"], res["extended_gray_stats"]["max_abs_corr"], flush=True)
if part("f"):
    # numerical reproducibility with 20 seeds (review: only three seeds were used before)
    import subprocess, ctypes
    here = os.path.dirname(os.path.abspath(__file__)); bd = f"{OUT}/builds"; os.makedirs(bd, exist_ok=True)
    flags = {"O0": "-O0 -ffp-contract=off", "O2 (reference)": "-O2 -ffp-contract=off", "O3 native": "-O3 -march=native -ffp-contract=off", "O2 native FMA contraction": "-O2 -march=native -ffp-contract=fast", "O3 fast-math": "-O3 -march=native -ffast-math"}
    libs = {}
    for nm, fl in flags.items():
        so = f"{bd}/lib7_{abs(hash(nm))}.so"; subprocess.run(f"gcc {fl} -shared -fPIC -o {so} {here}/chaos2.c -lm", shell=True, check=True); libs[nm] = so
    def cs(path, sd, n):
        l = ctypes.CDLL(path); u8 = ctypes.POINTER(ctypes.c_uint8); l.chen_stream.argtypes = [ctypes.c_double]*4 + [ctypes.c_int]*3 + [u8]
        out = np.empty(n, np.uint8); l.chen_stream(sd["x0"], sd["y0"], sd["z0"], 0.005, 2000, 2, n, out.ctypes.data_as(u8)); return out
    seeds = [H.key_schedule(K, RN(16), 256, 2)[0] for _ in range(20)]; out = {}
    for nm, so in libs.items():
        div = []
        for sd in seeds:
            a = cs(libs["O2 (reference)"], sd, 65536); b = cs(so, sd, 65536); d = np.nonzero(a != b)[0]; div.append(int(d[0]) if len(d) else -1)
        out[nm] = dict(seeds=len(seeds), identical_seeds=int(sum(x == -1 for x in div)), first_divergence=sorted(set(div))[:5])
    res["reproducibility_20_seeds"] = out; print(out, flush=True)
fn = f"{OUT}/results7_{which}.json"; json.dump(res, open(fn, "w"), indent=1, default=float); print("done", which)
