"""Experiment set 2: affinity/CPA attacks, integrity, keystream randomness, reproducibility, timing, scaling, RGB, robustness."""
from common import *
import time, subprocess, ctypes, struct
from scipy.special import erfc, gammaincc
rng = np.random.default_rng(777)
IM = load(); NONCE0 = bytes(range(16)); res = {}
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
AESK = hashlib.sha256(b"aes key").digest()[:16]; IV = bytes(range(16))
def aes_cbc(img):
    e = Cipher(algorithms.AES(AESK), modes.CBC(IV)).encryptor(); return np.frombuffer(e.update(img.tobytes())+e.finalize(), np.uint8).reshape(img.shape)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
GCMN = bytes(range(12))
def aes_gcm(img): return np.frombuffer(AESGCM(AESK).encrypt(GCMN, img.tobytes(), None)[:-16], np.uint8).reshape(img.shape)
sol = H.Soleymani2014(N); par = H.Parida2025(N)
hcc_fixed = lambda im: H.encrypt_core(im, K, NONCE0)
hcc_fresh = lambda im: H.encrypt_core(im, K, RN(16))
# ---------- A. GF(2)-affinity: E(a)^E(b)^E(a^b)^E(0) == 0 ? ----------
def affinity(enc, trials=50):
    z = enc(np.zeros((N, N), np.uint8)); ok = 0
    for _ in range(trials):
        a = rng.integers(0, 256, (N, N), dtype=np.uint8); b = rng.integers(0, 256, (N, N), dtype=np.uint8)
        ok += bool(((enc(a) ^ enc(b) ^ enc(a ^ b) ^ z) == 0).all())
    return ok/trials*100
res["affinity_pct"] = {"Parida 2025": affinity(par.encrypt), "Soleymani 2014": affinity(sol.encrypt), "S0 (Guan-style)": affinity(H.s0_encrypt),
                       "AES-128-CBC": affinity(aes_cbc), "AES-128-GCM (fixed nonce)": affinity(aes_gcm), "HCC-2 (fixed nonce)": affinity(hcc_fixed)}
print(res["affinity_pct"], flush=True)
# ---------- B. chosen-plaintext attack (3 queries) on permute-then-XOR constructions ----------
idx = np.arange(N*N); LO = (idx & 255).astype(np.uint8).reshape(N, N); HI = (idx >> 8).astype(np.uint8).reshape(N, N)
def cpa_attack(enc, target):
    c0 = enc(np.zeros((N, N), np.uint8)); lo = enc(LO) ^ c0; hi = enc(HI) ^ c0
    src = (hi.ravel().astype(np.int64) << 8) | lo.ravel()
    rec = np.zeros(N*N, np.uint8); ok = src < N*N
    rec[src[ok]] = (enc(target) ^ c0).ravel()[ok]               # decrypt a target encrypted by the same oracle state
    return rec.reshape(N, N)
tgt = IM["Astronaut"]; out = {}
for nm, enc in {"S0 (Guan-style)": H.s0_encrypt, "Parida 2025": par.encrypt, "HCC-2 fixed nonce (nonce reuse)": hcc_fixed}.items():
    r = cpa_attack(enc, tgt); out[nm] = dict(pixels_recovered_pct=float((r == tgt).mean()*100), PSNR=psnr(r, tgt), queries=3)
# HCC-2 proper use: fresh nonce per query, target under yet another nonce
c0 = hcc_fresh(np.zeros((N, N), np.uint8)); lo = hcc_fresh(LO) ^ c0; hi = hcc_fresh(HI) ^ c0
src = (hi.ravel().astype(np.int64) << 8) | lo.ravel(); rec = np.zeros(N*N, np.uint8); ok = src < N*N
rec[src[ok]] = (hcc_fresh(tgt) ^ c0).ravel()[ok]
out["HCC-2 fresh nonce per query"] = dict(pixels_recovered_pct=float((rec.reshape(N, N) == tgt).mean()*100), PSNR=psnr(rec.reshape(N, N), tgt), queries=3)
res["cpa3"] = out; print(out, flush=True)
# ---------- B2. Soleymani 2014 full recovery by GF(2) linear algebra, N=16 (8*N*N+1 queries) ----------
def gf2_solve_all(cols, rhs_list):
    """cols: list of n int bitmasks (column j = image of unit vector j). Return solver for L x = rhs via Gauss-Jordan on ints."""
    n = len(cols); rows = [0]*n
    for j, col in enumerate(cols):
        for i in range(n):
            if (col >> i) & 1: rows[i] |= 1 << j
    aug = [(rows[i], 1 << i) for i in range(n)]                  # [L | I]
    for c in range(n):
        piv = next(i for i in range(c, n) if (aug[i][0] >> c) & 1); aug[c], aug[piv] = aug[piv], aug[c]
        for i in range(n):
            if i != c and (aug[i][0] >> c) & 1: aug[i] = (aug[i][0] ^ aug[c][0], aug[i][1] ^ aug[c][1])
    inv_rows = [a[1] for a in aug]                                # row i of L^{-1}
    return [sum(((bin(inv_rows[i] & r).count("1") & 1) << i) for i in range(n)) for r in rhs_list]
n16 = 16; s16 = H.Soleymani2014(n16); nb = n16*n16*8
def bits_of(img): return int.from_bytes(np.packbits(np.unpackbits(img.ravel())).tobytes(), "big")
def img_from_bits(v): return np.unpackbits(np.frombuffer(v.to_bytes(nb//8, "big"), np.uint8)).reshape(-1)
def to_img(bitvec_int):  # bit string -> image
    return np.packbits(img_from_bits(bitvec_int)).reshape(n16, n16)
z = s16.encrypt(np.zeros((n16, n16), np.uint8)); zb = bits_of(z)
cols = []
for j in range(nb):
    v = np.zeros(nb, np.uint8); v[j] = 1; e = np.packbits(v).reshape(n16, n16)
    cols.append(bits_of(s16.encrypt(e)) ^ zb)
# bit index j corresponds to big-endian position j in bit vector -> convert so that int bit i == string position (nb-1-i)
def flip(v): return int(format(v, f"0{nb}b")[::-1], 2)
cols_i = [flip(c) for c in cols]                                 # int-bit i <-> string position i
success = []
for _ in range(5):
    p = rng.integers(0, 256, (n16, n16), dtype=np.uint8); c = s16.encrypt(p)
    rhs = flip(bits_of(c) ^ zb); sol_i = gf2_solve_all(cols_i, [rhs])[0]
    rec = np.packbits(np.array([(sol_i >> i) & 1 for i in range(nb)], np.uint8)).reshape(n16, n16)
    success.append(bool((rec == p).all()))
res["soleymani_full_break_N16"] = dict(queries=nb+1, recovered_all=bool(all(success)), targets=len(success))
print(res["soleymani_full_break_N16"], flush=True)
# ---------- C. integrity ----------
img = IM["Cameraman"]; blob = H.seal(img, K, RN(16)); rej = 0; trials = 1000; regions = {"header": [0, 0], "ciphertext": [0, 0], "tag": [0, 0]}
for _ in range(trials):
    b = bytearray(blob); pos = int(rng.integers(0, len(b))); b[pos] ^= 1 << int(rng.integers(0, 8))
    reg = "header" if pos < 20 else ("tag" if pos >= len(b)-32 else "ciphertext"); regions[reg][1] += 1
    try: H.open_sealed(bytes(b), K)
    except Exception: rej += 1; regions[reg][0] += 1
trunc = 0
for cut in [1, 10, 100, 1000]:
    try: H.open_sealed(blob[:-cut], K)
    except Exception: trunc += 1
wrongkey = 0
for _ in range(20):
    k2 = bytearray(K); k2[int(rng.integers(0, 32))] ^= 1 << int(rng.integers(0, 8))
    try: H.open_sealed(blob, bytes(k2))
    except Exception: wrongkey += 1
acc = 0
for _ in range(200):
    c = aes_cbc(img).copy().ravel(); c[int(rng.integers(0, c.size))] ^= 1; acc += 1   # AES-CBC decrypt never fails on tampered ciphertext
gk = AESGCM(AESK); gb = gk.encrypt(GCMN, img.tobytes(), None); grej = 0
for _ in range(1000):
    b2 = bytearray(gb); b2[int(rng.integers(0, len(b2)))] ^= 1 << int(rng.integers(0, 8))
    try: gk.decrypt(GCMN, bytes(b2), None)
    except Exception: grej += 1
import struct as _st
hdr_tests = {}
for lab, bl in {"N=65535 (unsupported size)": _st.pack(">BHB", 1, 65535, 2)+bytes(16)+bytes(100), "R=255 rounds": _st.pack(">BHB", 1, 256, 255)+bytes(16)+bytes(256*256+32),
                "valid size, forged tag (N=4096)": _st.pack(">BHB", 1, 4096, 2)+bytes(16)+bytes(4096*4096)+bytes(32), "wrong length": blob[:-5], "empty": b""}.items():
    t0 = time.perf_counter()
    try: H.open_sealed(bl, K); out = "ACCEPTED"
    except Exception as e_: out = "rejected: " + str(e_)
    hdr_tests[lab] = dict(result=out, ms=(time.perf_counter()-t0)*1000)
res["header_validation"] = hdr_tests; print(hdr_tests, flush=True)
res["integrity_gcm_rejected"] = grej
res["integrity"] = dict(trials=trials, rejected=rej, by_region=regions, truncations_rejected=f"{trunc}/4", wrong_key_rejected=f"{wrongkey}/20",
                        unauthenticated_schemes_accept_tampering="Parida, Soleymani, S0, AES-CBC: 100% (no integrity check)")
print(res["integrity"], flush=True)
# ---------- D. keystream and ciphertext randomness (NIST SP 800-22 subset, alpha=0.01) ----------
def bits(b): return np.unpackbits(np.frombuffer(bytes(b), np.uint8)).astype(np.int8)
def t_monobit(x): n = len(x); s = abs(int((2*x-1).sum())); return erfc(s/np.sqrt(n)/np.sqrt(2))
def t_runs(x):
    n = len(x); pi = x.mean()
    if abs(pi-0.5) >= 2/np.sqrt(n): return 0.0
    v = 1+int((x[1:] != x[:-1]).sum()); return erfc(abs(v-2*n*pi*(1-pi))/(2*np.sqrt(2*n)*pi*(1-pi)))
def t_block(x, M=128):
    nb = len(x)//M; pi = x[:nb*M].reshape(nb, M).mean(1); chi = 4*M*((pi-0.5)**2).sum(); return gammaincc(nb/2, chi/2)
def t_byte_chi2(b):
    from scipy.stats import chi2 as c2
    o = np.bincount(np.frombuffer(bytes(b), np.uint8), minlength=256); e = len(b)/256; return float(c2.sf(((o-e)**2/e).sum(), 255))
def t_serial(b):
    a = np.frombuffer(bytes(b), np.uint8).astype(float); r = np.corrcoef(a[:-1], a[1:])[0, 1]; z = r*np.sqrt(len(a)-1); return float(erfc(abs(z)/np.sqrt(2)))
TESTS = {"monobit": lambda b: t_monobit(bits(b)), "runs": lambda b: t_runs(bits(b)), "block-frequency": lambda b: t_block(bits(b)),
         "byte chi-square": t_byte_chi2, "lag-1 serial correlation": t_serial}
def rand_report(gen, n=100):
    pv = {k: [] for k in TESTS}
    for _ in range(n):
        b = gen()
        for k, f in TESTS.items(): pv[k].append(float(f(b)))
    return {k: dict(pass_pct=float((np.array(v) >= 0.01).mean()*100), mean_p=float(np.mean(v))) for k, v in pv.items()}
def hcc_keystream():
    rd = H._prepare(K, RN(16), N, 2, "full", "chen"); return np.concatenate([rd[0]["k1"], rd[0]["k2"], rd[1]["k1"], rd[1]["k2"]]).tobytes()
res["random_keystream"] = rand_report(hcc_keystream)
res["random_cipher_zero_image"] = rand_report(lambda: hcc_fresh(np.zeros((N, N), np.uint8)).tobytes())
res["random_cipher_cameraman"] = rand_report(lambda: hcc_fresh(IM["Cameraman"]).tobytes())
print(res["random_keystream"], flush=True)
# ---------- E. numerical reproducibility across builds ----------
here = os.path.dirname(os.path.abspath(__file__)); bd = f"{OUT}/builds"; os.makedirs(bd, exist_ok=True)
flags = {"O0": "-O0 -ffp-contract=off", "O2 (reference)": "-O2 -ffp-contract=off", "O3 native": "-O3 -march=native -ffp-contract=off",
         "O2 native FMA contraction": "-O2 -march=native -ffp-contract=fast", "O3 fast-math": "-O3 -march=native -ffast-math"}
def lib_at(path):
    l = ctypes.CDLL(path); u8 = ctypes.POINTER(ctypes.c_uint8)
    l.chen_stream.argtypes = [ctypes.c_double]*4 + [ctypes.c_int]*3 + [u8]; return l
def pyref(x0, y0, z0, n):
    a, b, c = 35.0, 3.0, 28.0; h = 0.005
    def f(x, y, z): return a*(y-x), (c-a)*x - x*z + c*y, x*y - b*z
    def step(x, y, z):
        k1 = f(x, y, z); k2 = f(x+0.5*h*k1[0], y+0.5*h*k1[1], z+0.5*h*k1[2]); k3 = f(x+0.5*h*k2[0], y+0.5*h*k2[1], z+0.5*h*k2[2])
        k4 = f(x+h*k3[0], y+h*k3[1], z+h*k3[2]); return (x+h*(k1[0]+2*k2[0]+2*k3[0]+k4[0])/6.0, y+h*(k1[1]+2*k2[1]+2*k3[1]+k4[1])/6.0, z+h*(k1[2]+2*k2[2]+2*k3[2]+k4[2])/6.0)
    import math
    qq = lambda v: int(math.floor(abs(v)*1e8)) & 255
    s = (x0, y0, z0)
    for _ in range(2000): s = step(*s)
    o = []
    for _ in range(n):
        s = step(*s); s = step(*s); o.append((qq(s[0])+qq(s[1])+qq(s[2])) & 255)
    return np.array(o, np.uint8)
repro = {}; seeds = [H.key_schedule(K, RN(16), N, 2)[0] for _ in range(3)]
repro_paths = {}
for nm, fl in flags.items():
    so = f"{bd}/lib_{nm.replace(' ', '_').replace('(', '').replace(')', '')}.so"; subprocess.run(f"gcc {fl} -shared -fPIC -o {so} {here}/chaos2.c -lm", shell=True, check=True); repro_paths[nm] = so
def cs(path, s, n):
    l = lib_at(path); out = np.empty(n, np.uint8); l.chen_stream(s["x0"], s["y0"], s["z0"], 0.005, 2000, 2, n, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))); return out
for nm, so in repro_paths.items():
    r = []
    for s in seeds:
        a = cs(repro_paths["O2 (reference)"], s, 65536); b = cs(so, s, 65536); d = np.nonzero(a != b)[0]; r.append(int(d[0]) if len(d) else -1)
    repro[nm] = dict(first_divergence_byte_per_seed=r, identical=all(x == -1 for x in r))
pr = []
for s in seeds[:2]:
    a = cs(repro_paths["O2 (reference)"], s, 4000); b = pyref(s["x0"], s["y0"], s["z0"], 4000); d = np.nonzero(a != b)[0]; pr.append(int(d[0]) if len(d) else -1)
repro["pure-Python float reference (4000 bytes)"] = dict(first_divergence_byte_per_seed=pr, identical=all(x == -1 for x in pr))
res["reproducibility"] = repro; print(repro, flush=True)
res["cpu_has_fma"] = "fma" in open("/proc/cpuinfo").read()
# ---------- F. seed resolution ----------
s0_ = H.key_schedule(K, NONCE0, N, 2)[0]; base = H.chen_stream(s0_["x0"], s0_["y0"], s0_["z0"], 65536); sr = {}
for eps in [1e-10, 1e-12, 1e-13, 1e-14, 1e-15, 1e-16]:
    v = []
    for coord in ("x0", "y0", "z0"):
        sd = dict(s0_); sd[coord] += eps; v.append(float((H.chen_stream(sd["x0"], sd["y0"], sd["z0"], 65536) != base).mean()*100))
    sr[str(eps)] = v
res["seed_resolution_pct_bytes_changed(x0,y0,z0)"] = sr; print(sr, flush=True)
# ---------- G. timing & scaling ----------
def timeit(f, rep=30):
    f(); t = []
    for _ in range(rep): s = time.perf_counter(); f(); t.append((time.perf_counter()-s)*1000)
    return float(np.mean(t)), float(np.std(t, ddof=1))
tim = {}
for NN in (256, 512):
    im = load(NN)["Cameraman"]; sl = H.Soleymani2014(NN) if NN == 256 else None; row = {}
    def fresh_enc(): H._acm_cache.clear(); return H.encrypt_core(im, K, RN(16))
    nn = RN(16); cc = H.encrypt_core(im, K, nn)
    row["HCC-2 encrypt (fresh nonce, incl. key schedule)"] = timeit(fresh_enc)
    row["HCC-2 decrypt (core)"] = timeit(lambda: (H._acm_cache.clear(), H.decrypt_core(cc, K, nn))[1])
    bl = H.seal(im, K, RN(16)); row["HCC-2 seal (encrypt+MAC)"] = timeit(lambda: (H._acm_cache.clear(), H.seal(im, K, RN(16)))[1]); row["HCC-2 open (verify+decrypt)"] = timeit(lambda: (H._acm_cache.clear(), H.open_sealed(bl, K))[1])
    row["S0 ACM+Chen XOR"] = timeit(lambda: H.s0_encrypt(im)); pp = H.Parida2025(NN); row["Parida 2025"] = timeit(lambda: pp.encrypt(im))
    ss = H.Soleymani2014(NN); row["Soleymani 2014 (p=3, key setup excluded)"] = timeit(lambda: ss.encrypt(im))
    row["AES-128-CBC"] = timeit(lambda: aes_cbc(im)); row["AES-128-GCM"] = timeit(lambda: aes_gcm(im))
    tim[str(NN)] = row; print(NN, row, flush=True)
res["timing_ms"] = tim
# ---------- H. robustness (unauthenticated core decrypt) ----------
im = IM["Cameraman"]; rob = {}
encs = {"S0": (H.s0_encrypt, H.s0_decrypt), "Parida 2025": (par.encrypt, par.decrypt), "Soleymani 2014": (sol.encrypt, sol.decrypt),
        "HCC-2": (lambda x: H.encrypt_core(x, K, NONCE0), lambda c: H.decrypt_core(c, K, NONCE0))}
for nm, (e, d) in encs.items():
    c = e(im); c1 = c.copy(); m = rng.random(c.shape); c1[m < 0.005] = 0; c1[(m >= 0.005) & (m < 0.01)] = 255
    c2 = c.copy(); c2[96:160, 96:160] = 0
    rob[nm] = dict(salt_pepper_1pct_PSNR=psnr(d(c1), im), block_64x64_PSNR=psnr(d(c2), im))
res["robustness"] = rob; print(rob, flush=True)
# ---------- I. RGB extension ----------
rgb = transform.resize(data.astronaut(), (N, N), anti_aliasing=True); rgb = np.clip(np.round(rgb*255), 0, 255).astype(np.uint8)
nonce = RN(16); chans = [H.encrypt_core(rgb[:, :, c], K, hashlib.sha256(nonce + bytes([c])).digest()[:16]) for c in range(3)]
dec = np.stack([H.decrypt_core(chans[c], K, hashlib.sha256(nonce + bytes([c])).digest()[:16]) for c in range(3)], 2)
res["rgb"] = dict(lossless=bool((dec == rgb).all()), entropy=[entropy(c) for c in chans], corr_H=[corr(c, "H") for c in chans],
                  plain_entropy=[entropy(rgb[:, :, c]) for c in range(3)])
json.dump(res, open(f"{OUT}/results2.json", "w"), indent=1); print("done")
