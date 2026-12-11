"""Audit experiments added in revision: ACM parameter selection (exact periods), supported sizes, S-box bias,
exhaustive integrity, header parsing cost, and the attack baseline. Writes results5.json."""
from common import *
import time, math, struct
reseed(505); rng = np.random.default_rng(505); res = {}; IM = load(); im = IM["Cameraman"]
# ---- A. ACM parameter audit, N = 256 ----
def exact_period(a, b, t, N): o = H.matrix_order(a, b, N); return o // math.gcd(o, t)
def fixed_frac(a, b, t, N): return float((H.acm_map(N, a, b, t) == np.arange(N*N)).mean())
def draw_params(N, accept, nonces=300):
    recs = []; draws = 0; ident = np.arange(N*N)
    for _ in range(nonces):
        prk = H.hkdf_extract(RN(16), K); ctx = struct.pack(">BHB", H.VERSION, N, 2)
        for r in range(2):
            att = 0
            while True:
                d = H.hkdf_expand(prk, b"HCC2 round" + ctx + bytes([r, att]), 6); a = 1 + d[0] % (N-1); b = 1 + d[1] % (N-1); t = 1 + d[2] % 32; draws += 1
                if accept(N, a, b, t): break
                att += 1
            recs.append((a, b, t, fixed_frac(a, b, t, N), exact_period(a, b, t, N)))
    R_ = np.array(recs, float); pm = H.pmin(N)
    return dict(N=N, parameter_sets=len(recs), draws_per_accepted=draws/len(recs), fixed_point_share_max=float(R_[:, 3].max()),
                period_min=float(R_[:, 4].min()), period_p5=float(np.percentile(R_[:, 4], 5)), period_median=float(np.median(R_[:, 4])), period_max=float(R_[:, 4].max()),
                share_period_below_pmin=float((R_[:, 4] < pm).mean()*100), share_period_le_8=float((R_[:, 4] <= 8).mean()*100), pmin=pm)
fp_only = lambda N, a, b, t: fixed_frac(a, b, t, N) <= 0.01          # the criterion of the first version
res["acm_audit_fixed_point_only"] = draw_params(256, fp_only); print(res["acm_audit_fixed_point_only"], flush=True)
res["acm_audit_final_criteria"] = draw_params(256, H.acm_admissible); print(res["acm_audit_final_criteria"], flush=True)
H._acm_cache.clear()
mx = max(H.matrix_order(a, b, 256) for a in range(1, 256) for b in range(1, 256)); res["max_period_N256"] = mx; print("max period N=256:", mx, flush=True)
# ---- B. which sizes can satisfy the criteria (whitelist temporarily widened) ----
sz = {}; old = H.SUPPORTED_N
for n_ in (16, 24, 32, 48, 64, 128, 256, 512):
    H.SUPPORTED_N = old + (n_,); ok = 0; att = []
    for _ in range(100):
        try: _, rp, _ = H.key_schedule(K, RN(16), n_, 2); ok += 1; att += [r["attempts"] for r in rp]
        except Exception: pass
    sz[str(n_)] = dict(success_of_100=ok, mean_attempts=float(np.mean(att)) if att else None)
    H._acm_cache.clear()
H.SUPPORTED_N = old; res["size_feasibility"] = sz; print(sz, flush=True)
# ---- C. S-box modulo bias: 32-bit draw reduced mod (i+1); exact worst relative deviation of a swap probability ----
worst = 0
for i in range(255, 0, -1):
    m = i+1; q, r = divmod(2**32, m)
    if r: worst = max(worst, abs((q+1)*m/2**32 - 1), abs(q*m/2**32 - 1))
res["sbox_modulo_bias_32bit"] = dict(max_relative_deviation=worst, log2=math.log2(worst))
worst16 = 0
for i in range(255, 0, -1):
    m = i+1; q, r = divmod(65536, m)
    if r: worst16 = max(worst16, abs((q+1)*m/65536 - 1), abs(q*m/65536 - 1))
res["sbox_modulo_bias_16bit_first_version"] = dict(max_relative_deviation=worst16)
print(res["sbox_modulo_bias_32bit"], flush=True)
# ---- D. pre-authentication cost of a forged round count: first-version parser vs final ----
blob = H.seal(im, K, RN(16)); nonce = blob[4:20]
def first_version_pre_auth(N, R):
    prk = H.hkdf_extract(nonce, K); ctx = struct.pack(">BHB", H.VERSION, N, R)
    for r in range(R):
        att = 0
        while True:
            d = H.hkdf_expand(prk, b"HCC2 round" + ctx + bytes([r, att]), 6); a = 1 + d[0] % (N-1); b = 1 + d[1] % (N-1); t = 1 + d[2] % 32
            if fixed_frac(a, b, t, N) <= 0.01: break
            att += 1
def ms(f): s = time.perf_counter(); f(); return (time.perf_counter()-s)*1000
H._acm_cache.clear(); old_cost = {f"R={R}": ms(lambda R=R: first_version_pre_auth(256, R)) for R in (2, 50, 255)}; H._acm_cache.clear()
garb = []
for _ in range(1000):
    k = rng.integers(0, 4)
    if k == 0: b = bytes(rng.integers(0, 256, int(rng.integers(0, 80)), dtype=np.uint8))
    elif k == 1: b = struct.pack(">BHB", 1, int(rng.integers(0, 65536)), int(rng.integers(0, 256))) + bytes(rng.integers(0, 256, 80, dtype=np.uint8))
    elif k == 2: b = bytearray(blob); b[1:4] = bytes(rng.integers(0, 256, 3, dtype=np.uint8)); b = bytes(b)
    else: b = bytearray(blob); b[int(rng.integers(0, len(b)))] ^= 1 << int(rng.integers(0, 8)); b = bytes(b)
    garb.append(b)
types = {}; tm = []
for b in garb:
    s = time.perf_counter()
    try: H.open_sealed(b, K); r = "accepted"
    except Exception as e_: r = type(e_).__name__
    tm.append((time.perf_counter()-s)*1000); types[r] = types.get(r, 0)+1
res["header_parsing"] = dict(first_version_pre_auth_ms=old_cost, final_error_types=types, final_ms_mean=float(np.mean(tm)), final_ms_max=float(max(tm)), supported_N=list(H.SUPPORTED_N), max_R=H.MAX_R)
print(res["header_parsing"], flush=True)
# ---- E. exhaustive integrity ----
rej = {"header (all 160 bits)": [0, 0], "tag (all 256 bits)": [0, 0], "ciphertext (1000 random bits)": [0, 0]}
def flips(pos, lab):
    for p_, b_ in pos:
        bb = bytearray(blob); bb[p_] ^= 1 << b_; rej[lab][1] += 1
        try: H.open_sealed(bytes(bb), K)
        except ValueError: rej[lab][0] += 1
flips([(p_, b_) for p_ in range(20) for b_ in range(8)], "header (all 160 bits)")
flips([(len(blob)-32+p_, b_) for p_ in range(32) for b_ in range(8)], "tag (all 256 bits)")
flips([(int(rng.integers(20, len(blob)-32)), int(rng.integers(0, 8))) for _ in range(1000)], "ciphertext (1000 random bits)")
ext = 0
for extra in (b"\x00", b"x"*100):
    try: H.open_sealed(blob+extra, K)
    except ValueError: ext += 1
res["integrity_exhaustive"] = dict(by_region=rej, extension_rejected=ext, all_rejected=all(a == b for a, b in rej.values()))
print(res["integrity_exhaustive"], flush=True)
# ---- F. attack baseline: share of an Astronaut target matched by an output carrying no information ----
tgt = IM["Astronaut"]; z = float((tgt == 0).mean()); res["cpa_baseline"] = dict(target_zero_pct=z*100, uniform_guess_pct=100/256, expected_no_information_pct=(math.exp(-1)*z + (1-math.exp(-1))/256)*100)
print(res["cpa_baseline"], flush=True)
json.dump(res, open(f"{OUT}/results5.json", "w"), indent=1, default=float); print("done")
