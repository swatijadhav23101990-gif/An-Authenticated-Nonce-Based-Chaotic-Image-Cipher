"""HCC-2: nonce-based, authenticated chaotic image cipher (permutation-diffusion, encrypt-then-MAC).
Also contains faithful re-implementations of the baselines used for comparison.
All images are N x N, 8-bit grayscale, uint8 numpy arrays."""
import ctypes, hashlib, hmac, os, struct, numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
def load_lib(name="libchaos2.so"):
    lib = ctypes.CDLL(os.path.join(_HERE, name))
    u8 = ctypes.POINTER(ctypes.c_uint8); dp = ctypes.POINTER(ctypes.c_double)
    lib.chen_stream.argtypes = [ctypes.c_double]*4 + [ctypes.c_int]*3 + [u8]
    lib.logistic_stream.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, u8]
    lib.diffuse.argtypes = [u8, u8, u8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_int, u8]
    lib.diffuse_s.argtypes = [u8, u8, u8, u8, u8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_int, u8]
    lib.diffuse_fwd.argtypes = [u8, u8, ctypes.c_uint8, ctypes.c_int, u8]
    lib.tinkerbell.argtypes = [ctypes.c_double]*6 + [ctypes.c_int]*2 + [dp, dp]; lib.tinkerbell.restype = ctypes.c_int
    return lib
_lib = load_lib(); _u8 = ctypes.POINTER(ctypes.c_uint8); _dp = ctypes.POINTER(ctypes.c_double)
def _p(a): return a.ctypes.data_as(_u8)

H_STEP, SKIP, STRIDE = 0.005, 2000, 2
def chen_stream(x0, y0, z0, n, lib=None):
    out = np.empty(n, np.uint8); (lib or _lib).chen_stream(x0, y0, z0, H_STEP, SKIP, STRIDE, n, _p(out)); return out
def logistic_stream(x0, n, r=3.99):
    out = np.empty(n, np.uint8); _lib.logistic_stream(x0, r, 1000, n, _p(out)); return out

# ---------------------------------------------------------------- generalised Arnold cat map
def _matpow(M, t, N):
    R = np.array([[1, 0], [0, 1]], dtype=object); B = M.astype(object)
    while t:
        if t & 1: R = (R.dot(B)) % N
        B = (B.dot(B)) % N; t >>= 1
    return R.astype(np.int64)
_acm_cache = {}
def acm_map(N, a, b, t):
    key = (N, a % N, b % N, t)
    if key in _acm_cache: return _acm_cache[key]
    M = _matpow(np.array([[1, a % N], [b % N, (a % N)*(b % N)+1]]), t, N)
    x, y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    idx = (((M[0, 0]*x + M[0, 1]*y) % N)*N + (M[1, 0]*x + M[1, 1]*y) % N).ravel()
    if len(_acm_cache) > 512: _acm_cache.clear()
    _acm_cache[key] = idx; return idx
def acm_perm(img, a, b, t=1):
    N = img.shape[0]; idx = acm_map(N, a, b, t); out = np.empty(N*N, img.dtype); out[idx] = img.ravel(); return out.reshape(N, N)
def acm_inv(img, a, b, t=1):
    N = img.shape[0]; idx = acm_map(N, a, b, t); return img.ravel()[idx].reshape(N, N)

# ---------------------------------------------------------------- HKDF-SHA-256 (RFC 5869)
def hkdf_extract(salt, ikm): return hmac.new(salt, ikm, hashlib.sha256).digest()
def hkdf_expand(prk, info, length):
    out, t, i = b"", b"", 1
    while len(out) < length:
        t = hmac.new(prk, t + info + bytes([i]), hashlib.sha256).digest(); out += t; i += 1
    return out[:length]

# ---------------------------------------------------------------- HCC-2
VERSION = 1; NONCE_LEN = 16; TAG_LEN = 32
def _u(b): return int.from_bytes(b, "big") / float(1 << 56)
SUPPORTED_N = (32, 64, 128, 256, 512, 1024, 2048, 4096); MAX_R = 4
def validate_params(N, R):
    if N not in SUPPORTED_N: raise ValueError("unsupported image size %r (supported: powers of two 32..4096)" % (N,))
    if not (1 <= R <= MAX_R): raise ValueError("unsupported round count %r" % (R,))
def pmin(N): return max(8, N // 16)                       # minimum permutation period required of each round
def matrix_order(a, b, N):
    """Smallest p>0 with M^p = I (mod N) for M = [[1,a],[b,ab+1]]; this is the exact period of the ACM pixel permutation."""
    M = ((1, a % N), (b % N, (a*b+1) % N)); X = M; p = 1
    while X != ((1, 0), (0, 1)):
        X = ((X[0][0]*M[0][0]+X[0][1]*M[1][0]) % N, (X[0][0]*M[0][1]+X[0][1]*M[1][1]) % N,), ((X[1][0]*M[0][0]+X[1][1]*M[1][0]) % N, (X[1][0]*M[0][1]+X[1][1]*M[1][1]) % N)
        p += 1
        if p > 6*N: raise RuntimeError("order search exceeded bound")
    return p
def acm_admissible(N, a, b, t):
    """Criteria for one round: (C1) the permutation (M^t) has period >= pmin(N); (C2) at most 1% of pixels lie on cycles of length <= L(N), L = 8 (N>=256), 4 (N=128), 2 (N<128)."""
    o = matrix_order(a, b, N); per = o // __import__("math").gcd(o, t)
    if per < pmin(N): return False
    idx = acm_map(N, a, b, t); ident = np.arange(N*N); cur = idx.copy(); short = (cur == ident)
    L = 8 if N >= 256 else (4 if N == 128 else 2)
    for _ in range(L-1): cur = idx[cur]; short |= (cur == ident)
    return short.mean() <= 0.01
def _hdr_ctx(N, R): return struct.pack(">BHB", VERSION, N, R)
def mac_key(K, nonce, N, R):
    """Cheap derivation of the MAC key (HKDF only; no permutation search), usable before any expensive work."""
    return hkdf_expand(hkdf_extract(nonce, K), b"HCC2 mac" + _hdr_ctx(N, R), 32)
def key_schedule(K: bytes, nonce: bytes, N: int, R: int):
    """Derive all secret parameters from (K, nonce, image size, rounds). Nothing is derived from the plaintext."""
    validate_params(N, R)
    prk = hkdf_extract(nonce, K); ctx = _hdr_ctx(N, R)
    m = hkdf_expand(prk, b"HCC2 chaos" + ctx, 21)
    seed = dict(x0=-10+20*_u(m[0:7]), y0=-10+20*_u(m[7:14]), z0=5+30*_u(m[14:21]))
    mackey = mac_key(K, nonce, N, R); rounds = []
    for r in range(R):
        att = 0
        while True:                                   # bounded, deterministic search; attempt counter is part of the HKDF label
            d = hkdf_expand(prk, b"HCC2 round" + ctx + bytes([r, att]), 6)
            a = 1 + d[0] % (N-1); b = 1 + d[1] % (N-1); t = 1 + d[2] % 32
            if acm_admissible(N, a, b, t): break
            att += 1
            if att > 200: raise RuntimeError("no admissible ACM parameters")
        rounds.append(dict(a=a, b=b, t=t, iv1=d[3], iv2=d[4], attempts=att))
    return seed, rounds, mackey

def _sbox(b):
    """Fisher-Yates shuffle of 0..255; each draw uses 4 keystream bytes (32 bit), so the modulo bias is below 2^-23."""
    S = list(range(256))
    for i in range(255, 0, -1):
        k = 4*(255-i); j = int.from_bytes(bytes(b[k:k+4]), "big") % (i+1); S[i], S[j] = S[j], S[i]
    S = np.array(S, np.uint8); Si = np.empty(256, np.uint8); Si[S] = np.arange(256, dtype=np.uint8); return S, Si
def _round_forward(x, rp, k1, k2, diff):
    n = x.size; xp = x.ravel().copy(); out = np.empty(n, np.uint8)
    if diff == "full":
        S1, S2 = rp["S1"][0], rp["S2"][0]; _lib.diffuse_s(_p(xp), _p(k1), _p(k2), _p(S1), _p(S2), rp["iv1"], rp["iv2"], n, _p(out))
    elif diff == "lin": _lib.diffuse(_p(xp), _p(k1), _p(k2), rp["iv1"], rp["iv2"], n, _p(out))
    elif diff == "fwd": _lib.diffuse_fwd(_p(xp), _p(k1), rp["iv1"], n, _p(out))
    elif diff == "xor": out = xp ^ k1
    elif diff == "none": out = xp
    else: raise ValueError(diff)
    return out.reshape(x.shape)
def _round_inverse(c, rp, k1, k2, diff):
    cf = c.ravel(); n = cf.size
    if diff in ("full", "lin"):
        t = rp["S2"][1][cf].astype(np.int16) if diff == "full" else cf.astype(np.int16)
        nxt = np.empty(n, np.int16); nxt[:-1] = cf[1:]; nxt[-1] = rp["iv2"]
        m = ((t ^ k2) - nxt) & 255
        u = rp["S1"][1][m.astype(np.uint8)].astype(np.int16) if diff == "full" else m
        prv = np.empty(n, np.int16); prv[1:] = m[:-1]; prv[0] = rp["iv1"]
        p = ((u ^ k1) - prv) & 255
    elif diff == "fwd":
        d = cf.astype(np.int16); prv = np.empty(n, np.int16); prv[1:] = d[:-1]; prv[0] = rp["iv1"]
        p = ((d ^ k1) - prv) & 255
    elif diff == "xor": p = cf.astype(np.int16) ^ k1
    else: p = cf.astype(np.int16)
    return p.astype(np.uint8).reshape(c.shape)

def _prepare(K, nonce, N, R, diff, stream, lib=None):
    n = N*N; seed, rounds, _ = key_schedule(K, nonce, N, R)
    two = diff in ("full", "lin"); sb = diff == "full"
    need = (2 if two else 1)*R*n + (R*2048 if sb else 0)
    if stream == "chen": ks = chen_stream(seed["x0"], seed["y0"], seed["z0"], need, lib)
    elif stream == "aesctr":                          # ablation only: integer keystream (AES-256-CTR under an HKDF-derived key) instead of the Chen system
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
        kk = hkdf_expand(hkdf_extract(nonce, K), b"HCC2 aesctr" + _hdr_ctx(N, R), 32)
        ks = np.frombuffer(Cipher(algorithms.AES(kk), modes.CTR(bytes(16))).encryptor().update(bytes(need)), np.uint8).copy()
    else: ks = logistic_stream(abs(seed["x0"]/10) % 1 or 0.37, need)
    per = 2 if two else 1; base = per*R*n
    for r in range(R):
        rounds[r]["k1"] = ks[(per*r)*n:(per*r+1)*n]; rounds[r]["k2"] = ks[(per*r+1)*n:(per*r+2)*n] if two else None
        if sb:
            rounds[r]["S1"] = _sbox(ks[base+r*2048:base+r*2048+1024]); rounds[r]["S2"] = _sbox(ks[base+r*2048+1024:base+(r+1)*2048])
    return rounds
def encrypt_core(img, K, nonce, R=2, diff="full", use_acm=True, stream="chen", lib=None):
    """Raw cipher without container/MAC. Returns ciphertext image."""
    rounds = _prepare(K, nonce, img.shape[0], R, diff, stream, lib); x = img.copy()
    for rp in rounds:
        if use_acm: x = acm_perm(x, rp["a"], rp["b"], rp["t"])
        x = _round_forward(x, rp, rp["k1"], rp["k2"], diff)
    return x
def decrypt_core(c, K, nonce, R=2, diff="full", use_acm=True, stream="chen", lib=None):
    rounds = _prepare(K, nonce, c.shape[0], R, diff, stream, lib); x = c.copy()
    for rp in reversed(rounds):
        x = _round_inverse(x, rp, rp["k1"], rp["k2"], diff)
        if use_acm: x = acm_inv(x, rp["a"], rp["b"], rp["t"])
    return x

def seal(img, K, nonce=None, R=2):
    """Authenticated container: header(version,N,R,nonce) || ciphertext || HMAC-SHA-256 tag (encrypt-then-MAC)."""
    nonce = os.urandom(NONCE_LEN) if nonce is None else nonce
    N = img.shape[0]; validate_params(N, R)
    if img.shape != (N, N) or img.dtype != np.uint8 or len(nonce) != NONCE_LEN: raise ValueError("bad input")
    hdr = struct.pack(">BHB", VERSION, N, R) + nonce
    c = encrypt_core(img, K, nonce, R)
    tag = hmac.new(mac_key(K, nonce, N, R), hdr + c.tobytes(), hashlib.sha256).digest()
    return hdr + c.tobytes() + tag
def open_sealed(blob, K):
    """Header fields are untrusted: size, version, round count and length are validated BEFORE any key derivation,
    the tag is verified BEFORE any decryption."""
    if len(blob) < 4 + NONCE_LEN + TAG_LEN: raise ValueError("container too short")
    v, N, R = struct.unpack(">BHB", blob[:4])
    if v != VERSION: raise ValueError("unsupported version")
    validate_params(N, R)
    if len(blob) != 4 + NONCE_LEN + N*N + TAG_LEN: raise ValueError("length does not match header")
    nonce = blob[4:4+NONCE_LEN]; hdr = blob[:4+NONCE_LEN]; c = blob[4+NONCE_LEN:-TAG_LEN]; tag = blob[-TAG_LEN:]
    if not hmac.compare_digest(tag, hmac.new(mac_key(K, nonce, N, R), hdr + c, hashlib.sha256).digest()): raise ValueError("authentication failed")
    return decrypt_core(np.frombuffer(c, np.uint8).reshape(N, N), K, nonce, R)

# ---------------------------------------------------------------- baseline S0: Guan-style ACM + fixed Chen XOR
S0_KEY = dict(a=1, b=1, t=50, x0=0.3, y0=-0.4, z0=0.5)
def s0_encrypt(img, key=S0_KEY):
    return (acm_perm(img, key["a"], key["b"], key["t"]).ravel() ^ chen_stream(key["x0"], key["y0"], key["z0"], img.size)).reshape(img.shape)
def s0_decrypt(c, key=S0_KEY):
    return acm_inv((c.ravel() ^ chen_stream(key["x0"], key["y0"], key["z0"], c.size)).reshape(c.shape), key["a"], key["b"], key["t"])

# ---------------------------------------------------------------- baseline B1: Soleymani et al. 2014 (Henon + ACM)
class Soleymani2014:
    """Re-implementation from the published description (Sci. World J. 2014, 536930).
    Choices not fixed by the paper (documented): Henon x_{i+1}=1-1.4x_i^2+y_i, y_{i+1}=0.3x_i; pixY uses x as printed in Eq.(6)/(21);
    parameter order per round = r bit-permutation parameters then q pixel-permutation parameters; p=3,q=1,r=1 (paper: >=3 rounds of p)."""
    def __init__(self, N, p=3, q=1, r=1, x0=1.21000001, y0=0.36000001, gamma=12345678, lam=87654321, delta=12345, theta=67890):
        self.N, self.p, self.q, self.r = N, p, q, r
        total = N*N + 100; npar = p*(q+r)
        m = max(total, 100 + npar + 1); xs = np.empty(m); ys = np.empty(m); x, y = x0, y0
        for i in range(m):
            x, y = y + 1 - 1.4*x*x, 0.3*x; xs[i] = x; ys[i] = y
        xs, ys = xs[100:], ys[100:]                     # first 100 points discarded
        pixX = np.abs(np.floor(xs[:N*N]*gamma)).astype(np.int64) % 256
        pixY = np.abs(np.floor(xs[:N*N]*lam)).astype(np.int64) % 256
        self.sec0 = (pixX ^ pixY).astype(np.uint8).reshape(N, N)
        self.P = (np.abs(np.floor(xs[:npar]*1e14)).astype(np.int64) % delta)
        self.Q = (np.abs(np.floor(ys[:npar]*1e14)).astype(np.int64) % theta)
        # secret image after each of the p rounds (q pixel permutations per round, cumulative)
        s = self.sec0; self.sec = []; k = 0
        for t in range(p):
            k_bit = t*(q+r); k_pix = k_bit + r
            for j in range(q): s = acm_perm(s, int(self.P[k_pix+j]), int(self.Q[k_pix+j]), 1)
            self.sec.append(s.ravel())
    def _bitperm(self, img, t, inverse=False):
        N = self.N; w = N//8; planes = []
        for k in range(8):
            sub = img[:, k*w:(k+1)*w]; bits = np.unpackbits(sub, axis=1)          # N x N bit-plane
            seq = range(self.r)
            for j in (reversed(list(seq)) if inverse else seq):
                a, b = int(self.P[t*(self.q+self.r)+j]), int(self.Q[t*(self.q+self.r)+j])
                bits = acm_inv(bits, a, b, 1) if inverse else acm_perm(bits, a, b, 1)
            planes.append(np.packbits(bits, axis=1))
        return np.concatenate(planes, axis=1)
    def encrypt(self, img):
        x = img.copy()
        for t in range(self.p):
            x = self._bitperm(x, t); f = x.ravel(); c = np.bitwise_xor.accumulate(f ^ self.sec[t]); x = c.reshape(img.shape)
        return x
    def decrypt(self, c):
        x = c.copy()
        for t in reversed(range(self.p)):
            f = x.ravel(); prev = np.concatenate([[0], f[:-1]]).astype(np.uint8); x = (f ^ prev ^ self.sec[t]).reshape(c.shape)
            x = self._bitperm(x, t, inverse=True)
        return x

# ---------------------------------------------------------------- baseline B2: Parida, Singh, Pradhan 2025 (Tinkerbell LSB + ACM)
def tinkerbell_bits(x0, y0, n, params=(0.9, -0.6013, 2.0, 0.5), thr=0.0):
    ox = np.empty(n); oy = np.empty(n)
    k = _lib.tinkerbell(x0, y0, *params, 0, n, ox.ctypes.data_as(_dp), oy.ctypes.data_as(_dp))
    return k, (ox > thr).astype(np.uint8)
class Parida2025:
    """Re-implementation of the described workflow: LSB of every pixel XORed with a binary Tinkerbell sequence, then ACM (period/key 25).
    The paper's start point (0.25,0.25) makes the orbit diverge after 6 steps, so a bounded start point must be substituted (documented)."""
    def __init__(self, N, x0=-0.72, y0=-0.64, t=25, a=1, b=1, thr=0.0):
        k, bits = tinkerbell_bits(x0, y0, N*N, thr=thr)
        if k < N*N: raise ValueError("Tinkerbell orbit diverged after %d steps" % k)
        self.bits = bits.reshape(N, N); self.t, self.a, self.b = t, a, b
    def encrypt(self, img): return acm_perm((img & 0xFE) | ((img & 1) ^ self.bits), self.a, self.b, self.t)
    def decrypt(self, c):
        x = acm_inv(c, self.a, self.b, self.t); return (x & 0xFE) | ((x & 1) ^ self.bits)
