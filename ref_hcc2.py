"""Independent reference implementation of HCC-2 written from the specification only.
Shares NO code with hcc2.py: HKDF comes from the 'cryptography' package, the Arnold cat map is iterated pixel by pixel,
the Chen system and all chains are plain Python floats / integers, the S-boxes use int arithmetic."""
import math, hmac, hashlib, struct
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
def hkdf(K, salt, info, n): return HKDF(algorithm=hashes.SHA256(), length=n, salt=salt, info=info).derive(K)
def acm_once(img, N, a, b):
    out = [[0]*N for _ in range(N)]
    for x in range(N):
        for y in range(N): out[(x + a*y) % N][(b*x + (a*b+1)*y) % N] = img[x][y]
    return out
def acm_iter(img, N, a, b, t):
    for _ in range(t): img = acm_once(img, N, a, b)
    return img
def order(a, b, N):
    # exact period = smallest p with M^p = I, found by iterating the map on the basis vectors' images
    x, y = 1, 0; u, v = 0, 1; p = 0
    while True:
        x, y = (x + a*y) % N, (b*x + (a*b+1)*y) % N; u, v = (u + a*v) % N, (b*u + (a*b+1)*v) % N; p += 1
        if (x, y, u, v) == (1, 0, 0, 1): return p
def admissible(N, a, b, t):
    o = order(a, b, N); per = o // math.gcd(o, t)
    if per < max(8, N//16): return False
    idx = {}
    for x in range(N):
        for y in range(N): idx[(x, y)] = ((x + a*y) % N, (b*x + (a*b+1)*y) % N)
    pt = {k: k for k in idx}; L = 8 if N >= 256 else (4 if N == 128 else 2)
    perm = dict(idx)
    for _ in range(t-1): perm = {k: idx[perm[k]] for k in perm}
    cur = dict(perm); short = {k for k in perm if perm[k] == k}
    for _ in range(L-1):
        cur = {k: perm[cur[k]] for k in cur}; short |= {k for k in cur if cur[k] == k}
    return len(short) / (N*N) <= 0.01
def chen(x0, y0, z0, n):
    a, b, c, h = 35.0, 3.0, 28.0, 0.005
    f = lambda x, y, z: (a*(y-x), (c-a)*x - x*z + c*y, x*y - b*z)
    def step(x, y, z):
        k1 = f(x, y, z); k2 = f(x+0.5*h*k1[0], y+0.5*h*k1[1], z+0.5*h*k1[2]); k3 = f(x+0.5*h*k2[0], y+0.5*h*k2[1], z+0.5*h*k2[2]); k4 = f(x+h*k3[0], y+h*k3[1], z+h*k3[2])
        return (x+h*(k1[0]+2*k2[0]+2*k3[0]+k4[0])/6.0, y+h*(k1[1]+2*k2[1]+2*k3[1]+k4[1])/6.0, z+h*(k1[2]+2*k2[2]+2*k3[2]+k4[2])/6.0)
    q = lambda v: int(math.floor(abs(v)*1e8)) & 255
    s = (x0, y0, z0)
    for _ in range(2000): s = step(*s)
    out = []
    for _ in range(n):
        s = step(*s); s = step(*s); out.append((q(s[0]) + q(s[1]) + q(s[2])) & 255)
    return out
def sbox(bs):
    S = list(range(256))
    for i in range(255, 0, -1):
        j = int.from_bytes(bytes(bs[4*(255-i):4*(255-i)+4]), "big") % (i+1); S[i], S[j] = S[j], S[i]
    return S
def encrypt(img, K, nonce, N, R=2):
    ctx = struct.pack(">BHB", 1, N, R)
    m = hkdf(K, nonce, b"HCC2 chaos" + ctx, 21)
    u = lambda bb: int.from_bytes(bb, "big") / 2.0**56
    x0, y0, z0 = -10 + 20*u(m[0:7]), -10 + 20*u(m[7:14]), 5 + 30*u(m[14:21])
    rp = []
    for r in range(R):
        att = 0
        while True:
            d = hkdf(K, nonce, b"HCC2 round" + ctx + bytes([r, att]), 6)
            a, b, t = 1 + d[0] % (N-1), 1 + d[1] % (N-1), 1 + d[2] % 32
            if admissible(N, a, b, t): break
            att += 1
        rp.append((a, b, t, d[3], d[4]))
    n = N*N; ks = chen(x0, y0, z0, 2*R*n + 2048*R); base = 2*R*n
    x = [row[:] for row in img]
    for r, (a, b, t, iv1, iv2) in enumerate(rp):
        x = acm_iter(x, N, a, b, t); flat = [v for row in x for v in row]
        k1 = ks[2*r*n:(2*r+1)*n]; k2 = ks[(2*r+1)*n:(2*r+2)*n]
        S1 = sbox(ks[base+2048*r: base+2048*r+1024]); S2 = sbox(ks[base+2048*r+1024: base+2048*(r+1)])
        mm = [0]*n; prev = iv1
        for i in range(n): mm[i] = S1[((flat[i] + prev) % 256) ^ k1[i]]; prev = mm[i]
        cc = [0]*n; prev = iv2
        for i in range(n-1, -1, -1): cc[i] = S2[((mm[i] + prev) % 256) ^ k2[i]]; prev = cc[i]
        x = [cc[i*N:(i+1)*N] for i in range(N)]
    mk = hkdf(K, nonce, b"HCC2 mac" + ctx, 32)
    c = bytes(v for row in x for v in row); hdr = struct.pack(">BHB", 1, N, R) + nonce
    return hdr + c + hmac.new(mk, hdr + c, hashlib.sha256).digest()
