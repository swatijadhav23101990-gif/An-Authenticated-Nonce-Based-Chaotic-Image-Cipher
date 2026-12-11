"""Cross-check: HCC-2 (C + numpy) vs the independent pure-Python reference, byte-for-byte."""
from common import *
import ref_hcc2 as R, time
rng = np.random.default_rng(424242); out = []
for M, reps in [(32, 5), (64, 5), (128, 3), (256, 1)]:
    for _ in range(reps):
        im = rng.integers(0, 256, (M, M), dtype=np.uint8); nonce = bytes(rng.integers(0, 256, 16, dtype=np.uint8))
        a = H.seal(im, K, nonce); b = R.encrypt([[int(v) for v in row] for row in im], K, nonce, M)
        out.append(dict(N=M, identical=a == b, roundtrip=bool((H.open_sealed(a, K) == im).all())))
# bijectivity of every S-box / ACM round actually produced, and round trip on random + structured images at all supported sizes <= 512
chk = []
for M in (32, 64, 128, 256, 512):
    for kind in ("random", "zeros", "ones", "ramp"):
        im = {"random": rng.integers(0, 256, (M, M), dtype=np.uint8), "zeros": np.zeros((M, M), np.uint8), "ones": np.full((M, M), 255, np.uint8), "ramp": (np.arange(M*M) % 256).astype(np.uint8).reshape(M, M)}[kind]
        chk.append(dict(N=M, kind=kind, ok=bool((H.open_sealed(H.seal(im, K), K) == im).all())))
perm_ok = True
for _ in range(20):
    rd = H._prepare(K, os.urandom(16), 64, 2, "full", "chen")
    for rp in rd: perm_ok &= sorted(rp["S1"][0].tolist()) == list(range(256)) and sorted(rp["S2"][0].tolist()) == list(range(256)) and (rp["S1"][1][rp["S1"][0]] == np.arange(256)).all()
json.dump(dict(crosscheck=out, roundtrip=chk, sboxes_bijective=bool(perm_ok), all_identical=all(o["identical"] for o in out)), open(f"{OUT}/results3.json", "w"), indent=1)
print(all(o["identical"] for o in out), all(c["ok"] for c in chk), perm_ok)
