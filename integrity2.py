"""Stratified integrity test: bit flips in header, ciphertext and tag separately."""
import json, os, numpy as np, hcc2 as H, common as C
im = C.IM["Cameraman"] if hasattr(C, "IM") else None
if im is None:
    from PIL import Image; from skimage import data
    im = np.array(Image.fromarray(data.camera()).resize((256, 256)))
box = H.seal(im, C.K); L = len(box); hl = L - H.TAG_LEN - im.size
rng = np.random.default_rng(7); out = {}
for name, lo, hi, n in [("header", 0, hl, 300), ("ciphertext", hl, L - H.TAG_LEN, 400), ("tag", L - H.TAG_LEN, L, 300)]:
    rej = 0
    for _ in range(n):
        b = bytearray(box); p = int(rng.integers(lo, hi)); b[p] ^= 1 << int(rng.integers(0, 8))
        try: H.open_sealed(bytes(b), C.K)
        except Exception: rej += 1
    out[name] = [rej, n]
out["unmodified_opens"] = bool((H.open_sealed(box, C.K) == im).all()); out["header_len"] = hl
json.dump(out, open(C.OUT + "/results4.json", "w")); print(out)
# decryption locality: one corrupted cipher byte, core decrypt without tag check
c = H.encrypt_core(im, C.K, bytes(16), 2, "full", True, "chen"); ch = []
for _ in range(30):
    c2 = c.copy(); c2.flat[int(rng.integers(0, c.size))] ^= 1
    ch.append(int((H.decrypt_core(c2, C.K, bytes(16), 2, "full", True, "chen") != im).sum()))
print("pixels changed by one corrupted cipher byte:", min(ch), max(ch))
