import sys, os, json, hashlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import norm, t as tdist
from skimage import data, transform, color
import hcc2 as H
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("HCC2_OUT", os.path.join(HERE, "..", "out")); os.makedirs(OUT, exist_ok=True)
FIGS = os.environ.get("HCC2_FIGS", os.path.join(HERE, "..", "figs")); os.makedirs(FIGS, exist_ok=True)
# Nonces in the experiments come from a seeded generator so that every run is reproducible.
# (Deployment must use os.urandom; hcc2.seal does so by default.)
_nrg = [np.random.default_rng(12345)]
def reseed(s): _nrg[0] = np.random.default_rng(s)
def RN(n): return _nrg[0].bytes(n)
N = 256
K = hashlib.sha256(b"HCC2 experiment master key").digest()
def load(N=N):
    raw = dict(Cameraman=data.camera(), Astronaut=color.rgb2gray(data.astronaut()), Moon=data.moon(), Coins=data.coins(),
               Retina=color.rgb2gray(data.retina()), IHC=color.rgb2gray(data.immunohistochemistry()), Brick=data.brick(), Grass=data.grass())
    out = {}
    for k, v in raw.items():
        v = v.astype(float); v = v/255.0 if v.max() > 1.5 else v
        r = transform.resize(v, (N, N), anti_aliasing=True); out[k] = np.clip(np.round(r*255), 0, 255).astype(np.uint8)
    return out
def entropy(x): p = np.bincount(x.ravel(), minlength=256)/x.size; p = p[p > 0]; return float(-(p*np.log2(p)).sum())
def chi2(x): o = np.bincount(x.ravel(), minlength=256); e = x.size/256; return float(((o-e)**2/e).sum())
def corr(x, d, n=5000, seed=7):
    r = np.random.default_rng(seed); M = x.shape[0]; dx, dy = dict(H=(0, 1), V=(1, 0), D=(1, 1))[d]
    i = r.integers(0, M-dy, n); j = r.integers(0, M-dx, n)
    return float(np.corrcoef(x[i, j].astype(float), x[i+dy, j+dx].astype(float))[0, 1])
def npcr_uaci(a, b): return (a != b).mean()*100, (np.abs(a.astype(int)-b.astype(int))/255).mean()*100
def bitdiff(a, b): return float(np.unpackbits((a ^ b).ravel()).mean()*100)
def psnr(a, b):
    m = ((a.astype(float)-b.astype(float))**2).mean(); return float(99.0 if m == 0 else 10*np.log10(255**2/m))
F, MN = 255, N*N
npcr_crit = (F - norm.ppf(0.95)*np.sqrt(F/MN))/(F+1)*100
mu = (F+2)/(3*(F+1)); var = (F+2)*(F*F+2*F+3)/(18*(F+1)**2*F*MN)
uaci_lo, uaci_hi = (mu-norm.ppf(0.975)*np.sqrt(var))*100, (mu+norm.ppf(0.975)*np.sqrt(var))*100
ideal = dict(entropy=8.0, chi2_crit=293.25, npcr_ideal=F/(F+1)*100, uaci_ideal=mu*100, npcr_crit=npcr_crit, uaci_lo=uaci_lo, uaci_hi=uaci_hi)
def ci95(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); s = x.std(ddof=1) if n > 1 else 0.0
    h = tdist.ppf(0.975, n-1)*s/np.sqrt(n) if n > 1 else 0.0; return float(m), float(h)
