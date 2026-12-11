from common import *
from skimage import data, color, transform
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
