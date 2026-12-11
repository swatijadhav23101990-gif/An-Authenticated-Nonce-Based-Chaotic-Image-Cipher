"""Builds every table of the manuscript from results1/2/3.json (no numbers are typed by hand). Writes tables.json and prints them."""
from common import *
r1 = json.load(open(f"{OUT}/results1.json")); r2 = json.load(open(f"{OUT}/results2.json")); r3 = json.load(open(f"{OUT}/results5.json")); rv = json.load(open(f"{OUT}/results3.json")); ri = json.load(open(f"{OUT}/results4.json"))
T = {}
# Table 2: mean over the eight natural images (the all-zero stress image is excluded: its correlation is undefined)
imgs = [k for k in r1["images"] if k != "Zeros"]; t2 = {}
for s, d in r1["stat"].items():
    t2[s] = dict(entropy=np.mean([d[i]["entropy"] for i in imgs]), chi2=np.mean([d[i]["chi2"] for i in imgs]), chi2_pass=int(sum(d[i]["chi2"] < 293.25 for i in imgs)),
                 H=np.nanmean([abs(d[i]["H"]) for i in imgs]), V=np.nanmean([abs(d[i]["V"]) for i in imgs]), D=np.nanmean([abs(d[i]["D"]) for i in imgs]))
T["table2"] = t2; T["table2_zero_image_entropy"] = {s: d["Zeros"]["entropy"] for s, d in r1["stat"].items() if "Zeros" in d}
T["table3_4"] = r1["diff"]; T["worst_case"] = r1["worst_case_positions"]; T["key"] = r1["key"]; T["nonce"] = r1["nonce"]
for k in ("affinity_pct", "cpa3", "soleymani_full_break_N16", "integrity", "random_keystream", "random_cipher_zero_image", "random_cipher_cameraman", "reproducibility", "timing_ms", "robustness", "rgb", "seed_resolution_pct_bytes_changed(x0,y0,z0)"): T[k] = r2[k]
T["r3"] = r3; T["verify"] = rv; T["integrity_stratified"] = ri; T["sizes"] = r1["sizes"]; T["header_validation"] = r2["header_validation"]; T["integrity_gcm_rejected"] = r2["integrity_gcm_rejected"]; T["ideal"] = r1["ideal"]
import csv
_rows = list(csv.DictReader(open(f"{OUT}/differential_trials.csv"))); _r1 = np.array([float(r["NPCR"]) for r in _rows if r["scheme"] == "R=1"])
T["r1_npcr_dist"] = dict(median=float(np.median(_r1)), share_above_ideal=float((_r1 > I_["npcr_ideal"]).mean()*100) if False else float((_r1 > r1["ideal"]["npcr_ideal"]).mean()*100), n_below_99=int((_r1 < 99.0).sum()), trials=len(_r1))
json.dump(T, open(f"{OUT}/tables.json", "w"), indent=1, default=float)
for s, d in t2.items(): print(f"{s:42s} H={d['entropy']:.4f} chi2={d['chi2']:.1f} ({d['chi2_pass']}/8) rH={d['H']:.4f} rV={d['V']:.4f} rD={d['D']:.4f}")
print(T["table2_zero_image_entropy"]); print(T["ideal"])
