Reproduction package for HCC-2 (nonce-based authenticated chaotic image cipher), camera-ready version.
Requires: python3 with numpy, scipy, scikit-image, cryptography, matplotlib, pillow; gcc.
Set HCC2_OUT and HCC2_FIGS to choose output folders (defaults: ../out and ../figs).
1. sh build.sh                    strict IEEE build (-O2 -ffp-contract=off); FMA contraction changes the keystream
2. python3 verify.py              cross-check against the independent pure-Python reference (ref_hcc2.py) -> results3.json
3. python3 exp1.py                statistics, differential, ablation, key, nonce, other sizes -> results1.json (checkpointed; rerun to resume)
4. python3 exp2.py                affinity/attacks, integrity, randomness, reproducibility, timing, header validation -> results2.json
5. python3 integrity2.py          stratified integrity test and decryption locality -> results4.json
6. python3 audit.py               ACM period audit, supported sizes, S-box bias, header parsing cost, exhaustive integrity -> results5.json
7. python3 exp6.py; python3 exp7.py a|b|c|d|e|f   independent keys (cluster bootstrap), nonce-reuse/related-nonce tests, integer-keystream ablation, enc/dec timing, RGB set, 20-seed FMA test -> results6.json, results7_*.json
8. python3 make_tables.py         every table of the paper from the json files -> tables.json
9. python3 fig1.py; python3 figs.py; python3 figs2.py    figures (400 dpi, 5.15 in wide = the CIT text column)
Experiment nonces come from a seeded generator (common.RN), so reruns reproduce the numbers; only timings vary.
hcc2.seal uses os.urandom by default. Baselines are re-implementations from the published descriptions (paper, Section 2).
