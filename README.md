# Prime-side certificates against off-line zeros — companion code and results (v8)

Companion repository of *Prime-side certificates against off-line zeros of the Riemann zeta function:
sign-structured test functions in the Weil explicit formula* (M. Ismail, Technical University of Sofia, December 2026).

All paths below are relative to this folder. Python ≥ 3.11, `pip install -r requirements.txt`; run scripts with `python3 -P`.

## Architecture

    generator: LP over a dictionary  ──►  results/  ──► export_certs.py ──►  certificates/  (self-contained: kernel
                                                                              parameters and weights as hex floats)
                                                                                    │
    LP-independent verifier (verify_cert.py, reads only certificates/)      ──►  verified/  ──►  tables of the paper

The tables are generated from `verified/` only. The verifier does not import the dictionary or the linear programme: it
builds each kernel from its four defining doubles (a, b, h, L), recomputes the prime side from the primes with certified
error bounds (at 10^21 the binned measure, rebuilt from the primes with `--rebuild-measure`), the tails, the on-line
domination (adaptive cells), the target inequality with the rounding bound, the excluded regions, and for sub-strip
certificates the boundary cells, the ring capacity and the depth coverage. It shares the closed-form library
(`wdcert.py`, `ddphase.py`, `cells.py`) with the generator: it is independent of the search, not an independent
implementation of the formulas.

All cells have exact dyadic endpoints (they tile the intervals without gaps; no merging tolerance). All printed endpoints
of certified sets are rounded inward, slacks and margins down.

The analytic theorem is unconditional. The numerical certificates are proofs under hypothesis (F) of Section 8.5
(relative error of the libm functions ≤ 2 ulp, componentwise for complex exp/sinh, complex division ≤ 8u), which
`test_libm.py` tests empirically but does not prove; no interval arithmetic is used.

## Scripts

| script | purpose |
|---|---|
| `wdcert.py` | kernels v = (a cosh h t + b sinh h t) cos²(πt/L) defined by their stored doubles; closed forms of v̂, K, k, g_v; floating-point model and certified rounding bounds `vhat_err`, `K_err`, `autocorr_err`; L¹ constants with proved quadrature/rounding errors; certified suprema over \|c\| ≤ H with the Leibniz Lipschitz-in-c majorant (Lemma 5.2); prime side with certified error (Section 8.1); archimedean and pole terms; tail bound (Lemma 4.1) |
| `ddphase.py` | cos(γ₀ log n) in double-word arithmetic (Joldes–Muller–Popescu 2017 algorithms with proved error bounds), local 50-digit anchors; bound `wdcert.eps_phase` |
| `cells.py` | cell verifications with exact dyadic endpoints: on-line domination, boundary of the sub-strip (Lemma 5.3), depth coverage, D_a with rounding bound |
| `certify2.py` | dictionary of 116 kernels, linear programme, `Centre` |
| `run4.py` | grid certificates (Tables 2–4) |
| `strip_cert.py` | sub-strip certificates, Theorem 1.1(d): `python3 -P strip_cert.py <ds> <alpha> <idx> <h1,...> <y0,...:y0,...>` |
| `stream_1e21.py` | binned prime measure at γ₀ = 10²¹ (writes `results/measure_1e21_a0.5.*` with its SHA-256) |
| `export_certs.py` | writes the self-contained certificate files `certificates/*.json` from `results/` |
| `verify_cert.py` | LP-independent verifier: `python3 -P verify_cert.py [--rebuild-measure [--save-measure]] certificates/<file> ...` → `verified/` |
| `dh_function.py`, `dh_control.py` | Davenport–Heilbronn function and negative control (Section 11) → `results/results_dh.json` |
| `validate_E2.py` | explicit-formula identity against the LMFDB zeros (Section 9) → `results/validate_E2.json` |
| `test_closed_forms.py` | closed forms vs quadrature, decay/Lipschitz bounds, dictionary structure (assertions) |
| `test_libm.py` | empirical test of hypothesis (F) on the machine at hand (assertions; errors measured in 40-digit arithmetic) |
| `gen_tables.py`, `gen_strip.py`, `gen_dh.py`, `plot_union.py` | LaTeX tables and figure of the paper from `verified/` (and `results/results_dh.json`) → `tex/` |

## Data

* `data/lmfdb_zeros_parsed.npy` — 772 719 zeros of ζ near 8.44·10⁹ (LMFDB, D. J. Platt), float64;
  `data/zeros_E3.npy` (near 3.06·10¹⁰), `data/zeros_B.npy` (10 581 zeros near 3.000175·10¹²) — used only to choose
  the centres and (E2) to validate the identity; the certificates use no zero.
* `results/measure_1e21_a0.5.npy` — binned prime measure M_b = Σ_n Λ(n) n^{-1/2} cos(10²¹ log n) ω_b(log n) over all prime
  powers n ≤ N = 12 615 662 610 (π(N) = 568 055 755 primes), on the grid b·2·10⁻⁵, **1 162 913 bins**;
  `results/measure_1e21_a0.5.json` its metadata (N, number of primes, Σ_w, number of accumulation chunks, SHA-256 of the array).

## Results

* `results/results4_*.jsonl`, `results/results_strip_*.json` — what the programme found (LP output).
* `certificates/cert4_*.json`, `certificates/cert_strip_*.json` — the exported certificates (input of the verifier).
* `verified/verified4_*.json` (+ `*_union.npy`, region arrays on cells [i,i+1]·2⁻¹⁰ × [j,j+1]·2⁻¹⁰), `verified/verified_strip_*.json` —
  the verifier's output: per certificate the final weights, the kernel parameters, W_j, Err_j, Tail_j of every kernel,
  the number of cells, D_a, ε_D, Marg_a, slack, and for sub-strips the worst boundary cell, Cap_a and the certified depth range.

## Reproducing the paper

    python3 -P test_libm.py && python3 -P test_closed_forms.py
    python3 -P verify_cert.py --rebuild-measure certificates/*.json
    python3 -P dh_control.py; python3 -P validate_E2.py
    python3 -P plot_union.py; python3 -P gen_tables.py; python3 -P gen_strip.py; python3 -P gen_dh.py

The results of the paper (v8) correspond to the release tagged `v8`; the SHA-256 of the binned measure at 10²¹ is recorded in `results/measure_1e21_a0.5.json` and checked by the verifier.
