# Prime-side certificates against off-line zeros — companion code and results (v7)

Companion repository of *Prime-side certificates against off-line zeros of the Riemann zeta function:
sign-structured test functions in the Weil explicit formula* (M. Ismail, Technical University of Sofia, December 2026).

All paths below are relative to this folder. Python ≥ 3.11, `pip install -r requirements.txt`; run scripts with `python3 -P`.

## Architecture

    certificate generator (LP)  ──►  results/  (weight vectors a, targets)
                                        │
    independent verifier         ──►  verified/ (every premise of Theorem 1.1 re-derived)  ──►  tables of the paper

The tables are generated from `verified/` only. The verifier (`verify_cert.py`) does not solve any linear programme:
it rebuilds the kernels from their parameters, recomputes the prime side from the primes with certified error bounds,
the tails, the on-line domination (adaptive cells), the target inequality with the rounding bound, the excluded regions,
and for sub-strip certificates the boundary cells, the ring capacity and the depth coverage.

## Scripts

| script | purpose |
|---|---|
| `wdcert.py` | kernels v = (a cosh h t + b sinh h t) cos²(πt/L) defined by their stored doubles; closed forms of v̂, K, k, g_v; floating-point model and certified rounding bounds `vhat_err`, `K_err`, `autocorr_err` (Section 8.5); L¹ constants N1, T1, D2, D2t, D3, D3t with proved quadrature/rounding errors; certified suprema over \|c\| ≤ H with the Leibniz Lipschitz-in-c majorant (Lemma 5.2); prime side with certified error (Section 8.1); archimedean and pole terms; tail bound (Lemma 4.1) |
| `ddphase.py` | double-double phases cos(γ₀ log n), error bound `wdcert.eps_phase` |
| `cells.py` | all cell verifications: on-line domination (adaptive bisection, Lemma 5.1), boundary of the sub-strip (Lemma 5.3), depth coverage, D_a with rounding bound |
| `certify2.py` | dictionary of 116 kernels, linear programme, `Centre` (prime-side data of a centre) |
| `run4.py` | certificates at the grid targets (Tables 2–4): `python3 -P run4.py <E2\|E3\|B\|1e21> <alpha> <idx,...> [--region]` |
| `stream_1e21.py` | segmented sieve and binned prime measure at γ₀ = 10²¹ (writes `results/measure_1e21_a0.5.*`) |
| `strip_cert.py` | sub-strip certificates, Theorem 1.1(d) (Table 6): `python3 -P strip_cert.py <ds> <alpha> <idx> <h1,...> <y0,...:y0,...>` |
| `verify_cert.py` | independent verifier: `python3 -P verify_cert.py results/<file> ...` → `verified/` |
| `dh_function.py`, `dh_control7.py` | Davenport–Heilbronn function and negative control (Section 11) → `results/results_dh.json` |
| `validate_E2.py` | explicit-formula identity against the LMFDB zeros (Section 9) → `results/validate_E2.json` |
| `test_closed_forms.py` | closed forms vs quadrature, decay/Lipschitz bounds, dictionary structure (assertions) |
| `test_libm.py` | empirical check of hypothesis (F) on the machine at hand (assertions) |
| `gen_tables7.py`, `gen_strip7.py`, `plot_union7.py` | LaTeX tables and figure of the paper from `verified/` → `tex/` |

## Data

* `data/lmfdb_zeros_parsed.npy` — 772 719 zeros of ζ near 8.44·10⁹ (LMFDB, D. J. Platt), float64;
  `data/zeros_E3.npy` (near 3.06·10¹⁰), `data/zeros_B.npy` (10 581 zeros near 3.000175·10¹²) — used only to choose
  the centres and (E2) to validate the identity; the certificates use no zero.
* `results/measure_1e21_a0.5.npy` — binned prime measure M_b = Σ_n Λ(n) n^{-1/2} cos(10²¹ log n) ω_b(log n) over all prime
  powers n ≤ N = 12 615 662 610 (π(N) = 568 055 755 primes), on the grid b·2·10⁻⁵, **1 162 913 bins**;
  `results/measure_1e21_a0.5.json` its metadata (N, number of primes, Σ_w, number of accumulation chunks).

## Results

* `results/results4_<ds>_a<alpha>.jsonl` — certificates found by the programme (one record per centre).
* `results/results_strip_<ds>_a<alpha>_<idx>_h<h1>[ _mf1.0].json` — sub-strip certificates.
* `verified/verified4_*.jsonl`, `verified/verified_strip_*.json`, `verified/union_*.npy` — the verifier's output:
  per certificate the final a, the kernel parameters, W_j, Err_j, Tail_j of every active kernel, the number of cells,
  D_a, ε_D, Marg_a, slack, and for sub-strips the worst boundary cell, Cap_a and the certified depth range.

## Reproducing the paper

    python3 -P test_libm.py && python3 -P test_closed_forms.py
    python3 -P verify_cert.py results/results4_*.jsonl results/results_strip_*.json
    python3 -P dh_control7.py; python3 -P validate_E2.py
    python3 -P plot_union7.py; python3 -P gen_tables7.py; python3 -P gen_strip7.py

The floating-point bounds are proved under hypothesis (F) of Section 8.5 (relative error of the libm functions ≤ 2 ulp);
`test_libm.py` checks it empirically; no interval arithmetic is used.
