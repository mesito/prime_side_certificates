# Prime-side certificates against off-line zeros — companion code and results (v12)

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

The analytic theorem is unconditional. The numerical certificates are proofs under hypothesis (F) of Section 8.5:
(i) the libm functions have relative error ≤ η = 4u = 2⁻⁵¹ (componentwise for complex exp/sinh, complex division ≤ 8u),
tested empirically by `test_libm.py` but not proved; (ii) mpmath's interval routines (`mpmath.iv`, used only for the
phase anchors) return enclosures; (iii) the 30-digit mpmath value of Ψ(γ₀) = Re ψ(¼ + iγ₀/2) − log π (the quantity
actually used) has relative error ≤ 10⁻²⁵ (checked against 60 digits at every use).

Every parameter of a certificate (centre, cutoff, target, kernel parameters, weights, h₁) is the binary64 number stored
in hexadecimal in the certificate file; decimals in the paper are rounded. The level h₁ of a sub-strip certificate is
stored (`h1_exact`) and verified as the smallest double ≥ the decimal level (`h1`), so that "depth > h₁" holds for the
decimal value.

## Scripts

| script | purpose |
|---|---|
| `wdcert.py` | kernels v = (a cosh h t + b sinh h t) cos²(πt/L) defined by their stored doubles; closed forms of v̂, K, k, g_v; floating-point model and certified rounding bounds `vhat_err`, `K_err`, `autocorr_err`; L¹ constants with proved quadrature/rounding errors; certified suprema over \|c\| ≤ H with the Leibniz Lipschitz-in-c majorant (Lemma 5.2); prime side with certified error (Section 8.1); archimedean and pole terms; tail bound (Lemma 4.1) |
| `ddphase.py` | cos(γ₀ log n) in double-word arithmetic (Joldes–Muller–Popescu 2017 algorithms with proved error bounds); anchors from 50-digit interval enclosures (`mpmath.iv`); reduction mod 2π in two steps with the range of the remainder asserted; bound `wdcert.eps_phase`; `python3 -P ddphase.py 20000` tests the reduction and the phases against 60 digits |
| `cells.py` | cell verifications with exact dyadic endpoints: on-line domination, boundary of the sub-strip (Lemma 5.3), depth coverage, D_a with rounding bound |
| `certify2.py` | dictionary of 116 kernels, linear programme, `Centre` |
| `run4.py` | grid certificates (Tables 2–4) |
| `strip_cert.py` | sub-strip certificates, Theorem 1.1(d): `python3 -P strip_cert.py <ds> <alpha> <idx> <h1,...> <y0,...:y0,...>` |
| `stream_1e21.py` | binned prime measure at γ₀ = 10²¹ (writes `results/measure_1e21_a0.5.*` with its SHA-256) |
| `export_certs.py` | writes the self-contained certificate files `certificates/*.json` from `results/` |
| `verify_cert.py` | LP-independent verifier: `python3 -P verify_cert.py [--rebuild-measure [--save-measure]] certificates/<file> ...` → `verified/`; checks the input against the hypotheses of Theorem 1.1 (γ₀ ≥ 20, 1 ≤ U ≤ γ₀/2, finite parameters, L_v ≤ L, 0 < h₀ ≤ ½, |u₀| ≤ U; sub-strip: 1 ≤ U₁ < U, 0 < h₁ < ½, u₀ = 0), rounds the margin down and D_a (+ Cap_a) up, rejects non-finite values, matches grid targets by a canonical key |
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
  `results/measure_1e21_a0.5.json` its metadata (N, number of primes, the computed Σ_w and the length of the longest
  summation path, from which the verifier forms a proved upper bound of Σ_w, number of accumulation chunks, SHA-256 of the array).

## Results

* `results/results4_*.jsonl`, `results/results_strip_*.json` — what the programme found (LP output).
* `certificates/cert4_*.json`, `certificates/cert_strip_*.json` — the exported certificates (input of the verifier).
* `verified/verified4_*.json` (+ `*_union.npy`, region arrays on cells [i,i+1]·2⁻¹⁰ × [j,j+1]·2⁻¹⁰), `verified/verified_strip_*.json` —
  the verifier's output: per certificate the final weights, the kernel parameters, W_j, Err_j, Tail_j of every kernel,
  the number of cells, D_a, ε_D, Marg_a, slack, and for sub-strips the worst boundary cell, Cap_a and the certified depth range.

## Reproducing the paper

    sha256sum -c MANIFEST.sha256          # integrity of every file of the release
    python3 -P test_libm.py && python3 -P test_closed_forms.py && python3 -P ddphase.py 20000
    python3 -P verify_cert.py --rebuild-measure certificates/*.json
    python3 -P dh_control.py; python3 -P validate_E2.py
    python3 -P plot_union.py; python3 -P gen_tables.py; python3 -P gen_strip.py; python3 -P gen_dh.py

The results of the paper (v12) correspond to the release tagged `v12`. `MANIFEST.sha256` lists the SHA-256 of every file
of the release; the SHA-256 of `MANIFEST.sha256` itself is printed in Section 13 of the paper. The SHA-256 of the binned
measure at 10²¹ is recorded in `results/measure_1e21_a0.5.json` and checked by the verifier.

## Changes from v11

* Davenport–Heilbronn control: Hypothesis 11.1 now allows logarithmic growth, |E_f(t)| ≤ 0.5 log t + 10 for t ≥ 10
  (v11: |E_f(t)| ≤ 3 for all t, which the O(log t) theorem does not justify); `wdcert.tail_bound(kind='dh')` uses
  0.5 log(γ₀+U) + 10 and the growth 0.5 u/γ₀; `dh_control.py` records the observed E_f on [10, 400] and was rerun.
* The certificates for ζ are untouched (two files re-verified bitwise identical).

## Changes from v10

* `cells.verify_online`: the lower value |v̂| − δ − λ·r of Lemma 5.1 is computed with both subtractions rounded downward and
  λ·r rounded upward (the relative factor γ_{3J+10} cannot cover the rounding of a difference; code unchanged since v7).
* `wdcert.nsum`: proof by the product inequality (k = m − 1 + ℓ perturbations, S ≤ (1 + γ_k)·S̃ for every k with ku < 1);
  ℓ counts a library function as 4 and an exponential e^x also 2.02|x| (`exp_ops`).
* `verify_cert.py`: after a rescaling with s > 1 the on-line domination is verified again; exact metadata check of the
  stored 10²¹ measure (centre, α, L_c, L, N, number of bins).
* The 10²¹ measure was rebuilt from the primes again (bitwise identical to the stored one) and all 264 certificates re-verified.

## Changes from v9

* Positive sums: every bound that is a computed sum of m non-negative terms (each with ≤ ℓ roundings) is multiplied by
  1 + γ_{m+ℓ+2} (`wdcert.nsum`), valid for any order of the additions; v9 used fixed allowances (e.g. γ₄) for sums of up
  to 116 terms (Lipschitz constants, capacity, ε_D, kernel rounding bounds, trapezoid sums, sums over the bins).
* `vhat_err` and `kerr_uniform`: where the code returns E(0) = L for |q̃| < 10⁻¹², the error |E(q) − L| ≤ |q|²L³/24·e^{|q|L/2}
  is added (v9: a linear bound in `vhat_err`, nothing in `kerr_uniform`).
* `verify_cert.py`: input checked against Theorem 1.1 (γ₀ ≥ 20, 1 ≤ U, 1 ≤ U₁, h₁ < ½, u₀ = 0 for sub-strip targets).
* `ddphase.py`: the bound for the first quotient of the reduction corrected to |k − ⌊a/2π⌋| ≤ 2.4u|a|/2π + 1 (the code was
  unchanged; its range assertion already covered it).
* All 264 certificates re-verified with the stored 10²¹ measure (SHA-256 checked).

## Changes from v8

* `verify_cert.py`: grid targets matched by a canonical key (v8 compared 0.5 with 0.49999999999999994 and marked
  certified grid values as not certified in the scan summary, hence in Table 1 and in the notes of Table 2; the
  certificates themselves were unaffected); input validation; downward rounding of the margin, upward rounding of
  D_a + ε_D (+ Cap_a); non-finite values rejected; exact radius of the region cells.
* `ddphase.py`: second reduction step (v8 could return remainders outside [0, 2π) for arguments above 2⁵³·2π, e.g. 18.12
  for 5·10¹⁷: correct cosine, but outside the range assumed by the error bound); interval anchors.
* `wdcert.py`: Σ_w (and its partial sums) replaced by proved upper bounds of the computed sums; allowance for the two final
  additions of W; 60-digit check of the archimedean constant.
* `export_certs.py`: h₁ stored as the smallest double ≥ the decimal level (0.15 and 0.175 had nearest doubles below).
* The 10²¹ measure was rebuilt from the primes with the new phase code and re-saved; all 264 certificates re-verified.
