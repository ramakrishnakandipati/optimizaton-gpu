# Hospitality Marketing & Guest Acquisition Optimization

Two optimizers joined in one closed loop, GPU-first with a CPU fallback:

* **Macro:** allocate paid-media spend over channel × property × stay night (convex NLP).
* **Micro:** choose at most one pre-arrival offer per guest (large-scale LP, rounded to integers).

All data is synthetic. Revenue and margin figures are model estimates for that synthetic world, not evidence of real-world lift.

## Quick start

Verified on WSL2 Ubuntu 24.04, Python 3.12, RTX 3090 (CUDA 12.9), conda env `opt_gpu_env`.

```bash
cd Marketing_and_Guest-Acquisition
make setup      # install requirements and Chromium
make test       # 30 tests
make optimize   # data -> training -> closed loop -> benchmarks -> outputs/  (about 4 minutes)
make api        # http://127.0.0.1:5000/apidocs
make ui         # http://127.0.0.1:8501  (works with or without the API running)
python scripts/verify_playwright.py   # drives /apidocs and all five tabs, saves screenshots
```

Without `make`, run the commands inside the [Makefile](Makefile). Set `HMO_FORCE_CPU=1` to use the CPU paths.

Chromium needs system libraries (`sudo python -m playwright install-deps chromium`). Without root, download the missing
`.deb` packages with `apt-get download`, unpack them with `dpkg-deb -x`, and point `LD_LIBRARY_PATH` at them.

## Architecture

```mermaid
flowchart LR
    D[(Synthetic PMS,<br/>media, CRM, campaign)] --> M[Adstock + Hill fit<br/>PyTorch]
    D --> U[X-learner uplift<br/>XGBoost]
    M --> N[Macro: convex NLP<br/>augmented Lagrangian + L-BFGS]
    U --> L[Micro: offer LP<br/>PDHG + parallel rounding]
    N -- "new room-nights shrink<br/>upgrade inventory" --> L
    L -- "upgrade shadow prices lower<br/>the value of a new booking" --> N
    N --> O1[Bid sheet]
    L --> O2[CRM offer payload]
    N --> O3[Shadow prices]
    L --> O3
```

```mermaid
flowchart TB
    UI[Streamlit, 5 tabs] -->|HTTP, or in-process| API[Flask + Flasgger]
    API --> S[Service]
    S --> ML[src/ml]
    S --> OPT[src/optimizers]
    OPT --> GPU{CUDA?}
    GPU -->|yes| T[torch CUDA, cuOpt]
    GPU -->|no| C[torch CPU, SciPy HiGHS]
```

## Formulations

### Marketing NLP

For channel `c`, property `p`, stay night `t`: adstock `a_t = x_t + λ_c a_{t-1}` and response
`R_cpt = α_cpt · a^γ / (a^γ + κ^γ)`.

```
max   Σ_pt M_pt y_pt  −  ε Σ x
s.t.  y_pt ≤ Σ_c R_cpt(x)                      (value of demand, μ)
      0 ≤ y_pt ≤ empty rooms_pt                (value of a room, λ_occ)
      Σ x ≤ B                                  (λ_budget)
      Σ_pt M_pt y_pt ≥ ROAS_min · Σ x          (μ_roas)
      L ≤ x ≤ U
```

Three choices differ from the usual textbook statement:

1. **`γ ≤ 1`** in both the synthetic truth and the fit, so `R` is concave. S-shaped curves would make the problem non-convex.
2. **Served bookings `y`.** Writing the occupancy cap as `bookings(x) ≤ capacity` is non-convex even with concave curves.
   With `y`, the problem is convex. Demand that carry-over pushes onto a full night is turned away and earns nothing.
3. **`ε = 0.01`** stops money with no value being spent when the budget is slack. `λ_budget + ε` is the marginal revenue per dollar.

Solver: augmented Lagrangian with a projected L-BFGS inner loop, exact autograd gradients, and the exact Hessian diagonal
as the initial scaling. The same code runs on CPU. SciPy `trust-constr` and `SLSQP` are independent references
(`backend="scipy"`). The CPU fallback is the torch solver, not SciPy, because `trust-constr` failed to converge on one of
the benchmark sizes.

Bid sheet: `multiplier = (x* / historical spend)^(1/2)`, clipped to 0.3–2.0, applied to the base CPC and commission. It assumes
spend scales with the square of the bid; replace this with each platform's measured bid response.

### Offer LP

```
max   Σ_ij (τ_ij m_i − cost_ij) z_ij           cost_ij = p_ij · face cost_j
s.t.  Σ_j z_ij ≤ 1                             one contact per guest
      Σ_{i in house on night t} p_ij z_ij ≤ rooms_rt     per room tier and night (μ_rt)
      Σ_ij cost_ij z_ij ≤ promo budget         (λ_budget)
      z ∈ {0,1}
```

`m_i` is 35% of the stay's room revenue. The upgrade offer goes to the next tier up (Standard → Deluxe, Deluxe → Oceanfront
Suite), and a multi-night stay uses a room on every night. Variables with non-positive margin are removed before solving.

Solver: restarted PDHG with diagonal scaling in PyTorch CUDA, then a parallel priority auction on the GPU that only accepts
offers that fit. cuOpt is a second GPU backend; SciPy HiGHS (`linprog`, `milp`) runs on CPU.

## Results

One run of `scripts/run_e2e_pipeline.py`: 5 properties, 90 stay nights, 4 channels, 50,000 guests, 80,000 campaign rows.
Full numbers: `outputs/logs/benchmark.json` (generated, not committed).

### Models against ground truth

| Channel | adstock fit / true | γ fit / true | κ fit / true | R² |
|---|---|---|---|---|
| Google Hotel Ads | 0.36 / 0.35 | 0.85 / 0.85 | 931 / 900 | 0.96 |
| TripAdvisor | 0.47 / 0.45 | 0.75 / 0.75 | 802 / 700 | 0.93 |
| Trivago | 0.32 / 0.30 | 0.63 / 0.70 | 944 / 600 | 0.87 |
| Paid Social | 0.66 / 0.65 | 0.95 / 0.95 | 1607 / 1400 | 0.91 |

Trivago's half-saturation is over-estimated by more than half, so treat its curve with caution.

| Offer (X-learner) | Correlation with true uplift | PEHE | Qini (oracle) |
|---|---|---|---|
| $35 Room Upgrade | 0.93 | 0.043 | 0.0167 (0.0157) |
| 20% Spa & Dining Credit | 0.92 | 0.046 | 0.0137 (0.0146) |
| 2,500 Bonus Points | 0.86 | 0.038 | 0.0105 (0.0119) |

A Qini above the oracle's is sampling noise on the held-out rows.

### Business outputs (closed loop, converged in 3 rounds)

| Metric | Value |
|---|---|
| Incremental room revenue | $3.88M on $650k spend (ROAS 5.97) |
| Offer margin lift (model estimate) | $1.03M, within 0.44% of the LP bound |
| Sold-out property-nights (54) | every channel at its pacing floor (6% of cells elsewhere) |
| Mean spend per property-night | $212 sold out vs $1,439 below 65% occupancy |
| Budget shadow price | 2.42 $/$ (media-only solve at $650k) |

Offer allocation against naive propensity targeting with the same budget and rooms, scored on ground truth:

| | Optimised | Naive |
|---|---|---|
| Sure Things targeted | 31 | 9,415 |
| Subsidy spent on Sure Things | $495 | $195k |
| True incremental margin | $885k | −$281k |

### Convergence and constraints

| | Iterations | Stopping measure | Largest violation |
|---|---|---|---|
| NLP (2,250 variables) | 299 | KKT residual 8.8e-5 | 1.4e-5 room-nights before final clean-up |
| Offer LP (86,325 variables) | 256 | primal residual and duality gap ≤ 1e-4 | 0 (integer solution) |

### GPU against CPU (seconds)

| Marketing NLP variables | 90 | 450 | 2,250 | 9,000 | 36,000 | 144,000 |
|---|---|---|---|---|---|---|
| PyTorch CUDA | 0.49 | 0.57 | 1.21 | 1.36 | 1.44 | 3.85 |
| PyTorch CPU (same algorithm) | 0.08 | 0.18 | 0.41 | 0.77 | 2.08 | 8.14 |
| SciPy trust-constr | 0.06 | 73.5 (not converged) | 11.2 | – | – | – |

| Offer LP variables | 17,132 | 86,325 | 344,022 |
|---|---|---|---|
| PyTorch CUDA PDHG | 0.22 | 0.09 | 0.39 |
| cuOpt (GPU) | 0.18 | 0.24 | 1.08 |
| SciPy HiGHS (CPU) | 0.24 | 3.14 | 48.77 |

* **The GPU is slower for the marketing NLP at the default size** (about 4× slower than the same code on CPU). It wins from
  somewhere between 9,000 and 36,000 variables.
* **The offer LP is where the GPU pays off:** about 35× faster than HiGHS at 86k variables and over 100× at 344k.
* Larger sizes are built by copying the portfolio (NLP) or resampling guests (LP).
* Timings move from run to run; the speedup on the dashboard is measured live and will not match this table exactly.

## Limitations

* **Upgrade rooms are capped in expectation.** In simulation, actual acceptances exceed the rooms held on 13% of
  tier-nights in the closed loop. Hold back a safety margin if overbooking upgrades is costly.
* **Some shadow prices are not unique.** Where a tier-night has almost no upgrade rooms, the price can jump between loop
  rounds. Loop convergence is tested on the spend plan, not on individual prices.
* **Not implemented:** an interior-point method, Bayesian inference for the media model (it is a multi-start point estimate),
  TarNet and R-learner. CuPy is detected and reported, but the solvers use PyTorch.
* The uplift model relies on a **randomized** campaign. Observational CRM data would need propensity correction and more care.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/health` | GPU telemetry, backends, model status |
| POST | `/api/v1/data/generate` | New synthetic dataset |
| POST | `/api/v1/ml/train` | Fit curves and uplift models |
| POST | `/api/v1/optimize/marketing-nlp` | Spend, bid multipliers, shadow prices, timing |
| POST | `/api/v1/optimize/offers-lp` | Assignments, margin, shadow prices, audit |
| POST | `/api/v1/optimize/closed-loop` | Full pipeline and CSV deliverables |

## Layout

```
config/      default_config.yaml
src/core/    device, logger, schemas
src/data/    synthetic generator
src/ml/      mmm_saturation, uplift_cate
src/optimizers/  gpu_nlp_mmm, gpu_lp_uplift, pipeline_orchestrator
src/api/     app (Flask), service (shared state)
src/ui/      streamlit_app
src/viz/     Plotly and matplotlib charts
tests/  scripts/  outputs/
```

## Charts

![Fitted saturation curves](outputs/plots/01_hill_curves.png)
![Budget frontier](outputs/plots/02_budget_frontier.png)
![Spend reallocation](outputs/plots/03_spend_reallocation.png)
![Uplift and allocation](outputs/plots/04_uplift_allocation.png)
![Solver convergence](outputs/plots/05_solver_convergence.png)
![GPU against CPU](outputs/plots/06_gpu_vs_cpu_benchmark.png)

Interactive versions are in [outputs/interactive/](outputs/interactive/).

## Screenshots

![Swagger UI](outputs/screenshots/swagger_apidocs.png)
![Executive overview](outputs/screenshots/tab1_executive_overview.png)
![Media and meta-search](outputs/screenshots/tab2_media_meta_search.png)
![Offers and loyalty](outputs/screenshots/tab3_offers_loyalty.png)
![Solver diagnostics](outputs/screenshots/tab4_solver_diagnostics.png)
![API inspector](outputs/screenshots/tab5_api_inspector.png)
