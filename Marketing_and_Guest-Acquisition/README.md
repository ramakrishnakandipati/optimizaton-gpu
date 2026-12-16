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
python scripts/verify_playwright.py   # drives /apidocs and all six tabs, saves screenshots
python scripts/update_readme.py       # refreshes the end-to-end flow section
```

Without `make`, run the commands inside the [Makefile](Makefile). Set `HMO_FORCE_CPU=1` to use the CPU paths.

Chromium needs system libraries (`sudo python -m playwright install-deps chromium`). Without root, download the missing
`.deb` packages with `apt-get download`, unpack them with `dpkg-deb -x`, and point `LD_LIBRARY_PATH` at them.

## Presentation and flow documentation

* [Slide deck](presentation/Hospitality_Marketing_End_to_End.pptx): the end-to-end flow, model comparisons, metrics, scenarios, glossary.
* [High-level flow documentation](presentation/README.md): the same flow on one page, and how to rebuild the deck.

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
    UI[Streamlit, 6 tabs] -->|HTTP, or in-process| API[Flask + Flasgger]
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

## End-to-end flow

Tab 6 of the app follows the same examples through every stage: two property-nights for media spend and three guests
for offers. The section below is generated by `python scripts/update_readme.py` from
[e2e_flow.json](outputs/deliverables/e2e_flow.json). All data is synthetic. It comes from a different run than the
Optimization results further down, so iteration counts, residuals and timings differ slightly.

<!-- flow:start -->
### Flow 1 · Media spend (property-night)

#### 1 · Data

Each example is one property on one future stay night.

| Stage metric | Value |
|---|---|
| Media history rows | 7,300 |
| Property-nights to plan | 450 |
| Sold-out property-nights | 54 |
| Mean base occupancy | 76% |

|  | A: sold-out night | B: quiet night |
|---|---|---|
| Property | Palm Harbour Grand | Old Town Heritage |
| Stay night | 47 | 49 |
| Base occupancy | 100% | 48% |
| Empty rooms | 0 | 78 |
| Net rate | \$356 | \$258 |
| Demand index | 1.13 | 1.13 |
| Historical daily spend (all channels) | \$2,199 | \$2,111 |

#### 2 · Saturation curves

Adstock + Hill fit per channel turns spend into room-nights.

| Stage metric | Value |
|---|---|
| Mean fit R² | 0.92 |
| Lowest channel R² | 0.87 |
| Largest half-saturation error (Trivago) | +57% |
| Fitted on | cuda |

|  | A: sold-out night | B: quiet night |
|---|---|---|
| Room-nights from historical spend | 49.3 | 17.7 |
| Extra room-nights from +\$100 on Google Hotel Ads | 0.52 | 0.22 |
| Extra room-nights from +\$100 on TripAdvisor | 0.46 | 0.14 |
| Extra room-nights from +\$100 on Trivago | 0.53 | 0.17 |
| Extra room-nights from +\$100 on Paid Social | 0.30 | 0.13 |

#### 3 · Spend optimisation (NLP)

Maximises booking value subject to budget, minimum ROAS, empty rooms and pacing limits.

| Stage metric | Value |
|---|---|
| Total spend | \$650,000 |
| Incremental revenue | \$3,880,135 |
| ROAS | 5.97× |
| Iterations | 337 |
| KKT residual | 9.4e-05 |
| Largest violation | 1.6e-05 |

|  | A: sold-out night | B: quiet night |
|---|---|---|
| Google Hotel Ads spend: historical → optimal | \$863 → \$86 | \$746 → \$244 |
| TripAdvisor spend: historical → optimal | \$456 → \$46 | \$447 → \$93 |
| Trivago spend: historical → optimal | \$311 → \$31 | \$408 → \$75 |
| Paid Social spend: historical → optimal | \$569 → \$57 | \$510 → \$116 |
| Total spend: historical → optimal | \$2,199 → \$220 | \$2,111 → \$528 |
| Room-nights served | 0.0 of 0 empty rooms | 9.6 of 78 empty rooms |
| Occupancy after | 100% | 54% |
| Incremental revenue | \$0 | \$2,468 |
| Value of one more empty room | \$354 | \$0 |

#### 4 · Bid sheet

Optimal spend becomes a bid multiplier and maximum CPC per channel.

| Stage metric | Value |
|---|---|
| Bid rows | 1,800 |
| Cells at pacing floor | 17% |
| Median bid multiplier | 0.78× |

|  | A: sold-out night | B: quiet night |
|---|---|---|
| Google Hotel Ads: bid multiplier / max CPC | 0.32× / \$0.66 (floor) | 0.57× / \$1.20 |
| TripAdvisor: bid multiplier / max CPC | 0.32× / \$0.46 (floor) | 0.46× / \$0.66 |
| Trivago: bid multiplier / max CPC | 0.32× / \$0.35 (floor) | 0.43× / \$0.47 |
| Paid Social: bid multiplier / max CPC | 0.32× / \$0.28 (floor) | 0.48× / \$0.43 |
| Expected clicks | 519 | 773 |

![Flow 1 · Media spend (property-night)](outputs/screenshots/flow_1_media.png)

### Flow 2 · Pre-arrival offer (guest)

#### 1 · Data

Each example is one upcoming reservation.

| Stage metric | Value |
|---|---|
| Guests to decide | 50,000 |
| Randomized campaign rows | 80,000 |
| Upgrade room-nights held | 3,091 |
| Promo budget | \$200,000 |

|  | C: upgrade winner | D: other-offer winner | E: Sure Thing, no offer |
|---|---|---|---|
| Guest id | 10428 | 725 | 32463 |
| Property | Palm Harbour Grand | Azure Bay Resort | Coral Cliffs Spa |
| Arrival night / nights | 4 / 5 | 52 / 2 | 79 / 1 |
| Loyalty tier | Member | Gold | Gold |
| Booked room | Standard | Standard | Deluxe |
| Spa affinity / price sensitivity | 0.29 / 0.38 | 0.66 / 0.73 | 0.47 / 0.23 |
| Margin at stake | \$542 | \$294 | \$133 |
| True segment (hidden from models) | Persuadable | Persuadable | Sure Thing |

#### 2 · Uplift model

An X-learner predicts how much each offer changes acceptance.

| Stage metric | Value |
|---|---|
| \$35 Room Upgrade: correlation with truth | 0.93 |
| 20% Spa & Dining Credit: correlation with truth | 0.92 |
| 2,500 Bonus Loyalty Points: correlation with truth | 0.86 |
| Mean error (PEHE) | 0.042 |
| Fitted on | cuda |

|  | C: upgrade winner | D: other-offer winner | E: Sure Thing, no offer |
|---|---|---|---|
| Acceptance with no offer | 31% | 27% | 77% |
| Uplift, \$35 Room Upgrade: predicted (true) | +20.3% (+13.3%) | +19.9% (+19.0%) | -7.6% (-4.0%) |
| Uplift, 20% Spa & Dining Credit: predicted (true) | +3.2% (+10.2%) | +28.0% (+25.4%) | -4.5% (-3.0%) |
| Uplift, 2,500 Bonus Loyalty Points: predicted (true) | +5.8% (+6.0%) | +18.2% (+16.0%) | -1.4% (-2.0%) |

#### 3 · Offer value

Net value = uplift × margin at stake − expected subsidy. Shadow prices then charge each offer for the scarce upgrade rooms and budget it uses.

| Stage metric | Value |
|---|---|
| Guest × offer variables | 150,000 |
| With positive value | 86,325 |
| Budget shadow price | 2.52 |
| Mean upgrade shadow price | \$18.94 |

|  | C: upgrade winner | D: other-offer winner | E: Sure Thing, no offer |
|---|---|---|---|
| \$35 Room Upgrade: net value → after shadow prices | \$92.38 → \$6.76 | \$41.96 → -\$12.66 | -\$34.42 → -\$95.46 |
| 20% Spa & Dining Credit: net value → after shadow prices | \$6.80 → -\$19.63 | \$52.12 → -\$23.85 | -\$36.39 → -\$112.83 |
| 2,500 Bonus Loyalty Points: net value → after shadow prices | \$24.06 → \$5.62 | \$44.44 → \$21.44 | -\$17.01 → -\$55.01 |

#### 4 · Allocation (LP + rounding)

At most one offer per guest, within upgrade rooms and the promo budget.

| Stage metric | Value |
|---|---|
| \$35 Room Upgrade | 1,152 |
| 20% Spa & Dining Credit | 5,779 |
| 2,500 Bonus Loyalty Points | 12,580 |
| No Offer | 30,489 |
| Expected margin lift | \$1,026,166 |
| Expected subsidy | \$200,000 |
| Gap to LP bound | 0.44% |
| Iterations | 256 |
| Largest violation | 0.0e+00 |

|  | C: upgrade winner | D: other-offer winner | E: Sure Thing, no offer |
|---|---|---|---|
| Decision | \$35 Room Upgrade | 2,500 Bonus Loyalty Points | No Offer |
| Acceptance probability | 51% | 46% | 77% |
| Expected subsidy | \$17.92 | \$9.15 | \$0.00 |
| Expected net margin | \$92.38 | \$44.44 | \$0.00 |
| CRM payload | row sent | row sent | not sent |

#### 5 · Scored on ground truth

The synthetic truth grades the decision against targeting the most likely bookers.

| Stage metric | Value |
|---|---|
| Sure Things targeted: optimised / naive | 31 / 9,415 |
| Subsidy on Sure Things: optimised / naive | \$495 / \$195,340 |
| True incremental margin: optimised / naive | \$885,308 / -\$280,749 |
| Upgrade overbooking probability | 13% |

|  | C: upgrade winner | D: other-offer winner | E: Sure Thing, no offer |
|---|---|---|---|
| True margin of the decision | \$56.55 | \$38.03 | \$0.00 |
| Naive rule would pick (most likely accepted) | \$35 Room Upgrade | 20% Spa & Dining Credit | 2,500 Bonus Loyalty Points |
| True margin of that offer, if sent | \$56.55 | \$45.14 | -\$18.26 |

![Flow 2 · Pre-arrival offer (guest)](outputs/screenshots/flow_2_offers.png)

### Flow 3 · Closed loop and overall results

#### Closed loop

Ad-driven bookings remove upgrade rooms; upgrade shadow prices lower the value of a new booking.

| Stage metric | Value |
|---|---|
| Rounds | 3 |
| Converged | yes |
| Spend change in last round | 0.22% |
| New room-nights | 10,883 |

|  | A: sold-out night | B: quiet night |
|---|---|---|
| Net rate → value of a new booking | \$356.50 → \$353.89 | \$257.62 → \$257.62 |
| Deluxe upgrade rooms: before → after ad bookings | 5 → 5.0 | 7 → 5.0 |
| Deluxe upgrade shadow price | \$0.56 | \$0.00 |
| Oceanfront Suite upgrade rooms: before → after ad bookings | 2 → 2.0 | 3 → 2.0 |
| Oceanfront Suite upgrade shadow price | \$31.19 | \$0.00 |

#### Overall results

Whole horizon, model estimates on synthetic data. The historical plan is scored on the same fitted curves. It spends more than the optimised plan, so compare revenue at equal spend too.

| Stage metric | Value |
|---|---|
| Media spend: historical → optimised | \$953k → \$650k |
| Revenue: historical plan → optimised | \$4.14M → \$3.88M |
| Revenue at equal spend: historical mix → optimised | \$3.55M → \$3.88M |
| ROAS: historical → optimised | 4.34× → 5.97× |
| Net contribution after marginal cost and spend | \$2,564,505 |
| Offer margin lift (model) | \$1,026,166 |
| Offer margin (ground truth): optimised / naive | \$885k / -\$281k |
| Largest constraint violation | 1.6e-05 |
| Solve time: NLP / offer LP | 1.40 s / 0.06 s |
| GPU speedup at this size: NLP / LP | 0.20× / 45.22× |

|  | A: sold-out night | B: quiet night |
|---|---|---|
| Spend: historical → optimised | \$2,199 → \$220 | \$2,111 → \$528 |
| Revenue: historical mix at the optimised budget | \$0 | \$3,865 |
| Revenue: historical → optimised | \$0 → \$0 | \$4,562 → \$2,468 |

|  | C: upgrade winner | D: other-offer winner | E: Sure Thing, no offer |
|---|---|---|---|
| Offer | \$35 Room Upgrade | 2,500 Bonus Loyalty Points | No Offer |
| Expected net margin | \$92.38 | \$44.44 | \$0.00 |

![Flow 3 · Closed loop and overall results](outputs/screenshots/flow_3_overall.png)
<!-- flow:end -->

## Optimization results

<!-- results:start -->
Measured 2026-12-15 on NVIDIA GeForce RTX 3090 by `python presentation/model_study.py`; raw numbers in [model_study.json](presentation/model_study.json). All data is synthetic.

### Overall

| Metric | Value |
|---|---|
| Media spend | \$650k |
| Incremental room revenue (closed loop) | \$3.88M |
| Blended ROAS | 5.97x |
| Net contribution after marginal cost and spend | \$2.56M |
| Offer margin lift (model estimate) | \$1.03M |
| Offer margin, ground truth: optimised / propensity targeting | \$885k / -\$281k |
| Sure Things targeted: optimised / propensity targeting | 31 / 9,415 |
| Upgrade overbooking probability | 13% |

### Solver convergence

| Solver | Variables | Iterations | Seconds | Stopping measure | Largest violation |
|---|---|---|---|---|---|
| Spend NLP | 2,250 | 322 | 1.40 | KKT residual 7.0e-05 | 4.2e-05 |
| Offer LP | 86,325 | 256 | 0.14 | gap to LP bound 0.44% | 0.0e+00 |

### Media response models

| Model | Fit R2 | Curve error | True revenue | True ROAS |
|---|---|---|---|---|
| Adstock + Hill (used) | 0.917 | 0.43% | \$3.96M | 6.09x |
| Hill, no carry-over | 0.864 | 0.30% | \$3.91M | 6.02x |
| Adstock + simple saturation (γ = 1) | 0.914 | 0.73% | \$3.95M | 6.08x |
| True curves (upper bound) | 1.000 | 0.00% | \$3.96M | 6.09x |
| Historical mix at the same budget (no model) | - | - | \$3.63M | 5.59x |
| Even split (no model) | - | - | \$3.55M | 5.46x |

### Uplift models

| Model | PEHE | Correlation | Qini | Sure Things targeted | True margin |
|---|---|---|---|---|---|
| X-learner (used) | 0.042 | 0.90 | 0.0136 | 29 | \$933k |
| T-learner | 0.052 | 0.87 | 0.0125 | 69 | \$899k |
| S-learner | 0.035 | 0.95 | 0.0140 | 2 | \$1.03M |
| True uplift (upper bound) | 0.000 | 1.00 | 0.0141 | 0 | \$1.04M |
| Propensity targeting (no uplift model) | - | - | - | 9,093 | -\$283k |

**The S-learner baseline beats the X-learner that the application uses** on every measure in this run. It has been compared on one data seed only.

### Coordination policies

| Policy | True total value | Upgrade room-nights over-promised |
|---|---|---|
| Separate solves (no feedback) | \$3.57M | 2,407 |
| One pass: media then offers | \$3.52M | 0 |
| Closed loop (used) | \$3.52M | 0 |

Separate solves score higher only because they hand out rooms that ad-driven bookings will occupy.

### GPU against CPU (seconds)

| Spend NLP variables | PyTorch CUDA | PyTorch CPU | SciPy trust-constr |
|---|---|---|---|
| 90 | 0.52 | 0.09 | 0.06 |
| 450 | 0.83 | 0.16 | 78.70 (failed) |
| 2,250 | 1.31 | 0.54 | 11.47 |
| 9,000 | 1.36 | 0.77 | - |
| 36,000 | 1.50 | 2.36 | - |
| 144,000 | 4.00 | 8.70 | - |

| Offer LP variables | PDHG CUDA | cuOpt | SciPy HiGHS |
|---|---|---|---|
| 17,132 | 0.29 | 0.24 | 0.24 |
| 86,325 | 0.09 | 0.28 | 3.30 |
| 344,022 | 0.43 | 1.07 | 51.31 |
<!-- results:end -->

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
src/flow.py  end-to-end walkthrough (tab 6)
src/api/     app (Flask), service (shared state)
src/ui/      streamlit_app
src/viz/     Plotly and matplotlib charts
presentation/  slide deck, its builder, model study, scenario screenshots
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
![End-to-end flow](outputs/screenshots/tab6_end_to_end_flow.png)
