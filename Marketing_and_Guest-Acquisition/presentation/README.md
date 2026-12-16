# End-to-end flow: high-level documentation

Deck: [Hospitality_Marketing_End_to_End.pptx](Hospitality_Marketing_End_to_End.pptx). All data is synthetic.

## What the system decides

How much to spend on each ad channel, for each property and stay night, and which pre-arrival offer each guest gets.

```mermaid
flowchart LR
    subgraph Media["Media flow (macro)"]
        A1[1 Spend and booking history] --> A2[2 Adstock + Hill curves] --> A3[3 Spend optimiser, NLP] --> A4[4 Bid sheet]
    end
    subgraph Offer["Offer flow (micro)"]
        B1[1 Reservations and randomized campaign] --> B2[2 Uplift model] --> B3[3 Allocation, LP + rounding] --> B4[4 CRM payload]
    end
    A3 -- "ad-driven bookings remove upgrade rooms" --> B3
    B3 -- "upgrade shadow prices lower booking value" --> A3
```

## Stage by stage

| Stage | Input | Method | Output | Health check |
|---|---|---|---|---|
| Media data | 365 days of spend and bookings | Synthetic generator | History per channel and property | Sold-out nights present |
| Saturation curves | History | Adstock + Hill, multi-start Adam | Curve per channel | Fit R2, recovery of true values |
| Spend optimiser | Curves, empty rooms, budget, ROAS floor | Augmented Lagrangian + L-BFGS | Spend per channel, property, night | KKT residual and violations within 1e-4 |
| Bid sheet | Optimal spend | Spend-to-bid rule | Bid multiplier, max CPC, commission | Cells at pacing floor |
| Offer data | Reservations, randomized campaign | Synthetic generator | Guest features | Campaign is randomized |
| Uplift | Campaign | X-learner on XGBoost | Change in acceptance per offer | PEHE, Qini |
| Allocation | Uplift, rooms, promo budget | PDHG LP, parallel rounding | One offer or none per guest | Gap to LP bound, zero violations |
| Closed loop | Both | Damped iteration | Consistent plan | Spend change below 1% |

## How to read the numbers

* **Model estimate:** what the optimiser expects, using fitted models.
* **True value:** the same decision scored on the hidden synthetic truth. Comparisons between models use this.
* **Closed-loop revenue** is lower than media-only revenue because bookings are valued net of the upgrade room they displace.

## Deck contents

Executive summary, overview, media flow, offer flow, closed loop, model and solver comparisons, overall / flow / stage
metrics, optimisation results log, scenarios told through app screenshots, limitations, recommendations, and an appendix
with formulations, scoring method, glossary and abbreviations.

## Rebuild

From `Marketing_and_Guest-Acquisition/`:

```bash
python scripts/verify_playwright.py          # outputs/deliverables/e2e_flow.json and app screenshots
python presentation/model_study.py           # model_study.json (GPU, about 5 minutes)
python presentation/capture_scenarios.py     # presentation/screenshots/
NODE_PATH=<node_modules with pptxgenjs 3> node presentation/build_deck.js <theme helper dir>
python scripts/update_readme.py              # generated README sections
```

`<theme helper dir>` is optional: a folder holding `scripts/apply_theme.js`, which writes the deck's colours into the
PowerPoint theme. Without it the deck uses the default Office theme colours.
