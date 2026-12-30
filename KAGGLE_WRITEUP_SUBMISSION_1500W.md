# FurShield Care-Bowl: Zero-Cost Client-Side ML Fundraising for Invisible Long-Stay Rescues

**License:** Apache-2.0 (code & webapp) · CC BY 4.0 (writeup)  
**Live Interactive System (Zero-Cost Client-Side):** https://jackycheng-dreamer.github.io/petfinder-furshield-ai/  
**Public GitHub Repository:** https://github.com/JackyCheng-dreamer/petfinder-furshield-ai  
**Public Kaggle ML Notebook (`COMPLETE`, offline-reproducible):** https://www.kaggle.com/code/hsjacky/petfinder-furshield-care-bowl-ml  
**Demo Video (`< 3 min` MP4):** Attach YouTube upload of `media/furshield_demo_walkthrough.mp4` (`1920x1080` H.264 + AAC)

---

## 1. The Problem: Why "Donate Now" Fails Shelters

PetFinder.my has facilitated over 89,000 adoptions across 230,000+ listings, yet shelters and independent rescuers face a silent cash-flow asymmetry: **a small slice of photogenic puppies and kittens adopt quickly, while older, darker, multi-month rescues quietly accrue months of food and medical bills behind a lonely "Donate Now" button.** Expensive cloud AI tools or physical merchandise drives cost more to run and fulfill than they raise.

**FurShield Care-Bowl** turns everyday pet-browsing moments into transparent, itemised, purely digital micro-sponsorships—powered by a **143 KB client-side ML bundle (`furshield_model_bundle.json`)** running directly in the visitor's browser at **\$0.00 hosting and \$0.00 inference cost per 1,000 MAU** (GitHub Pages / Cloudflare static delivery), or **\$0.42 per 1,000 MAU** with an optional serverless receipt and rate-limit ledger. It deploys either as a standalone web app or as a one-line Shadow DOM add-on (`<furshield-care-bowl>`) embedded on listing pages—with strict Content-Security-Policy (`connect-src 'self'`) and **zero scraping or live requests to PetFinder.my**.

---

## 2. Data Science & Modeling (Zero-Leakage Validation, 30%)

All models train end-to-end inside our public Kaggle Notebook (`enable_internet: false`) on the mounted starter datasets: **14,993 labeled Malaysian rescue profiles** (`5,595` unique `RescuerID`s) from *PetFinder.my Adoption Prediction*, **14,442 Google Cloud NLP sentiment sidecars** (`96.32%` coverage), **3,972 unlabeled test profiles**, and **9,912 photo-composition records** from *PetFinder.my Pawpularity Contest*.

### Zero-Leakage Protocol & Model 1: Calibrated Care-Duration Ensemble
Because prolific shelters post dozens of rescues, random splits leak rescuer style across folds. We use **5-fold `StratifiedGroupKFold` grouped strictly by `RescuerID`** (`fold_leak_count == 0`) with 46 client-computable features (species, breed, age, Malaysian state, medical flags, fee, media richness, lightweight English/Malay description signals—zero rescuer-ID memorization).

We blend an **L2 Multiclass Logistic Regression** (`w=0.25`) with a **compact 100-tree depth-4 binary GBDT** (`w=0.75`) predicting `P(Unadopted >= 100 days)` (`AdoptionSpeed == 4`), then apply **cross-fitted out-of-fold Platt scaling** (`a=1.1124`, `b=0.0796`) and simplex rescaling across all five speed buckets:

| Model (5-Fold `RescuerID`-Grouped OOF) | Nested QWK | LogLoss | 100d ROC-AUC | PR-AUC | Brier | ECE (10-bin) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Prior | `0.0000` | `1.4670` | `0.4695` | `0.2666` | `0.2018` | `0.0006` |
| Species × Age Empirical | `0.1469` | `1.4355` | `0.6291` | `0.3679` | `0.1925` | `0.0125` |
| L2 Multiclass Logistic | `0.3568` | `1.3730` | `0.7389` | `0.5230` | `0.1719` | `0.0098` |
| Compact GBDT (`100` trees, depth `4`) | `0.3659` | `1.3713` | `0.7426` | `0.5232` | `0.1711` | `0.0156` |
| **Calibrated Blend (`0.25/0.75` + Platt)** | **`0.3694`** | **`1.3691`** | **`0.7445`** | **`0.5268`** | **`0.1705`** | **`0.0081`** |

Platt scaling cuts `ECE` from `0.0137` (raw blend) to **`0.0081`**. Expected care days use `d = [0.5, 4.0, 19.0, 60.0, 135.0]` at `RM 3.00/day` (`1 USD = 4.40 RM` reference FX), with interactive right-censored tail sensitivity: **`120d` → `52.48d` (`RM 157.45`), `135d` → `56.69d` (`RM 170.07`, `P90 = 89.52d`), `150d` → `60.90d`, `180d` → `69.31d`**.

**Honest Subgroup Error Analysis:** Accuracy holds evenly for **Dogs** (`n=8,132`, AUC `0.7489`, bias `+0.46pp`) vs **Cats** (`n=6,861`, AUC `0.7370`, `-0.44pp`), **Fee = RM 0** (`0.7446`, `+0.23pp`) vs **Fee > RM 0** (`0.7410`, `-0.92pp`), and **Age** (`<3m`: `0.7010`, `3–12m`: `0.7019`, `12–48m`: `0.7285`, `>48m`: `0.7442`). Two real calibration gaps are surfaced transparently: **Other States** outside major metros (`n=1,084`, AUC `0.7405`, bias `-4.45pp`, `ECE 0.0579`) and **Injured/Special-Needs** rescues (`n=515`, AUC `0.7281`, bias `-3.01pp`, `ECE 0.0457`) slightly under-predict long-stay risk; we flag those cohorts visibly instead of hiding them.

### Model 2: Pawpularity Honest Baseline & Visibility-Need Gap (`G_i`)
On *Pawpularity* (`N=9,912`), a 5-fold Ridge regressor on the 12 binary composition flags yields `CV RMSE = 0.20598` vs dummy `0.20592` (`R² = -0.00071`). Rather than bolting on costly GPU vision APIs, we expose those flags honestly as a **zero-cost rescuer photo checklist** (avoiding `Blur`, `-2.18` pts, and favoring clear `Face`, `+1.28` pts). On *Adoption Prediction*, we distill media richness, description signals, and Google NLP sentiment into a 16-feature **listing-presentation proxy** (`RescuerID`-grouped `R² = 0.9638`, explicitly *not* observed web clicks) and compute `G_i = pctRank(CareCost_i) - pctRank(Visibility_i)`. The **Critical Underdog quadrant (`G_i >= +35pp`)** isolates **3,542 rescues (`23.6%`)** with a **`48.2%` observed 100-day unadopted rate** and `1.6` avg photos (vs `10.6%` and `6.5` photos when `G_i <= -35pp`).

### Model 3: Observational "Vet-Shield" AIPW Audit (Exposing Simpson's Paradox)
Naive raw differences show huge *Simpson's Paradox* from age (puppies adopt quickly before vaccination/spay): `Vaccinated` looks `+8.98pp` *worse* unadjusted, `-0.90pp` age-stratified, and **`-3.42pp ± 7.35pp` (`-3.88d`)** among adults `>=24m` via cross-fitted AIPW. `Sterilized` retains a positive residual (`+7.42pp`, adults `+9.39pp`) from **shelter wait-time reverse causality** (animals waiting longer get spayed in care). We apply a **conservative `50%` haircut** and **clamp positive residuals to `0.0`** (`planning_vaccinated = -0.0171`, `dewormed = 0.0`, `sterilized = 0.0`). Thus `RM 120` sterilization vouchers are justified honestly on stray-population welfare and shelter cost avoidance—never inflated speedup claims.

**Exact Python-to-Browser Parity:** Exported flat JSON trees and standardized logistic weights reproduce Python float64 predictions inside real Node.js V8 across all `20` held-out parity vectors with max absolute error **`<= 2.49e-14`** (`<< 1e-6`).

---

## 3. Impact, Fund Flow & Abuse Safeguards (30%)

- **Who Pays & How Funds Reach Rescuers:** (1) Individual pet lovers sponsor tangible **Care-Bowls** (`RM 3/day` food/litter) or **Vet-Shield** packs (`RM 45` deworm/vax, `RM 120` sterilization voucher). (2) Corporate pet-food and clinic partners fund a **Brand 2x-Match Underdog Pool** unlocked *exclusively* for high `G_i` rescues (capped per pet and per shelter) to earn auditable CSR impact. Funds settle through an escrowed nonprofit ledger via simulated **DuitNow QR**, **FPX Malaysian bank transfer**, or **Card** directly to verified PetFinder.my shelters/panel clinics upon feed/vet invoice milestones—**zero physical shipping or warehousing**.
- **Which Hooks Are Simulated:** Checkout payments (`DuitNow QR`, `FPX`, `Card`), escrow settlement, and the Brand 2x-Match pool are **clearly labeled sandbox simulations** (zero real money charged) producing downloadable SHA-256 JSON pledge receipts.
- **Anti-Bot & Abuse Safeguards (4 Layers):** (1) Token-bucket rate limits (`HTTP 429`), (2) session dwell-time & interaction checks, (3) per-pet/shelter brand-match caps, and (4) our **10-feature standardized logistic risk scorer** trained on a **documented 20,000-row synthetic transaction stream** (`8%` bot bursts, hard-negative volunteer/office NAT traffic, stealthy match-drain bots): **5-fold CV `ROC-AUC = 0.98608`, `PR-AUC = 0.87675`, `FPR @ 95% Bot Recall = 6.10%`**.

---

## 4. Operating Cost & Margin per 1,000 Active Users (10%)

A **10,000-trial Monte Carlo simulation** per `1,000 MAU` (`1 USD = 4.40 RM`, `2.0%–3.5%` payment gateway fee) contrasts **\$0.00/1k MAU static client-side hosting** and **\$0.42/1k MAU serverless ledger** against a **\$28.00/1k MAU** cloud GPU/VLM API reference:

| Scenario (`1,000 MAU`) | Conv. | Median Donors | Gross (`RM`) | Net After Fee (`RM` / `USD`, P10–P90) | Care-Bowl Days | Ledger ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Conservative** | `1.2%` | `12` | `269.94` | `264.09` / **`\$60.02`** (`\$27.22–\$116.76`) | `88.0d` | **`141.9×`** |
| **Base** | `2.5%` | `24` | `950.67` | `932.30` / **`\$211.89`** (`\$113.09–\$389.51`) | `310.8d` | **`503.5×`** |
| **Optimistic** | `4.5%` | `44` | `2,527.77` | `2,488.26` / **`\$565.51`** (`\$315.45–\$1,000.85`) | `829.4d` | **`1,345.5×`** |

Even in the Conservative case, **`99.98%`** of trials stay net-positive after the optional ledger—raising **141.9×** its operating cost (and infinite margin on pure static hosting).

---

## 5. UX, Reproducibility & Limitations (20%)

Judges can test fresh pet profiles, `"Random Fresh Rescue"`, `120–180d` tail sensitivity, local feature attributions, the `<furshield-care-bowl>` Shadow DOM embed, sandbox DuitNow/FPX/Card checkout, the live Anti-Bot stress-test lab, and MAU unit economics sliders (`1k–250k MAU`) entirely in-browser (`< 2 ms` inference) with zero external CDNs.

**Key Limitations:** Adoption outcomes are historical Malaysian cross-sections (pre-2019), AIPW estimates are observational rather than randomized trials, visibility is a listing-presentation proxy (not live CTR), and anti-bot evaluation uses documented synthetic logs. Before production launch, shelters should pilot an A/B holdout on real DuitNow/FPX webhooks with KYC verification and periodic quarterly recalibration for non-metro states and injured rescues.
