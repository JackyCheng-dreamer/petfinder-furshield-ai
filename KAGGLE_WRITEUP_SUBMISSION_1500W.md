# FurShield Care-Bowl: Zero-Cost Client-Side ML Fundraising for Invisible Long-Stay Rescues

**License:** Apache-2.0 (code & webapp) · CC BY 4.0 (writeup)  
**Live Interactive System (Zero-Cost Client-Side):** https://jackycheng-dreamer.github.io/petfinder-furshield-ai/  
**Public GitHub Repository:** https://github.com/JackyCheng-dreamer/petfinder-furshield-ai  
**Public Kaggle ML Notebook (`COMPLETE`, offline-reproducible):** https://www.kaggle.com/code/hsjacky/petfinder-furshield-care-bowl-ml  
**Demo Video (169.96s, 1080p H.264+AAC):** Media Gallery (`media/furshield_demo_walkthrough.mp4`).

---

## 1. The Problem: Why "Donate Now" Fails Shelters

PetFinder.my has facilitated 89,000+ adoptions across 230,000+ listings, yet shelters face a stark cash-flow asymmetry: **photogenic puppies and kittens adopt quickly, while older, darker, long-stay rescues quietly accrue months of food and medical bills behind a generic "Donate Now" button.** Cloud GPU widgets or physical merchandise drives often cost more to run and ship than they raise.

**FurShield Care-Bowl** converts pet browsing into transparent, purely digital micro-sponsorships via a **143 KB client-side ML bundle (`furshield_model_bundle.json`)** running in the browser at **\$0.00 hosting and \$0.00 inference cost per 1,000 MAU** (static Pages delivery), or **\$0.42/1,000 MAU** with an optional serverless escrow and rate-limit ledger. It ships as a standalone web app and a one-line Shadow DOM embed (`<furshield-care-bowl>`) under strict CSP (`connect-src 'self'`) with **zero scraping or requests to PetFinder.my**.

---

## 2. Data Science & Modeling (Zero-Leakage Validation, 30%)

Models train offline (`enable_internet: false`) in our Kaggle Notebook on mounted starter datasets: **14,993 labeled Malaysian rescues** (`5,595` unique `RescuerID`s) from *PetFinder.my Adoption Prediction*, **14,442 Google NLP sentiment sidecars** (`96.32%` coverage), **3,972 test profiles**, and **9,912 records** from *PetFinder.my Pawpularity Contest*.

### Zero-Leakage Protocol & Model 1: Calibrated Care-Duration Ensemble
Prolific shelters post dozens of listings, so random splits leak rescuer style. We enforce **5-fold `StratifiedGroupKFold` grouped by `RescuerID`** (`fold_leak_count == 0`) over 46 client-computable features (species, breed, age, state, vet flags, fee, media counts, English/Malay text cues—zero `RescuerID` memorization).

We blend **L2 Multiclass Logistic Regression** (`w=0.25`) with a **compact 100-tree depth-4 binary GBDT** (`w=0.75`) targeting `P(Unadopted >= 100d)` (`AdoptionSpeed == 4`), followed by **cross-fitted OOF Platt calibration** (`a=1.1124`, `b=0.0796`) and 5-class simplex rescaling:

| Model (5-Fold `RescuerID`-Grouped OOF) | Nested QWK | LogLoss | 100d ROC-AUC | PR-AUC | Brier | ECE (10-bin) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Prior | `0.0000` | `1.4670` | `0.4695` | `0.2666` | `0.2018` | `0.0006` |
| Species × Age Empirical | `0.1469` | `1.4355` | `0.6291` | `0.3679` | `0.1925` | `0.0125` |
| L2 Multiclass Logistic | `0.3568` | `1.3730` | `0.7389` | `0.5230` | `0.1719` | `0.0098` |
| Compact GBDT (`100x d4`) | `0.3659` | `1.3713` | `0.7426` | `0.5232` | `0.1711` | `0.0156` |
| **Calibrated Blend (`0.25/0.75` + Platt)** | **`0.3694`** | **`1.3691`** | **`0.7445`** | **`0.5268`** | **`0.1705`** | **`0.0081`** |

*Note: The `Compact GBDT (100x d4)` row evaluates multiclass LogLoss using Logistic classes 0–3 rescaled around GBDT class-4 and QWK (`0.3659`) from the uncalibrated `0.25/0.75` blend (`in-fold` thresholds vs `OOF` thresholds on the calibrated blend).*

Platt calibration cuts `ECE` from `0.0137` (raw blend) to **`0.0081`**. Expected care days use `d = [0.5, 4.0, 19.0, 60.0, 135.0]` at `RM 3.00/day` (`1 USD = 4.40 RM`), with right-censored tail sensitivity: **`120d` → `52.48d` (`RM 157.45`), `135d` → `56.69d` (`RM 170.07`, `P90 = 89.52d`), `150d` → `60.90d`, `180d` → `69.31d`**.

**Honest Subgroup Error Analysis:** Discrimination holds across **Dogs** (`n=8,132`, AUC `0.7489`, bias `+0.46pp`) vs **Cats** (`n=6,861`, `0.7370`, `-0.44pp`), **Fee = RM 0** (`0.7446`, `+0.23pp`) vs **Fee > RM 0** (`0.7410`, `-0.92pp`), and **Age** (`<3m`: `0.7010`, `3–12m`: `0.7019`, `12–48m`: `0.7285`, `>48m`: `0.7442`). Two calibration gaps are surfaced transparently: **Other States** outside major metros (`n=1,084`, AUC `0.7405`, bias `-4.45pp`, `ECE 0.0579`) and **Injured/Special-Needs** (`n=515`, AUC `0.7281`, bias `-3.01pp`, `ECE 0.0457`) slightly under-predict long-stay risk and are flagged openly.

### Model 2: Pawpularity Honest Baseline & Visibility-Need Gap (`G_i`)
On *Pawpularity* (`N=9,912`), 5-fold Ridge over the 12 binary composition flags gives `CV RMSE = 0.20598` vs dummy `0.20592` (`R² = -0.00071`). Instead of adding costly GPU vision APIs, we expose those flags honestly as a **zero-cost rescuer photo checklist** (`Blur`: `-2.18` pts; `Face`: `+1.28` pts). On *Adoption Prediction*, we distill media richness, text cues, and Google NLP sentiment into a 16-feature **listing-presentation proxy** (`RescuerID`-grouped `R² = 0.9638`, explicitly *not* live click logs) and compute `G_i = pctRank(CareCost_i) - pctRank(Visibility_i)`. **Critical Underdogs (`G_i >= +35pp`)** isolate **3,542 rescues (`23.6%`)** with a **`48.2%` observed 100d+ unadopted rate** and `1.6` avg photos (vs `10.6%` and `6.5` photos when `G_i <= -35pp`).

### Model 3: Observational "Vet-Shield" AIPW Audit (Exposing Simpson's Paradox)
Raw differences show severe *Simpson's Paradox* from age (puppies adopt before vaccination/spay): `Vaccinated` appears `+8.98pp` *worse* unadjusted, `-0.90pp` age-stratified, and **`-3.42pp ± 7.35pp` (`-3.88d`)** among adults `>=24m` under cross-fitted AIPW. `Sterilized` retains a positive residual (`+7.42pp`, adults `+9.39pp`) from **shelter wait-time reverse causality** (longer-staying rescues get sterilized in care). We apply a **`50%` haircut**, gate vaccination speedup to adults `>=24m`, and **clamp positive residuals to `0.0`** (`planning_vaccinated = -0.0171` for `>=24m`, `0.0` for `<24m`; `dewormed = 0.0`; `sterilized = 0.0`), justifying `RM 120` spay/neuter vouchers on welfare and cost avoidance rather than inflated speedup claims.

**Exact Python-to-Browser Parity:** Flat JSON trees and standardized logistic weights reproduce Python float64 outputs in Node.js V8 across all `20` real pet parity vectors with max absolute error **`<= 7.11e-14`** (`<< 1e-6`).

---

## 3. Impact, Fund Flow & Abuse Safeguards (30%)

- **Who Pays & Fund Flow:** (1) Donors sponsor itemised **Care-Bowls** (`RM 3/day` rations) or **Vet-Shield** packs (`RM 45` combined deworm/vax, `RM 120` sterilization). (2) Pet-food and clinic partners fund a **Brand 2x-Match Underdog Pool** unlocked *only* for high-`G_i` rescues (`G_i >= +15pp`, capped at `RM 90/pet`, `RM 240/shelter`) for auditable CSR impact. Funds route via an escrowed nonprofit ledger (**DuitNow QR**, **FPX**, **Card**) directly to verified shelters and panel clinics on invoice milestones—**zero physical shipping or inventory**.
- **Simulated Hooks:** Checkout rails (`DuitNow QR`, `FPX`, `Card`), escrow settlement, and the Brand 2x-Match pool are **explicitly labeled sandbox simulations** (`RM 0` charged) emitting SHA-256 JSON pledge receipts.
- **4-Layer Abuse Guard:** (1) Token-bucket rate limits (`HTTP 429`), (2) minimum `2.0s` human dwell checks, (3) per-pet/shelter CSR match caps, and (4) a **fail-closed 10-feature standardized logistic scorer** trained on a **documented 20,000-row synthetic checkout stream** (`8%` bot bursts, volunteer/NAT hard negatives, stealthy match-drain sybils): **5-fold CV `ROC-AUC = 0.98608`, `PR-AUC = 0.87675`, `FPR @ 95% Recall = 6.10%`**.

---

## 4. Unit Economics: Operating Cost & Margin per 1,000 MAU (10%)

A **10,000-trial Monte Carlo simulation** per `1,000 MAU` (`1 USD = 4.40 RM`; `2.0%–3.5%` gateway fee on individual donor checkout, `0%` card fee on B2B corporate CSR pool wire transfers) compares **\$0.00/1k MAU static hosting** and **\$0.42/1k MAU serverless ledger** against a **\$28.00/1k MAU** cloud GPU/VLM API:

| Scenario (`1,000 MAU`) | Conv. | Median Donors | Gross (`RM`) | Net After Fee (`RM` / `USD`, P10–P90) | Care-Bowl Days | Ledger ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Conservative** | `1.2%` | `12` | `269.94` | `264.09` / **`\$60.02`** (`\$27.22–\$116.76`) | `88.0d` | **`141.9×`** |
| **Base** | `2.5%` | `24` | `950.67` | `932.30` / **`\$211.89`** (`\$113.09–\$389.51`) | `310.8d` | **`503.5×`** |
| **Optimistic** | `4.5%` | `44` | `2,527.77` | `2,488.26` / **`\$565.51`** (`\$315.45–\$1,000.85`) | `829.4d` | **`1,345.5×`** |

Even in the Conservative tier, **`99.98%`** of trials remain net-positive after the optional ledger—raising **141.9×** its operating cost (and infinite margin on pure static hosting).

---

## 5. UX, Reproducibility & Limitations (20%)

Judges can test preset or `"Random Fresh Rescue"` profiles, `120–180d` tail toggles, local feature attributions, the `<furshield-care-bowl>` Shadow DOM widget, sandbox DuitNow/FPX/Card escrow checkout, the Anti-Bot stress lab, and `1k–250k MAU` unit economics sliders in-browser (`< 2 ms` CPU) with zero external CDNs.

**Limitations:** Adoption labels are pre-2019 Malaysian cross-sections, AIPW estimates are observational (not RCTs), visibility is a listing-presentation proxy (not live CTR), and anti-bot training uses documented synthetic streams. Production deployment requires a live DuitNow/FPX A/B holdout, shelter KYC, and quarterly recalibration for non-metro states and injured rescues.
