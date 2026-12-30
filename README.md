# FurShield Care-Bowl — Zero-Cost ML Fundraising Web System

**FurShield Care-Bowl** is an open-source (`Apache-2.0`), zero-dependency, strictly client-side digital fundraising and shelter care-allocation system designed for Malaysian animal welfare listings.

## Key Capabilities

1. **Sub-2ms Browser Float64 ML Inference (`inference.js`)**
   - Combines a 5-class Multinomial Logistic model (`AdoptionSpeed` `0..4`) with a compact Gradient Boosted Decision Tree (`gbdt_longstay_100d`) and Platt-calibrated log-odds blending (`p_100d`).
   - Computes Expected Shelter Care Days `E[D]` across toggleable tail assumptions (`120 / 135 / 150 / 180` days), Visibility-Need Gap `G_i = Rank(CareCost) - Rank(Visibility)`, local feature attributions, and counterfactual **Vet-Shield** micro-voucher uplift (`RM 45` Vaccine/Deworm, `RM 120` Sterilization) discounted by a conservative planning haircut.
   - Matches Python IEEE-754 `float64` reference outputs to `< 1e-6` across all parity vectors.

2. **Drop-In `<furshield-care-bowl>` Custom Element (`widget.js`)**
   - Encapsulated Shadow DOM Web Component (`adoptedStyleSheets` + `<template>` cloning) embeddable on any pet listing page with a single `<script type="module" src="./widget.js"></script>` tag.

3. **Brand 2x-Match Underdog Pool & Sandbox Checkout**
   - Native `<dialog>` modal supporting **DuitNow QR**, **FPX Malaysian Bank Transfer**, and **Card (Sandbox)** workflows (**SANDBOX / SIMULATED CHECKOUT — NO REAL MONEY CHARGED**), complete escrow fund-flow visualization, and downloadable JSON pledge receipts.

4. **Anti-Bot & Abuse Safeguard Stress-Test Lab**
   - Interactive client-side token-bucket rate limiter (`HTTP 429`), dwell-time guard, per-pet/per-shelter CSR match caps, and standardized logistic fraud scorer (`antibot_model`).

5. **Strict Privacy & Security Posture**
   - Enforces strict `<meta http-equiv="Content-Security-Policy">` (`default-src 'self'; script-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'`).
   - Recommended companion HTTP response headers when served behind a configurable CDN/origin: `Content-Security-Policy: frame-ancestors 'none';` and `X-Frame-Options: DENY` (omitted from `<meta>` because browsers ignore `frame-ancestors` in HTML `<meta>` elements per the CSP Level 3 spec).
   - Zero external CDNs, zero external fonts, zero paid inference APIs, and `$0.00 / 1k MAU` static hosting footprint.

## Local Preview

Serve `webapp/` with any static file server (for example `python3 -m http.server 8080 -d webapp`) and open `http://127.0.0.1:8080`.

## Drop-In Widget Embed Snippet

```html
<script type="module" src="./widget.js"></script>
<furshield-care-bowl
  pet-name="Kopi"
  species="Dog"
  age-months="68"
  expected-days="94.2"
  p100d="0.61"
  gap-score="44.0"
  gap-tier="Critical Underdog"
  care-rate-rm="3"
  vet-voucher-rm="165"
  vet-label="Vaccine/Deworm + Sterilization"
  match-eligible="true">
</furshield-care-bowl>
```

## License

Released under the [Apache-2.0 License](./LICENSE).
