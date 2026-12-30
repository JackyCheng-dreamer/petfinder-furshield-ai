/**
 * <furshield-care-bowl> — Standalone Embeddable Shadow DOM Custom Element
 * Apache-2.0 License | Zero external dependencies | Drop-in 1-script tag widget
 *
 * Built following Modern Web Guidance for Custom Elements & Shadow DOM:
 *   - Module-scoped <template> cloned once per instance
 *   - Shared CSSStyleSheet via adoptedStyleSheets (with <style> fallback)
 *   - Incremental node updates so keyboard focus is never lost on re-render
 *   - Strictly internal Shadow DOM ARIA references & native <button> controls
 */

const WIDGET_CSS = `
:host {
  display: block;
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: #18221d;
  line-height: 1.45;
  max-inline-size: 440px;
}

:host([hidden]) {
  display: none;
}

*, *::before, *::after {
  box-sizing: border-box;
}

.bowl-card {
  background: #ffffff;
  border: 1.5px solid #d5e2da;
  border-radius: 16px;
  padding: 1.125rem;
  box-shadow: 0 8px 24px rgba(15, 81, 50, 0.08);
}

.card-top {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.75rem;
  margin-block-end: 0.85rem;
}

.brand-lockup {
  display: flex;
  align-items: center;
  gap: 0.55rem;
}

.brand-icon {
  inline-size: 34px;
  block-size: 34px;
  border-radius: 10px;
  background: #eaf4ef;
  color: #0f5132;
  display: grid;
  place-items: center;
  flex-shrink: 0;
}

.eyebrow {
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: #0f5132;
  margin: 0;
}

.pet-heading {
  font-size: 1.02rem;
  font-weight: 700;
  color: #18221d;
  margin: 0.1rem 0 0;
}

.gap-pill {
  font-size: 0.73rem;
  font-weight: 700;
  padding: 0.28rem 0.6rem;
  border-radius: 999px;
  white-space: nowrap;
  border: 1px solid transparent;
}

.gap-pill[data-tier="critical"] {
  background: #fef3c7;
  color: #92400e;
  border-color: #f59e0b;
}

.gap-pill[data-tier="elevated"] {
  background: #ffedd5;
  color: #9a3412;
  border-color: #fb923c;
}

.gap-pill[data-tier="balanced"] {
  background: #eaf4ef;
  color: #0f5132;
  border-color: #a7d7bf;
}

.metrics-strip {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.5rem;
  background: #faf8f4;
  border: 1px solid #e6e1d6;
  border-radius: 12px;
  padding: 0.65rem;
  margin-block-end: 0.85rem;
}

.metric-cell {
  display: flex;
  flex-direction: column;
}

.metric-label {
  font-size: 0.7rem;
  color: #4b5952;
  font-weight: 600;
}

.metric-val {
  font-size: 0.98rem;
  font-weight: 800;
  color: #18221d;
  font-variant-numeric: tabular-nums;
}

.progress-block {
  margin-block-end: 0.9rem;
}

.progress-labels {
  display: flex;
  justify-content: space-between;
  font-size: 0.76rem;
  color: #4b5952;
  margin-block-end: 0.35rem;
  font-weight: 600;
}

.bar-track {
  block-size: 9px;
  background: #e9ecef;
  border-radius: 999px;
  overflow: hidden;
}

.bar-fill {
  block-size: 100%;
  background: linear-gradient(90deg, #0f5132, #198754);
  border-radius: 999px;
  inline-size: 35%;
  transition: inline-size 0.25s ease;
}

.tier-group {
  border: 0;
  padding: 0;
  margin: 0 0 0.75rem;
}

.tier-legend {
  font-size: 0.78rem;
  font-weight: 700;
  color: #2f3e36;
  margin-block-end: 0.45rem;
}

.tier-buttons {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.45rem;
}

.tier-btn {
  appearance: none;
  font: inherit;
  font-size: 0.82rem;
  font-weight: 700;
  min-block-size: 44px;
  padding: 0.4rem 0.5rem;
  border-radius: 10px;
  border: 1.5px solid #cbd5ce;
  background: #ffffff;
  color: #18221d;
  cursor: pointer;
  transition: border-color 0.15s ease, background-color 0.15s ease;
}

.tier-btn[aria-pressed="true"] {
  border-color: #0f5132;
  background: #eaf4ef;
  color: #0f5132;
}

.tier-btn:focus-visible,
.vet-toggle:focus-visible,
.cta-btn:focus-visible {
  outline: 3px solid #0f5132;
  outline-offset: 2px;
}

.vet-row {
  margin-block-end: 0.75rem;
}

.vet-toggle {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  inline-size: 100%;
  min-block-size: 46px;
  padding: 0.55rem 0.75rem;
  border-radius: 10px;
  border: 1.5px dashed #d97706;
  background: #fffbeb;
  color: #78350f;
  font: inherit;
  font-size: 0.8rem;
  font-weight: 700;
  cursor: pointer;
  text-align: start;
}

.vet-toggle[aria-pressed="true"] {
  border-style: solid;
  background: #fef3c7;
  border-color: #b45309;
}

.match-banner {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.77rem;
  font-weight: 700;
  padding: 0.5rem 0.7rem;
  border-radius: 10px;
  background: #fef3c7;
  color: #78350f;
  margin-block-end: 0.8rem;
}

.cta-btn {
  appearance: none;
  inline-size: 100%;
  min-block-size: 48px;
  border: 0;
  border-radius: 12px;
  background: #0f5132;
  color: #ffffff;
  font: inherit;
  font-size: 0.92rem;
  font-weight: 700;
  padding: 0.7rem 1rem;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 0.5rem;
  transition: background-color 0.15s ease;
}

.cta-btn:hover {
  background: #0a3b24;
}

.foot-note {
  margin: 0.55rem 0 0;
  font-size: 0.71rem;
  color: #4b5952;
  text-align: center;
}

.inline-feedback {
  margin-block-start: 0.5rem;
  font-size: 0.76rem;
  font-weight: 600;
  color: #0f5132;
  text-align: center;
  min-block-size: 1.1em;
}
`;

function parseAttrNum(el, attrName, fallback) {
  const attr = el.getAttribute(attrName);
  if (attr !== null && attr.trim() !== '') {
    const n = Number(attr);
    if (Number.isFinite(n)) return n;
  }
  return fallback;
}

let sharedSheet = null;
if (typeof CSSStyleSheet !== 'undefined' && 'replaceSync' in CSSStyleSheet.prototype) {
  sharedSheet = new CSSStyleSheet();
  sharedSheet.replaceSync(WIDGET_CSS);
}

const WIDGET_TEMPLATE = document.createElement('template');
WIDGET_TEMPLATE.innerHTML = `
  <article class="bowl-card" part="card" aria-labelledby="w-pet-title">
    <div class="card-top">
      <div class="brand-lockup">
        <div class="brand-icon" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
            <path d="M8.5 13.5c0 1.9 1.6 3.5 3.5 3.5s3.5-1.6 3.5-3.5H8.5z"/>
          </svg>
        </div>
        <div>
          <p class="eyebrow">FurShield Care-Bowl</p>
          <h3 class="pet-heading" id="w-pet-title">Rescue Care Fund</h3>
        </div>
      </div>
      <span class="gap-pill" id="w-gap-pill" data-tier="critical">Critical Underdog</span>
    </div>

    <div class="metrics-strip">
      <div class="metric-cell">
        <span class="metric-label">Expected Stay</span>
        <span class="metric-val" id="w-exp-days">92.4 d</span>
      </div>
      <div class="metric-cell">
        <span class="metric-label">100d+ Risk</span>
        <span class="metric-val" id="w-p100d">58.0%</span>
      </div>
      <div class="metric-cell">
        <span class="metric-label">Underdog Gap</span>
        <span class="metric-val" id="w-gap-val">+42.0 pp</span>
      </div>
    </div>

    <div class="progress-block">
      <div class="progress-labels">
        <span id="w-coverage-text">Pledge covers 14 of 92 expected care days</span>
        <span id="w-coverage-pct">15%</span>
      </div>
      <div class="bar-track" aria-hidden="true">
        <div class="bar-fill" id="w-bar-fill"></div>
      </div>
    </div>

    <fieldset class="tier-group">
      <legend class="tier-legend">Sponsor Daily Shelter Care (RM <span id="w-rate-label">3</span>/day)</legend>
      <div class="tier-buttons">
        <button type="button" class="tier-btn" data-days="7" aria-pressed="false">7d · RM 21</button>
        <button type="button" class="tier-btn" data-days="14" aria-pressed="true">14d · RM 42</button>
        <button type="button" class="tier-btn" data-days="30" aria-pressed="false">30d · RM 90</button>
      </div>
    </fieldset>

    <div class="vet-row" id="w-vet-row">
      <button type="button" class="vet-toggle" id="w-vet-btn" aria-pressed="false">
        <span id="w-vet-label">+ Add Vet-Shield Voucher</span>
        <span id="w-vet-price">RM 45</span>
      </button>
    </div>

    <div class="match-banner" id="w-match-banner">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true">
        <path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/>
      </svg>
      <span id="w-match-text">Brand 2x-Match Active: Your RM 42 becomes RM 84!</span>
    </div>

    <button type="button" class="cta-btn" id="w-cta-btn" part="cta">
      <span id="w-cta-label">Sponsor Care-Bowl · RM 42 (Sandbox)</span>
    </button>
    <p class="foot-note">Escrow-verified shelter & panel-vet disbursement · Sandbox Demo</p>
    <div class="inline-feedback" id="w-feedback" role="status" aria-live="polite"></div>
  </article>
`;

export class FurShieldCareBowl extends HTMLElement {
  static observedAttributes = [
    'pet-name',
    'species',
    'age-months',
    'expected-days',
    'p100d',
    'gap-score',
    'gap-tier',
    'care-rate-rm',
    'vet-voucher-rm',
    'vet-label',
    'match-eligible',
    'match-cap-rm'
  ];

  #selectedDays = 14;
  #includeVet = false;
  #refs = {};
  #bound = false;

  constructor() {
    super();
    const root = this.attachShadow({ mode: 'open' });
    if (sharedSheet && 'adoptedStyleSheets' in root) {
      root.adoptedStyleSheets = [sharedSheet];
    } else {
      const styleEl = document.createElement('style');
      styleEl.textContent = WIDGET_CSS;
      root.append(styleEl);
    }
    root.append(WIDGET_TEMPLATE.content.cloneNode(true));

    this.#refs = {
      petTitle: root.getElementById('w-pet-title'),
      gapPill: root.getElementById('w-gap-pill'),
      expDays: root.getElementById('w-exp-days'),
      p100d: root.getElementById('w-p100d'),
      gapVal: root.getElementById('w-gap-val'),
      coverageText: root.getElementById('w-coverage-text'),
      coveragePct: root.getElementById('w-coverage-pct'),
      barFill: root.getElementById('w-bar-fill'),
      rateLabel: root.getElementById('w-rate-label'),
      tierBtns: Array.from(root.querySelectorAll('.tier-btn')),
      vetRow: root.getElementById('w-vet-row'),
      vetBtn: root.getElementById('w-vet-btn'),
      vetLabel: root.getElementById('w-vet-label'),
      vetPrice: root.getElementById('w-vet-price'),
      matchBanner: root.getElementById('w-match-banner'),
      matchText: root.getElementById('w-match-text'),
      ctaBtn: root.getElementById('w-cta-btn'),
      ctaLabel: root.getElementById('w-cta-label'),
      feedback: root.getElementById('w-feedback')
    };
  }

  connectedCallback() {
    if (!this.#bound) {
      this.#bound = true;
      for (const btn of this.#refs.tierBtns) {
        btn.addEventListener('click', () => {
          this.#selectedDays = Number(btn.dataset.days) || 14;
          this.#refs.feedback.textContent = '';
          this.#updateView();
        });
      }
      this.#refs.vetBtn.addEventListener('click', () => {
        this.#includeVet = !this.#includeVet;
        this.#refs.feedback.textContent = '';
        this.#updateView();
      });
      this.#refs.ctaBtn.addEventListener('click', () => {
        const detail = this.#currentPledgeSummary();
        const ev = new CustomEvent('furshield-sponsor', {
          bubbles: true,
          composed: true,
          cancelable: true,
          detail
        });
        const notIntercepted = this.dispatchEvent(ev);
        if (notIntercepted && !this.hasAttribute('data-host-modal')) {
          this.#refs.feedback.textContent =
            `Sandbox pledge ready: RM ${detail.donorRm} -> RM ${detail.totalImpactRm} shelter impact.`;
        }
      });
    }
    this.#updateView();
  }

  attributeChangedCallback(name, oldVal, newVal) {
    if (oldVal !== newVal && this.isConnected) {
      this.#updateView();
    }
  }

  get petName() {
    return this.getAttribute('pet-name') || 'Rescue Pet';
  }

  set petName(val) {
    this.setAttribute('pet-name', String(val));
  }

  get selectedDays() {
    return this.#selectedDays;
  }

  set selectedDays(days) {
    const n = Number(days);
    this.#selectedDays = Number.isFinite(n) && n >= 1 ? Math.round(n) : 14;
    if (this.isConnected) this.#updateView();
  }

  get includeVetVoucher() {
    return this.#includeVet;
  }

  set includeVetVoucher(flag) {
    this.#includeVet = Boolean(flag);
    if (this.isConnected) this.#updateView();
  }

  #currentPledgeSummary() {
    const rawRate = parseAttrNum(this, 'care-rate-rm', 3);
    const rate = rawRate > 0 ? rawRate : 3;
    const vetRm = Math.max(0, parseAttrNum(this, 'vet-voucher-rm', 0));
    const matchEligible = this.getAttribute('match-eligible') !== 'false';
    const matchCap = Math.max(0, parseAttrNum(this, 'match-cap-rm', 90));

    const careRm = this.#selectedDays * rate;
    const activeVetRm = (this.#includeVet && vetRm > 0) ? vetRm : 0;
    const donorRm = careRm + activeVetRm;
    const matchRm = matchEligible ? Math.min(donorRm, matchCap) : 0;
    const matchToCareRm = Math.min(careRm, matchRm);
    const matchToVetRm = Math.max(0, matchRm - matchToCareRm);
    const shelterCareDisbursementRm = careRm + matchToCareRm;
    const panelVetDisbursementRm = activeVetRm + matchToVetRm;

    return {
      petName: this.petName,
      species: this.getAttribute('species') || 'Dog',
      selectedDays: this.#selectedDays,
      careRateRm: rate,
      careRm,
      includeVet: Boolean(this.#includeVet && vetRm > 0),
      vetRm: activeVetRm,
      donorRm,
      matchEligible,
      matchCapRm: matchCap,
      matchRm,
      matchToCareRm,
      matchToVetRm,
      shelterCareDisbursementRm,
      panelVetDisbursementRm,
      totalImpactRm: donorRm + matchRm
    };
  }

  #updateView() {
    const petName = this.petName;
    const species = this.getAttribute('species') || 'Dog';
    const ageMonths = Math.max(0, Math.round(parseAttrNum(this, 'age-months', 24)));
    const rawExp = parseAttrNum(this, 'expected-days', 78.0);
    const expDays = rawExp >= 1 ? rawExp : 78.0;
    const p100d = Math.min(1, Math.max(0, parseAttrNum(this, 'p100d', 0.42)));
    const gapScore = Math.min(100, Math.max(-100, parseAttrNum(this, 'gap-score', 31.0)));
    const gapTier = this.getAttribute('gap-tier') || 'Critical Underdog';
    const rawRate = parseAttrNum(this, 'care-rate-rm', 3);
    const rate = rawRate > 0 ? rawRate : 3;
    const vetRm = Math.max(0, parseAttrNum(this, 'vet-voucher-rm', 0));
    const vetLabel = this.getAttribute('vet-label') || 'Vet-Shield Micro-Voucher';

    this.#refs.petTitle.textContent = `${petName} (${species}, ${ageMonths}m)`;
    this.#refs.gapPill.textContent = gapTier;
    const tierSlug = gapTier.toLowerCase().includes('critical')
      ? 'critical'
      : gapTier.toLowerCase().includes('elevated')
        ? 'elevated'
        : 'balanced';
    this.#refs.gapPill.dataset.tier = tierSlug;

    this.#refs.expDays.textContent = `${expDays.toFixed(1)} d`;
    this.#refs.p100d.textContent = `${(p100d * 100).toFixed(1)}%`;
    this.#refs.gapVal.textContent = `${gapScore >= 0 ? '+' : ''}${gapScore.toFixed(1)} pp`;
    this.#refs.rateLabel.textContent = String(rate);

    for (const btn of this.#refs.tierBtns) {
      const d = Number(btn.dataset.days);
      btn.textContent = `${d}d · RM ${d * rate}`;
      btn.setAttribute('aria-pressed', d === this.#selectedDays ? 'true' : 'false');
    }

    if (vetRm > 0) {
      this.#refs.vetRow.hidden = false;
      this.#refs.vetBtn.setAttribute('aria-pressed', this.#includeVet ? 'true' : 'false');
      this.#refs.vetLabel.textContent = `${this.#includeVet ? 'Included:' : '+ Add'} ${vetLabel}`;
      this.#refs.vetPrice.textContent = `RM ${vetRm}`;
    } else {
      this.#refs.vetRow.hidden = true;
      this.#includeVet = false;
    }

    const summary = this.#currentPledgeSummary();
    const effectiveDaysCovered = Math.min(
      expDays,
      summary.shelterCareDisbursementRm / rate
    );
    const pct = Math.min(100, Math.round((effectiveDaysCovered / expDays) * 100));
    this.#refs.coverageText.textContent =
      `Covers ~${Math.round(effectiveDaysCovered)} of ${Math.round(expDays)} expected care days`;
    this.#refs.coveragePct.textContent = `${pct}%`;
    this.#refs.barFill.style.inlineSize = `${Math.max(6, pct)}%`;

    if (summary.matchEligible && summary.matchRm > 0) {
      this.#refs.matchBanner.hidden = false;
      this.#refs.matchText.textContent =
        `Brand 2x-Match Unlocked: RM ${summary.donorRm} -> RM ${summary.totalImpactRm} total impact!`;
    } else {
      this.#refs.matchBanner.hidden = true;
    }

    this.#refs.ctaLabel.textContent = `Sponsor Care-Bowl · RM ${summary.donorRm} (Sandbox)`;
  }
}

if (!customElements.get('furshield-care-bowl')) {
  customElements.define('furshield-care-bowl', FurShieldCareBowl);
}
