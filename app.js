/**
 * FurShield Care-Bowl — Main Client-Side Interactive Controller
 * Apache-2.0 License | Strict CSP ('self') | Zero External Network Calls
 */

import {
  FALLBACK_MODEL_BUNDLE,
  predictPet,
  computeVetShieldOffer,
  createAbuseGuard,
  computeUnitEconomics
} from './inference.js';
import './widget.js';

const PAWPULARITY_KEYS = [
  'Subject Focus', 'Eyes', 'Face', 'Near', 'Action', 'Accessory',
  'Group', 'Collage', 'Human', 'Occlusion', 'Info', 'Blur'
];

const CLASS_LABELS = [
  '0 · Same Day',
  '1 · 1–7 Days',
  '2 · 8–30 Days',
  '3 · 31–90 Days',
  '4 · 100+ Days'
];

let activeBundle = FALLBACK_MODEL_BUNDLE;
let activeTailDays = 135;
let activePetMeta = {
  Gender: 1,
  Breed2: 0,
  Color1: 1,
  Color2: 0,
  Color3: 0
};
let latestPrediction = null;
let latestVetOffer = null;
let latestPetInput = null;
let latestReceiptObj = null;
let csrPoolRemainingRm = 2400;

function escapeHtmlAttr(val) {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

let abuseGuard = createAbuseGuard(activeBundle);
let simClockSec = 1000;
let txSeq = 0;
const labMetrics = {
  total: 0,
  approved: 0,
  rateLimited429: 0,
  blockedFraud: 0,
  matchProtectedRm: 0,
  tp: 0,
  fp: 0,
  fn: 0
};

/**
 * Modern Web Guidance: Consistent ARIA synchronization for :user-invalid
 * + Fallback for browsers without native :user-invalid or <dialog closedby>
 */
function setupModernAccessibilityEnhancements() {
  const dialog = document.getElementById('checkout-dialog');
  if (dialog && !('closedBy' in HTMLDialogElement.prototype)) {
    const isOutside = (e, dlg) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dialog.addEventListener('pointerdown', (e) => {
      pressedOutside = e.target === dialog && isOutside(e, dialog);
    });
    dialog.addEventListener('pointerup', (e) => {
      if (pressedOutside && e.target === dialog && isOutside(e, dialog)) {
        dialog.close();
      }
      pressedOutside = false;
    });
  }
  if (dialog) {
    dialog.addEventListener('close', () => {
      dialog.returnValue = '';
    });
  }

  const announcer = document.createElement('div');
  announcer.setAttribute('aria-live', 'polite');
  announcer.classList.add('visually-hidden');
  document.body.append(announcer);

  let announceTimer = null;
  let announcedField = null;
  const flagged = new WeakSet();
  const announced = new WeakSet();
  const supportsUserInvalid = typeof CSS !== 'undefined' && CSS.supports && CSS.supports('selector(:user-invalid)');
  const dirtyMap = new WeakMap();

  const linkError = (el, shown) => {
    const errorId = el.dataset?.error;
    if (!errorId) return;
    const ids = (el.getAttribute('aria-describedby') || '')
      .split(/\s+/)
      .filter((id) => id && id !== errorId);
    if (shown) ids.push(errorId);
    if (ids.length) el.setAttribute('aria-describedby', ids.join(' '));
    else el.removeAttribute('aria-describedby');
  };

  const announceError = (el) => {
    const errNode = document.getElementById(el.dataset.error);
    if (!errNode) return;
    const lbl = el.labels?.[0] ? `${el.labels[0].textContent.replace('*', '').trim()}: ` : '';
    clearTimeout(announceTimer);
    announcer.textContent = '';
    announcedField = el;
    announceTimer = setTimeout(() => {
      announcer.textContent = `${lbl}${errNode.textContent.replace(/\s+/g, ' ').trim()}`;
    }, 450);
  };

  const syncAria = (el, shouldAnnounce = false) => {
    if (!el || !el.matches?.('input, select, textarea')) return;
    let isInvalid = false;
    if (supportsUserInvalid) {
      isInvalid = el.matches(':user-invalid');
    } else {
      const st = dirtyMap.get(el);
      isInvalid = Boolean(st?.interacted && st?.blurred && !el.validity.valid);
      el.classList.toggle('user-invalid-fallback', isInvalid);
    }

    if (isInvalid) {
      if (shouldAnnounce && !announced.has(el)) {
        announceError(el);
        announced.add(el);
      }
      el.setAttribute('aria-invalid', 'true');
      linkError(el, true);
      flagged.add(el);
    } else if (flagged.has(el) || el.getAttribute('aria-invalid') !== 'true') {
      el.setAttribute('aria-invalid', 'false');
      linkError(el, false);
      flagged.delete(el);
      announced.delete(el);
      if (announcedField === el) {
        clearTimeout(announceTimer);
        announcer.textContent = '';
      }
    }
  };

  document.querySelectorAll('input, select, textarea').forEach((el) => syncAria(el));

  document.addEventListener('blur', (e) => {
    if (!supportsUserInvalid && e.target?.matches?.('input, select, textarea')) {
      const st = dirtyMap.get(e.target) || { interacted: false, blurred: false };
      st.blurred = true;
      dirtyMap.set(e.target, st);
    }
    syncAria(e.target, true);
  }, true);

  document.addEventListener('input', (e) => {
    if (!supportsUserInvalid && e.target?.matches?.('input, select, textarea')) {
      const st = dirtyMap.get(e.target) || { interacted: false, blurred: false };
      st.interacted = true;
      dirtyMap.set(e.target, st);
    }
    if (e.target?.hasAttribute?.('aria-invalid')) syncAria(e.target, false);
  });

  document.addEventListener('invalid', (e) => {
    if (!supportsUserInvalid && e.target?.matches?.('input, select, textarea')) {
      dirtyMap.set(e.target, { interacted: true, blurred: true });
    }
    announced.add(e.target);
    syncAria(e.target, false);
  }, true);
}

async function loadModelBundle() {
  const statusEl = document.getElementById('bundle-status-label');
  try {
    const resp = await fetch('./furshield_model_bundle.json', { cache: 'no-cache' });
    if (resp.ok) {
      const json = await resp.json();
      if (json && json.multiclass_logistic && json.gbdt_longstay_100d) {
        activeBundle = json;
        const defTail = json.tail_days?.default;
        activeTailDays = Array.isArray(defTail) ? Number(defTail[4]) : Number(defTail ?? 135);
        abuseGuard = createAbuseGuard(activeBundle);
        if (statusEl) {
          statusEl.textContent =
            `Cloud-Trained OOF Model Bundle Active (${(json.oof_metrics?.n_rows || 14993).toLocaleString()} rescues, 0 leak)`;
        }
        return;
      }
    }
  } catch {
    // Offline or pre-export fallback
  }
  if (statusEl) {
    statusEl.textContent = 'Client-Side Float64 Engine Active (Embedded Reference Bundle)';
  }
}

function normalizeBreedCatalog(bundle, speciesType) {
  const rawBreeds = bundle.lookups?.breeds || FALLBACK_MODEL_BUNDLE.lookups.breeds;
  const entries = [];
  if (Array.isArray(rawBreeds)) {
    for (const b of rawBreeds) {
      const code = Number(b.id ?? b.code ?? b.BreedID);
      const sp = Number(b.type ?? b.species ?? b.Type ?? 0);
      if (!sp || sp === speciesType) {
        entries.push({ code, name: b.name || b.BreedName || `Breed ${code}` });
      }
    }
  } else {
    for (const [k, v] of Object.entries(rawBreeds)) {
      const code = Number(k);
      const obj = typeof v === 'string' ? { name: v, type: 0 } : v;
      const sp = Number(obj.type ?? obj.species ?? obj.Type ?? 0);
      if (!sp || sp === speciesType) {
        entries.push({ code, name: obj.name || `Breed ${code}` });
      }
    }
  }
  if (entries.length === 0) {
    entries.push(
      speciesType === 1
        ? { code: 307, name: 'Mixed Breed (Local Dog)' }
        : { code: 266, name: 'Domestic Short Hair (Local Cat)' }
    );
  }
  return entries;
}

function normalizeStateCatalog(bundle) {
  const rawStates = bundle.lookups?.states || FALLBACK_MODEL_BUNDLE.lookups.states;
  const entries = [];
  if (Array.isArray(rawStates)) {
    for (const s of rawStates) {
      const code = Number(s.id ?? s.code ?? s.StateID);
      entries.push({ code, name: s.name || s.StateName || `State ${code}` });
    }
  } else {
    for (const [k, v] of Object.entries(rawStates)) {
      const code = Number(k);
      const name = typeof v === 'string' ? v : (v.name || `State ${code}`);
      entries.push({ code, name });
    }
  }
  return entries;
}

function populateSelectOptions(selectEl, items, selectedVal) {
  selectEl.textContent = '';
  let matched = false;
  for (const item of items) {
    const opt = document.createElement('option');
    opt.value = String(item.code);
    opt.textContent = item.name;
    if (String(item.code) === String(selectedVal)) {
      opt.selected = true;
      matched = true;
    }
    selectEl.append(opt);
  }
  if (!matched && selectEl.options.length > 0) {
    selectEl.options[0].selected = true;
  }
}

function buildPawpularityToggles() {
  const container = document.getElementById('pawpularity-toggles-container');
  container.textContent = '';
  const features = activeBundle.pawpularity_model?.features || PAWPULARITY_KEYS;
  for (const feat of features) {
    const id = `paw-toggle-${feat.toLowerCase().replace(/\s+/g, '-')}`;
    const lbl = document.createElement('label');
    lbl.className = 'check-option';
    lbl.setAttribute('for', id);

    const chk = document.createElement('input');
    chk.type = 'checkbox';
    chk.id = id;
    chk.dataset.pawFeat = feat;
    chk.addEventListener('change', () => refreshPlaygroundInference());

    const span = document.createElement('span');
    span.textContent = feat;

    lbl.append(chk, span);
    container.append(lbl);
  }
}

function formatSampleLabel(pet, idx) {
  if (pet.name) return pet.name;
  const alias = pet.alias || `Rescue #${idx + 1}`;
  const sp = pet.species || (Number(pet.type ?? pet.Type) === 2 ? 'Cat' : 'Dog');
  const age = pet.age_months ?? pet.Age ?? 12;
  const st = pet.state_name || 'Malaysia';
  return `${alias} — ${sp} (${age}m, ${st})`;
}

function populateSamplePets() {
  const selectEl = document.getElementById('preset-pet-select');
  selectEl.textContent = '';
  const samples = (Array.isArray(activeBundle.sample_pets) && activeBundle.sample_pets.length > 0)
    ? activeBundle.sample_pets
    : FALLBACK_MODEL_BUNDLE.sample_pets;

  samples.forEach((pet, idx) => {
    const opt = document.createElement('option');
    opt.value = String(idx);
    opt.textContent = formatSampleLabel(pet, idx);
    selectEl.append(opt);
  });
}

function applyPetToForm(pet) {
  const species = Number(pet.Type ?? pet.type ?? (pet.species === 'Cat' ? 2 : 1));
  document.getElementById('species-dog').checked = species === 1;
  document.getElementById('species-cat').checked = species === 2;

  activePetMeta = {
    Gender: Number(pet.Gender ?? pet.gender ?? 1),
    Breed2: Number(pet.Breed2 ?? pet.breed2 ?? 0),
    Color1: Number(pet.Color1 ?? pet.color1 ?? 1),
    Color2: Number(pet.Color2 ?? pet.color2 ?? 0),
    Color3: Number(pet.Color3 ?? pet.color3 ?? 0)
  };

  const shortName = (pet.alias || pet.name || 'Kopi').split('—')[0].trim();
  document.getElementById('pet-name-input').value = shortName;

  const b1 = Number(pet.Breed1 ?? pet.breed1 ?? (species === 1 ? 307 : 266));
  const breeds = normalizeBreedCatalog(activeBundle, species);
  populateSelectOptions(document.getElementById('breed-select'), breeds, b1);

  const st = Number(pet.State ?? pet.state_id ?? 41326);
  const states = normalizeStateCatalog(activeBundle);
  populateSelectOptions(document.getElementById('state-select'), states, st);

  document.getElementById('age-input').value = String(Math.round(Number(pet.Age ?? pet.age_months ?? 24)));
  document.getElementById('quantity-input').value = String(Math.max(1, Math.round(Number(pet.Quantity ?? pet.quantity ?? 1))));
  document.getElementById('health-select').value = String(pet.Health ?? pet.health ?? 1);
  document.getElementById('maturity-select').value = String(pet.MaturitySize ?? pet.maturity_size ?? 2);
  document.getElementById('fur-select').value = String(pet.FurLength ?? pet.fur_length ?? 1);
  document.getElementById('vaccinated-select').value = String(pet.Vaccinated ?? pet.vaccinated ?? 2);
  document.getElementById('dewormed-select').value = String(pet.Dewormed ?? pet.dewormed ?? 2);
  document.getElementById('sterilized-select').value = String(pet.Sterilized ?? pet.sterilized ?? 2);
  document.getElementById('fee-input').value = String(Math.round(Number(pet.Fee ?? pet.fee_rm ?? 0)));
  document.getElementById('photo-input').value = String(Math.round(Number(pet.PhotoAmt ?? pet.photo_amt ?? 1)));
  document.getElementById('video-input').value = String(Math.round(Number(pet.VideoAmt ?? pet.video_amt ?? 0)));
  document.getElementById('desc-input').value =
    pet.Description ||
    pet.description_excerpt ||
    'Gentle Malaysian shelter rescue awaiting permanent home or Care-Bowl sponsorship.';

  const photoCnt = Number(pet.PhotoAmt ?? pet.photo_amt ?? 1);
  const toggles = pet.pawpularity_toggles || {
    'Subject Focus': photoCnt >= 3 ? 1 : 0,
    Eyes: photoCnt >= 1 ? 1 : 0,
    Face: photoCnt >= 1 ? 1 : 0,
    Near: photoCnt >= 4 ? 1 : 0,
    Blur: photoCnt === 0 ? 1 : 0
  };
  document.querySelectorAll('[data-paw-feat]').forEach((chk) => {
    const f = chk.dataset.pawFeat;
    chk.checked = Boolean(toggles[f] ?? pet[f] ?? 0);
  });

  refreshPlaygroundInference();
}

function generateRandomFreshRescue() {
  const randomNames = [
    'Teh-O', 'Biskut', 'Pandan', 'Sayang', 'Oyen', 'Cendol', 'Manja', 'Putih', 'Belang', 'Kacang'
  ];
  const narratives = [
    'Found sheltering under a hawker stall awning during monsoon rain. Gentle stray needing urgent vaccine booster and daily wet food support.',
    'Surrendered after owner relocation. House-trained, quiet senior companion often scrolled past due to dim kennel lighting.',
    'Rescued from roadside drain by independent fosterer. Friendly, alert appetite, awaiting spay/neuter voucher clearance.',
    'Playful, sweet kucing comel currently in overcrowded community foster room. Litter trained, WhatsApp to adopt.'
  ];
  const species = Math.random() < 0.55 ? 1 : 2;
  const breeds = normalizeBreedCatalog(activeBundle, species);
  const states = normalizeStateCatalog(activeBundle);
  const chosenBreed = breeds[Math.floor(Math.random() * breeds.length)].code;
  const chosenState = states[Math.floor(Math.random() * states.length)].code;
  const isUnderdogProfile = Math.random() < 0.65;

  const freshPet = {
    alias: randomNames[Math.floor(Math.random() * randomNames.length)],
    type: species,
    breed1: isUnderdogProfile ? (species === 1 ? 307 : 266) : chosenBreed,
    state_id: chosenState,
    age_months: isUnderdogProfile ? Math.floor(24 + Math.random() * 72) : Math.floor(2 + Math.random() * 14),
    quantity: Math.random() < 0.2 ? Math.floor(2 + Math.random() * 3) : 1,
    health: isUnderdogProfile && Math.random() < 0.45 ? (Math.random() < 0.7 ? 2 : 3) : 1,
    maturity_size: Math.floor(1 + Math.random() * 3),
    fur_length: Math.floor(1 + Math.random() * 3),
    vaccinated: isUnderdogProfile ? 2 : 1,
    dewormed: Math.random() < 0.5 ? 2 : 1,
    sterilized: Math.random() < 0.7 ? 2 : 1,
    fee_rm: Math.random() < 0.65 ? 0 : Math.floor(Math.random() * 4) * 50,
    photo_amt: isUnderdogProfile ? Math.floor(Math.random() * 2) : Math.floor(3 + Math.random() * 6),
    video_amt: isUnderdogProfile ? 0 : (Math.random() < 0.35 ? 1 : 0),
    description_excerpt: narratives[Math.floor(Math.random() * narratives.length)]
  };
  applyPetToForm(freshPet);
}

function readFormPetObject() {
  const species = document.getElementById('species-cat').checked ? 2 : 1;
  const desc = document.getElementById('desc-input').value || '';
  const nameStr = document.getElementById('pet-name-input').value.trim() || 'Rescue';
  const obj = {
    Name: nameStr,
    name: nameStr,
    Type: species,
    Breed1: Number(document.getElementById('breed-select').value || (species === 1 ? 307 : 266)),
    Breed2: Number(activePetMeta.Breed2 ?? 0),
    Gender: Number(activePetMeta.Gender ?? 1),
    Color1: Number(activePetMeta.Color1 ?? 1),
    Color2: Number(activePetMeta.Color2 ?? 0),
    Color3: Number(activePetMeta.Color3 ?? 0),
    State: Number(document.getElementById('state-select').value || 41326),
    Age: Math.max(0, Number(document.getElementById('age-input').value || 0)),
    Quantity: Math.max(1, Number(document.getElementById('quantity-input').value || 1)),
    Health: Number(document.getElementById('health-select').value || 1),
    MaturitySize: Number(document.getElementById('maturity-select').value || 2),
    FurLength: Number(document.getElementById('fur-select').value || 1),
    Vaccinated: Number(document.getElementById('vaccinated-select').value || 2),
    Dewormed: Number(document.getElementById('dewormed-select').value || 2),
    Sterilized: Number(document.getElementById('sterilized-select').value || 2),
    Fee: Math.max(0, Number(document.getElementById('fee-input').value || 0)),
    PhotoAmt: Math.max(0, Number(document.getElementById('photo-input').value || 0)),
    VideoAmt: Math.max(0, Number(document.getElementById('video-input').value || 0)),
    Description: desc
  };

  document.querySelectorAll('[data-paw-feat]').forEach((chk) => {
    obj[chk.dataset.pawFeat] = chk.checked ? 1 : 0;
  });

  return obj;
}

function refreshPlaygroundInference() {
  const pet = readFormPetObject();
  latestPetInput = pet;

  const trimmed = pet.Description.trim();
  const wordCount = trimmed.length === 0 ? 0 : trimmed.split(/\s+/).length;
  document.getElementById('desc-counter').textContent =
    `${pet.Description.length} chars · ${wordCount} words (auto-updates client-side NLP & keyword features)`;

  const pred = predictPet(activeBundle, pet, { tailDays: activeTailDays });
  const vetOffer = computeVetShieldOffer(activeBundle, pet, pred);
  latestPrediction = pred;
  latestVetOffer = vetOffer;

  const latencyStr = `${pred.latency_ms.toFixed(2)} ms`;
  document.getElementById('live-latency-badge').textContent = `Browser CPU: ${latencyStr}`;
  document.getElementById('hero-latency-val').textContent = latencyStr;

  const rateRm = Number(activeBundle.care_cost_rm_per_day ?? 3.0);
  document.getElementById('out-expected-days').textContent = `${pred.expected_care_days.toFixed(1)} d`;
  document.getElementById('out-tail-note').textContent = `At ${pred.tail_days}d right-censored tail`;
  document.getElementById('out-care-cost-rm').textContent = `RM ${pred.expected_care_cost_rm.toFixed(2)}`;
  document.getElementById('out-care-cost-usd').textContent =
    `USD $${pred.expected_care_cost_usd.toFixed(2)} @ RM ${rateRm.toFixed(2)}/day`;

  const gapSign = pred.visibility_need_gap >= 0 ? '+' : '';
  document.getElementById('out-gap-score').textContent = `${gapSign}${pred.visibility_need_gap.toFixed(1)} pp`;
  const gapBadge = document.getElementById('out-gap-badge');
  gapBadge.textContent = pred.gap_tier;
  gapBadge.dataset.tier = pred.gap_tier;
  document.getElementById('out-gap-ranks').textContent =
    `Care Need P${Math.round(pred.care_cost_pct)} vs Visibility P${Math.round(pred.visibility_pct)}`;

  if (pred.pawpularity_score !== null) {
    document.getElementById('pawpularity-summary-score').textContent =
      `Photo Checklist Score: ${pred.pawpularity_score.toFixed(1)} / 100`;
  }

  const arcLen = 210.5;
  const arcOffset = arcLen * (1 - Math.min(1, Math.max(0, pred.p_100d)));
  const arcEl = document.getElementById('gauge-arc-path');
  arcEl.setAttribute('stroke-dashoffset', arcOffset.toFixed(1));
  arcEl.setAttribute('stroke', pred.p_100d >= 0.42 ? '#d97706' : '#0f5132');
  document.getElementById('gauge-pct-text').textContent = `${(pred.p_100d * 100).toFixed(1)}%`;

  const barsWrap = document.getElementById('class-prob-bars');
  barsWrap.textContent = '';
  pred.class_probs.forEach((p, idx) => {
    const row = document.createElement('div');
    row.className = 'class-bar-row';

    const lbl = document.createElement('span');
    lbl.textContent = CLASS_LABELS[idx] || `Class ${idx}`;
    lbl.style.fontWeight = idx === 4 ? '800' : '600';

    const track = document.createElement('div');
    track.className = 'class-bar-track';

    const fill = document.createElement('div');
    fill.className = idx === 4 ? 'class-bar-fill is-tail' : 'class-bar-fill';
    fill.style.inlineSize = `${Math.max(2, p * 100).toFixed(1)}%`;
    track.append(fill);

    const val = document.createElement('span');
    val.textContent = `${(p * 100).toFixed(1)}%`;
    val.style.textAlign = 'end';
    val.style.fontWeight = '700';

    row.append(lbl, track, val);
    barsWrap.append(row);
  });

  const attribWrap = document.getElementById('attrib-bars-container');
  attribWrap.textContent = '';
  const maxAbs = Math.max(0.05, ...pred.top_contributions.map((c) => Math.abs(c.delta_log_odds)));
  for (const item of pred.top_contributions) {
    const row = document.createElement('div');
    row.className = 'attrib-row';

    const nameSpan = document.createElement('span');
    nameSpan.textContent = item.label;
    nameSpan.style.fontWeight = '600';

    const track = document.createElement('div');
    track.className = 'attrib-track';

    const fill = document.createElement('div');
    const isRisk = item.delta_log_odds >= 0;
    fill.className = isRisk ? 'attrib-fill-risk' : 'attrib-fill-safe';
    fill.style.inlineSize = `${Math.min(100, Math.max(6, (Math.abs(item.delta_log_odds) / maxAbs) * 100)).toFixed(1)}%`;
    track.append(fill);

    const tag = document.createElement('span');
    tag.className = `attrib-tag ${isRisk ? 'is-risk' : 'is-safe'}`;
    const sign = isRisk ? '+' : '';
    tag.textContent = `${sign}${item.delta_log_odds.toFixed(2)} ${isRisk ? 'Stay' : 'Fast'}`;

    row.append(nameSpan, track, tag);
    attribWrap.append(row);
  }

  const vetBox = document.getElementById('vet-shield-box');
  const vetDesc = document.getElementById('vet-shield-desc');
  const vetList = document.getElementById('vet-voucher-items');
  const vetStats = document.getElementById('vet-uplift-stats');
  const vetBtn = document.getElementById('open-checkout-with-vet-btn');

  vetList.textContent = '';
  if (vetOffer.eligible) {
    vetBox.classList.remove('is-complete');
    const cohortNote = vetOffer.adult_24m_cohort
      ? 'adult >=24m AIPW cohort active'
      : 'Adult >=24m observational estimate; 0.0 pp assumed for <24m';
    vetDesc.textContent =
      `Doubly-Robust AIPW audit (${(vetOffer.planning_haircut * 100).toFixed(0)}% planning haircut; ${cohortNote}; spay/neuter speedup clamped to 0.0 against shelter wait-time reverse causality):`;
    for (const it of vetOffer.items) {
      const li = document.createElement('li');
      li.textContent = `${it.label} — RM ${it.price_rm.toFixed(0)} (${it.rationale})`;
      vetList.append(li);
    }
    vetStats.textContent =
      `Voucher Total: RM ${vetOffer.total_voucher_rm.toFixed(0)} ($${vetOffer.total_voucher_usd.toFixed(2)}) · ` +
      `Conservative 100d+ Risk Drop: -${(vetOffer.prob_reduction * 100).toFixed(1)} pp · ` +
      `Expected Days Saved: ${vetOffer.expected_days_saved.toFixed(1)} d (RM ${vetOffer.care_cost_saved_rm.toFixed(0)} care saved)`;
    vetBtn.hidden = false;
    vetBtn.textContent = `Sponsor Care-Bowl + Vet-Shield (RM ${vetOffer.total_voucher_rm.toFixed(0)} Voucher)`;
  } else {
    vetBox.classList.add('is-complete');
    vetDesc.textContent =
      'This rescue already has complete verified Vaccination, Deworming, and Sterilization records. Direct 100% of Care-Bowl sponsorship to daily shelter rations.';
    vetStats.textContent = 'Vet-Shield Status: Fully Verified (RM 0 medical voucher needed)';
    vetBtn.hidden = true;
  }

  syncCustomElementWidget(pet, pred, vetOffer);
}

function syncCustomElementWidget(pet, pred, vetOffer) {
  const widget = document.getElementById('live-care-bowl-widget');
  if (!widget) return;

  const speciesLabel = pet.Type === 2 ? 'Cat' : 'Dog';
  const rateRm = Number(activeBundle.care_cost_rm_per_day ?? 3);
  const vetLabel = vetOffer.eligible
    ? vetOffer.items.map((i) => i.code.includes('steril') ? 'Sterilization' : 'Vaccine/Deworm').join(' + ')
    : 'Vet Complete';

  widget.setAttribute('pet-name', pet.name);
  widget.setAttribute('species', speciesLabel);
  widget.setAttribute('age-months', String(pet.Age));
  widget.setAttribute('expected-days', pred.expected_care_days.toFixed(1));
  widget.setAttribute('p100d', pred.p_100d.toFixed(4));
  widget.setAttribute('gap-score', pred.visibility_need_gap.toFixed(1));
  widget.setAttribute('gap-tier', pred.gap_tier);
  widget.setAttribute('care-rate-rm', String(rateRm));
  widget.setAttribute('vet-voucher-rm', String(vetOffer.total_voucher_rm));
  widget.setAttribute('vet-label', vetLabel);
  widget.setAttribute('match-eligible', pred.brand_match_unlocked ? 'true' : 'false');

  const snippet =
    `<script type="module" src="./widget.js"></script>\n` +
    `<furshield-care-bowl pet-name="${escapeHtmlAttr(pet.name)}" ` +
    `species="${escapeHtmlAttr(speciesLabel)}" age-months="${escapeHtmlAttr(pet.Age)}" ` +
    `expected-days="${pred.expected_care_days.toFixed(1)}" ` +
    `p100d="${pred.p_100d.toFixed(2)}" gap-score="${pred.visibility_need_gap.toFixed(1)}" ` +
    `gap-tier="${escapeHtmlAttr(pred.gap_tier)}" care-rate-rm="${escapeHtmlAttr(rateRm)}" ` +
    `vet-voucher-rm="${escapeHtmlAttr(vetOffer.total_voucher_rm)}" match-eligible="${pred.brand_match_unlocked}"></furshield-care-bowl>`;

  document.getElementById('embed-snippet-code').textContent = snippet;
}

function syncModalMatchControl(preserveChecked = false) {
  const matchCheck = document.getElementById('modal-match-check');
  const matchText = document.getElementById('modal-match-text');
  if (!latestPrediction?.brand_match_unlocked) {
    matchCheck.checked = false;
    matchCheck.disabled = true;
    matchText.textContent = 'Brand 2x-Match Locked (Reserved for Underdog Gap >= +15 pp)';
  } else if (csrPoolRemainingRm <= 0) {
    matchCheck.checked = false;
    matchCheck.disabled = true;
    matchText.textContent = 'Brand 2x-Match Pool Exhausted (RM 0 remaining in sandbox pool)';
  } else {
    matchCheck.disabled = false;
    if (!preserveChecked) matchCheck.checked = true;
    const effectiveCap = Math.min(90, csrPoolRemainingRm);
    matchText.textContent =
      `Apply Brand 2x-Match (${latestPrediction.gap_tier}, Cap RM ${effectiveCap.toFixed(0)} · Pool RM ${csrPoolRemainingRm.toFixed(0)})`;
  }
}

function openSandboxCheckoutModal({ days = 14, includeVet = false } = {}) {
  const dialog = document.getElementById('checkout-dialog');
  if (!dialog || !latestPrediction || !latestPetInput) return;

  document.getElementById('pledge-receipt-panel').hidden = true;
  document.getElementById('dialog-confirm-btn').disabled = false;
  document.getElementById('modal-days-slider').value = String(days);

  const vetCheck = document.getElementById('modal-vet-check');
  if (latestVetOffer?.eligible) {
    vetCheck.disabled = false;
    vetCheck.checked = Boolean(includeVet);
    document.getElementById('modal-vet-text').textContent =
      `Include Vet-Shield Voucher (RM ${latestVetOffer.total_voucher_rm.toFixed(0)})`;
  } else {
    vetCheck.checked = false;
    vetCheck.disabled = true;
    document.getElementById('modal-vet-text').textContent = 'Vet-Shield Already Complete (RM 0)';
  }

  syncModalMatchControl(false);
  updateCheckoutEscrowMath();
  if (!dialog.open) {
    dialog.showModal();
  }
}

function computeModalAmounts() {
  const rateRm = Number(activeBundle.care_cost_rm_per_day ?? 3);
  const fx = Number(activeBundle.fx_rm_per_usd ?? 4.40);
  const days = Number(document.getElementById('modal-days-slider').value || 14);
  const careRm = days * rateRm;
  const includeVet = document.getElementById('modal-vet-check').checked && latestVetOffer?.eligible;
  const vetRm = includeVet ? Number(latestVetOffer.total_voucher_rm) : 0;
  const donorRm = careRm + vetRm;

  const matchEnabled = document.getElementById('modal-match-check').checked &&
    latestPrediction?.brand_match_unlocked && csrPoolRemainingRm > 0;
  const matchRm = matchEnabled ? Math.min(donorRm, 90, csrPoolRemainingRm) : 0;
  const matchToCareRm = Math.min(careRm, matchRm);
  const matchToVetRm = Math.max(0, matchRm - matchToCareRm);
  const totalRm = donorRm + matchRm;

  return {
    days,
    rateRm,
    careRm,
    vetRm,
    donorRm,
    donorUsd: donorRm / fx,
    matchRm,
    matchToCareRm,
    matchToVetRm,
    totalRm,
    totalUsd: totalRm / fx,
    shelterCareDisbursementRm: careRm + matchToCareRm,
    panelVetDisbursementRm: vetRm + matchToVetRm
  };
}

function updateCheckoutEscrowMath() {
  const m = computeModalAmounts();
  const fx = Number(activeBundle.fx_rm_per_usd ?? 4.40);
  const petName = latestPetInput?.name || 'Rescue';

  document.getElementById('modal-days-label').textContent =
    `${m.days} Days (RM ${m.careRm.toFixed(0)} / $${(m.careRm / fx).toFixed(2)})`;
  document.getElementById('modal-pet-summary').textContent =
    `Target Rescue: ${petName} · Expected Stay ${latestPrediction.expected_care_days.toFixed(1)}d · ${latestPrediction.gap_tier}`;

  document.getElementById('flow-inflow-amt').textContent = `RM ${m.totalRm.toFixed(2)}`;
  document.getElementById('flow-inflow-break').textContent =
    `Donor RM ${m.donorRm.toFixed(0)} + Brand CSR RM ${m.matchRm.toFixed(0)}`;
  document.getElementById('flow-escrow-amt').textContent =
    `RM ${m.totalRm.toFixed(2)} ($${m.totalUsd.toFixed(2)})`;
  document.getElementById('flow-outflow-amt').textContent = `RM ${m.totalRm.toFixed(2)}`;
  document.getElementById('flow-outflow-break').textContent =
    `Shelter Care RM ${m.shelterCareDisbursementRm.toFixed(0)} · Panel Vet RM ${m.panelVetDisbursementRm.toFixed(0)}`;

  const confirmBtn = document.getElementById('dialog-confirm-btn');
  if (!confirmBtn.disabled) {
    confirmBtn.textContent =
      `Simulate Sandbox Pledge · RM ${m.donorRm.toFixed(0)} (RM 0 Charged)`;
  }
}

async function sha256Hex(message) {
  if (typeof crypto !== 'undefined' && crypto.subtle) {
    const data = new TextEncoder().encode(message);
    const hashBuf = await crypto.subtle.digest('SHA-256', data);
    return Array.from(new Uint8Array(hashBuf))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
  }
  let h = 2166136261;
  for (let i = 0; i < message.length; i += 1) {
    h ^= message.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

async function handleSandboxCheckoutSubmit(event) {
  event.preventDefault();
  const confirmBtn = document.getElementById('dialog-confirm-btn');
  if (confirmBtn.disabled) return;

  const form = event.currentTarget;
  if (!form.checkValidity()) {
    const firstInvalid = form.querySelector(':invalid');
    if (firstInvalid) firstInvalid.focus();
    return;
  }

  const m = computeModalAmounts();
  csrPoolRemainingRm = Math.max(0, csrPoolRemainingRm - m.matchRm);
  document.getElementById('hero-csr-pool').textContent = `RM ${csrPoolRemainingRm.toLocaleString()}`;

  const railInput = form.querySelector('input[name="payment_rail"]:checked');
  const rail = railInput ? railInput.value : 'DuitNow QR (Sandbox)';
  const donorName = document.getElementById('donor-name-input').value.trim();
  const donorEmail = document.getElementById('donor-email-input').value.trim();
  const createdAt = new Date().toISOString();

  const payloadCore = JSON.stringify({
    pet: latestPetInput.name,
    donorName,
    donorRm: m.donorRm,
    matchRm: m.matchRm,
    rail,
    createdAt
  });
  const digest = await sha256Hex(payloadCore);

  latestReceiptObj = {
    receipt_version: 'furshield-sandbox-1.0',
    sandbox_disclaimer: 'SIMULATED SANDBOX PLEDGE — NO REAL MONEY CHARGED',
    pledge_id: `FS-SBX-${digest.slice(0, 10).toUpperCase()}`,
    created_at_utc: createdAt,
    payment_rail: rail,
    donor: {
      display_name: donorName,
      receipt_email: donorEmail
    },
    rescue_profile: {
      name: latestPetInput.name,
      species: latestPetInput.Type === 2 ? 'Cat' : 'Dog',
      age_months: latestPetInput.Age,
      expected_care_days: Number(latestPrediction.expected_care_days.toFixed(2)),
      p_unadopted_100d: Number(latestPrediction.p_100d.toFixed(4)),
      visibility_need_gap_pp: Number(latestPrediction.visibility_need_gap.toFixed(2)),
      gap_tier: latestPrediction.gap_tier
    },
    escrow_ledger: {
      care_days_sponsored: m.days,
      donor_pledge_rm: m.donorRm,
      brand_2x_match_rm: m.matchRm,
      brand_match_to_care_rm: m.matchToCareRm,
      brand_match_to_vet_rm: m.matchToVetRm,
      total_escrow_rm: m.totalRm,
      total_escrow_usd: Number(m.totalUsd.toFixed(2)),
      shelter_ration_allocation_rm: m.shelterCareDisbursementRm,
      panel_vet_voucher_allocation_rm: m.panelVetDisbursementRm,
      early_adoption_rollover_rule: 'Unspent daily care automatically rolls to highest-gap rescue in same shelter'
    },
    verification_sha256: digest
  };

  syncModalMatchControl(true);
  confirmBtn.disabled = true;
  confirmBtn.textContent = 'Sandbox Pledge Recorded — Adjust Inputs to Simulate Another';
  updateCheckoutEscrowMath();

  document.getElementById('receipt-summary-line').textContent =
    `Receipt ${latestReceiptObj.pledge_id} · ${rail} · Donor RM ${m.donorRm} + CSR Match RM ${m.matchRm} = RM ${m.totalRm} ring-fenced for ${latestPetInput.name}.`;
  document.getElementById('pledge-receipt-panel').hidden = false;
  document.getElementById('download-receipt-btn').focus();
}

function downloadLatestReceiptJson() {
  if (!latestReceiptObj) return;
  const blob = new Blob([JSON.stringify(latestReceiptObj, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${latestReceiptObj.pledge_id.toLowerCase()}_receipt.json`;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/**
 * Section 3: Anti-Bot Stress-Test Lab using exact 10 ANTIBOT_FEATURES
 */
function runStressBatch(mode) {
  const rows = [];
  if (mode === 'normal') {
    const rails = ['DuitNow QR', 'FPX Transfer', 'Card Sandbox'];
    for (let i = 0; i < 10; i += 1) {
      simClockSec += 8 + (i % 5) * 3;
      txSeq += 1;
      const dwell = 28 + i * 7;
      rows.push({
        id: `TX-${String(txSeq).padStart(4, '0')}`,
        label: 'Normal Donor',
        is_malicious_truth: false,
        channel: rails[i % rails.length],
        fingerprint: `fp_human_${txSeq}`,
        timestamp_sec: simClockSec,
        dwell_seconds: dwell,
        tx_count_1m: 1,
        tx_count_10m: 1 + (i % 2),
        distinct_cards_10m: 1,
        small_amount_probe_ratio: 0.05,
        amount_rm: 21 + (i % 4) * 21,
        failed_attempts_10m: 0,
        ip_subnet_velocity_1h: 2,
        sponsor_match_claim_ratio: 0.30,
        session_age_sec_log1p: Math.log1p(dwell + 45),
        device_fp_reuse_count: 1,
        requests_brand_match: i % 2 === 0,
        pet_id: `pet_${(i % 4) + 1}`,
        shelter_id: `shelter_${(i % 3) + 1}`
      });
    }
  } else if (mode === 'bot_attack') {
    for (let i = 0; i < 25; i += 1) {
      simClockSec += 0.25;
      txSeq += 1;
      const dwell = 0.4 + (i % 3) * 0.3;
      rows.push({
        id: `TX-${String(txSeq).padStart(4, '0')}`,
        label: 'Card-Test Bot',
        is_malicious_truth: true,
        channel: 'Card Probe',
        fingerprint: i < 14 ? 'fp_botnet_node_a' : `fp_headless_${i % 3}`,
        timestamp_sec: simClockSec,
        dwell_seconds: dwell,
        tx_count_1m: 5 + (i % 4),
        tx_count_10m: 12 + (i % 6),
        distinct_cards_10m: 4 + (i % 3),
        small_amount_probe_ratio: 0.88,
        amount_rm: 3,
        failed_attempts_10m: 3 + (i % 3),
        ip_subnet_velocity_1h: 18 + i,
        sponsor_match_claim_ratio: 0.50,
        session_age_sec_log1p: Math.log1p(4 + (i % 5)),
        device_fp_reuse_count: 6 + (i % 4),
        requests_brand_match: false,
        pet_id: 'pet_probe',
        shelter_id: 'shelter_probe'
      });
    }
  } else if (mode === 'match_drain') {
    for (let i = 0; i < 12; i += 1) {
      const isSybil = i >= 2;
      simClockSec += isSybil ? 0.8 : 10;
      txSeq += 1;
      const dwell = isSybil ? 1.5 : 35;
      rows.push({
        id: `TX-${String(txSeq).padStart(4, '0')}`,
        label: isSybil ? 'CSR Sybil Drain' : 'High-Tier Donor',
        is_malicious_truth: isSybil,
        channel: 'FPX / Virtual Card',
        fingerprint: isSybil ? `fp_sybil_cluster_${i % 2}` : `fp_donor_vip_${i}`,
        timestamp_sec: simClockSec,
        dwell_seconds: dwell,
        tx_count_1m: isSybil ? 3 + (i % 3) : 1,
        tx_count_10m: isSybil ? 6 + i : 1,
        distinct_cards_10m: isSybil ? 2 : 1,
        small_amount_probe_ratio: isSybil ? 0.45 : 0.05,
        amount_rm: 60,
        failed_attempts_10m: isSybil ? 1 : 0,
        ip_subnet_velocity_1h: isSybil ? 11 : 2,
        sponsor_match_claim_ratio: isSybil ? 0.96 : 0.35,
        session_age_sec_log1p: Math.log1p(isSybil ? 9 : 110),
        device_fp_reuse_count: isSybil ? 5 : 1,
        requests_brand_match: true,
        pet_id: 'pet_kopi_target',
        shelter_id: 'shelter_klang_01'
      });
    }
  }

  const tbody = document.getElementById('antibot-tbody');
  for (const tx of rows) {
    const res = abuseGuard.evaluate(tx);
    labMetrics.total += 1;

    const flaggedBySystem = !res.approved || res.status === 'MATCH_CAP_HELD';
    if (res.status === 'APPROVED') {
      labMetrics.approved += 1;
    } else if (res.status === 'HTTP 429 RATE_LIMITED') {
      labMetrics.rateLimited429 += 1;
      if (tx.requests_brand_match) labMetrics.matchProtectedRm += tx.amount_rm;
    } else if (res.status === 'BLOCKED_FRAUD') {
      labMetrics.blockedFraud += 1;
      if (tx.requests_brand_match) labMetrics.matchProtectedRm += tx.amount_rm;
    } else if (res.status === 'MATCH_CAP_HELD') {
      labMetrics.approved += 1;
      labMetrics.matchProtectedRm += tx.amount_rm;
    }

    if (tx.is_malicious_truth && flaggedBySystem) labMetrics.tp += 1;
    if (!tx.is_malicious_truth && flaggedBySystem) labMetrics.fp += 1;
    if (tx.is_malicious_truth && !flaggedBySystem) labMetrics.fn += 1;

    const tr = document.createElement('tr');

    const th = document.createElement('th');
    th.scope = 'row';
    th.textContent = `${tx.id} · ${tx.label}`;

    const tdChan = document.createElement('td');
    tdChan.textContent = `${tx.channel} · RM ${tx.amount_rm}`;

    const tdVel = document.createElement('td');
    tdVel.textContent = `${tx.tx_count_1m}/min · ${tx.dwell_seconds.toFixed(1)}s dwell`;

    const tdRisk = document.createElement('td');
    tdRisk.textContent = `${(res.risk_prob * 100).toFixed(1)}%`;

    const tdDec = document.createElement('td');
    const pill = document.createElement('span');
    pill.className = 'status-pill';
    pill.dataset.status = res.status;
    pill.textContent = res.status;
    tdDec.append(pill);

    const tdReason = document.createElement('td');
    tdReason.textContent = res.reason;

    tr.append(th, tdChan, tdVel, tdRisk, tdDec, tdReason);
    tbody.prepend(tr);
  }

  while (tbody.children.length > 60) {
    tbody.lastElementChild.remove();
  }
  renderLabSummary();
}

function renderLabSummary() {
  document.getElementById('lab-approved-count').textContent = String(labMetrics.approved);
  document.getElementById('lab-429-count').textContent = String(labMetrics.rateLimited429);
  document.getElementById('lab-fraud-count').textContent = String(labMetrics.blockedFraud);
  document.getElementById('lab-match-protected').textContent =
    `RM ${labMetrics.matchProtectedRm.toLocaleString()} CSR match protected`;

  const auc = Number(activeBundle.antibot_model?.roc_auc ?? 0.991);
  document.getElementById('lab-model-auc').textContent = `Model ROC-AUC: ${auc.toFixed(3)}`;

  const prec = (labMetrics.tp + labMetrics.fp) > 0
    ? (labMetrics.tp / (labMetrics.tp + labMetrics.fp)) * 100
    : 100;
  const rec = (labMetrics.tp + labMetrics.fn) > 0
    ? (labMetrics.tp / (labMetrics.tp + labMetrics.fn)) * 100
    : 100;
  document.getElementById('lab-prec-recall').textContent = `${prec.toFixed(0)}% / ${rec.toFixed(0)}%`;
  document.getElementById('lab-total-tx-sub').textContent =
    `${labMetrics.total} simulated transactions evaluated`;
}

function resetStressLab() {
  abuseGuard.reset();
  txSeq = 0;
  labMetrics.total = 0;
  labMetrics.approved = 0;
  labMetrics.rateLimited429 = 0;
  labMetrics.blockedFraud = 0;
  labMetrics.matchProtectedRm = 0;
  labMetrics.tp = 0;
  labMetrics.fp = 0;
  labMetrics.fn = 0;
  document.getElementById('antibot-tbody').textContent = '';
  renderLabSummary();
}

function refreshUnitEconomics() {
  const mau = Number(document.getElementById('mau-slider').value || 50000);
  const scenEl = document.querySelector('input[name="econ_scenario"]:checked');
  const scen = scenEl ? scenEl.value : 'base';

  document.getElementById('mau-display-val').textContent = `${mau.toLocaleString()} MAU`;
  const res = computeUnitEconomics(activeBundle, mau, scen);

  document.getElementById('econ-gross-rm').textContent = `RM ${Math.round(res.gross_rm).toLocaleString()}`;
  document.getElementById('econ-gross-usd').textContent =
    `USD $${Math.round(res.gross_usd).toLocaleString()} / mo (P10–P90: RM ${Math.round(res.gross_rm_p10).toLocaleString()}–${Math.round(res.gross_rm_p90).toLocaleString()})`;
  document.getElementById('econ-net-rm').textContent = `RM ${Math.round(res.net_rm).toLocaleString()}`;
  document.getElementById('econ-net-days').textContent =
    `${Math.round(res.care_days_funded).toLocaleString()} Care-Bowl days funded / mo`;
  document.getElementById('econ-ledger-usd').textContent = `$${res.ledger_hosting_usd.toFixed(2)} / mo`;
  const ledgerRatePer1k = Number(activeBundle.unit_economics?.hosting_ledger_usd_per_1k ?? res.hosting_ledger_usd_per_1k ?? 0.42);
  document.getElementById('econ-overhead-pct').textContent =
    `$${ledgerRatePer1k.toFixed(2)}/1k MAU (${res.infra_overhead_pct.toFixed(2)}% infra ratio vs $${Math.round(res.cloud_gpu_ref_usd).toLocaleString()} Cloud GPU)`;
}

function populateOofTables() {
  const oof = activeBundle.oof_metrics || FALLBACK_MODEL_BUNDLE.oof_metrics;
  document.getElementById('hero-oof-rows').textContent =
    Number(oof.n_rows || 14993).toLocaleString();

  const baseTbody = document.getElementById('oof-baselines-tbody');
  baseTbody.textContent = '';
  const baselines = Array.isArray(oof.baselines)
    ? oof.baselines
    : Object.entries(oof.baselines || {}).map(([k, v]) => ({ key: k, ...v }));

  for (const b of baselines) {
    const tr = document.createElement('tr');
    const th = document.createElement('th');
    th.scope = 'row';
    th.textContent = b.name || b.model || b.key || 'Model';

    const vals = [
      Number(b.multiclass_logloss ?? b.log_loss ?? 0).toFixed(4),
      Number(b.roc_auc_100d ?? b.roc_auc ?? 0).toFixed(4),
      Number(b.pr_auc_100d ?? b.pr_auc ?? 0).toFixed(4),
      Number(b.brier_100d ?? b.brier ?? 0).toFixed(4),
      Number(b.ece_10bin ?? b.ece_100d ?? b.ece ?? 0).toFixed(4)
    ];
    tr.append(th);
    for (const v of vals) {
      const td = document.createElement('td');
      td.textContent = v;
      tr.append(td);
    }
    baseTbody.append(tr);
  }

  const subTbody = document.getElementById('oof-subgroups-tbody');
  subTbody.textContent = '';
  let flatSubgroups = [];
  if (Array.isArray(oof.subgroups)) {
    flatSubgroups = oof.subgroups;
  } else if (oof.subgroups && typeof oof.subgroups === 'object') {
    for (const [groupKey, list] of Object.entries(oof.subgroups)) {
      if (Array.isArray(list)) {
        for (const item of list) {
          const prefix = groupKey === 'age_bucket' ? 'Age ' : '';
          flatSubgroups.push({ ...item, displayLabel: `${prefix}${item.subgroup}` });
        }
      }
    }
  }

  for (const sg of flatSubgroups) {
    const tr = document.createElement('tr');
    const th = document.createElement('th');
    th.scope = 'row';
    th.textContent = sg.displayLabel || sg.subgroup || 'Subgroup';

    const tdN = document.createElement('td');
    tdN.textContent = Number(sg.n ?? 0).toLocaleString();

    const tdObs = document.createElement('td');
    tdObs.textContent = `${(Number(sg.true_p100 ?? sg.obs_rate_100d ?? 0) * 100).toFixed(1)}%`;

    const tdPred = document.createElement('td');
    tdPred.textContent = `${(Number(sg.pred_p100 ?? sg.pred_rate_100d ?? 0) * 100).toFixed(1)}%`;

    const tdAuc = document.createElement('td');
    tdAuc.textContent = sg.roc_auc != null
      ? Number(sg.roc_auc).toFixed(4)
      : Number(sg.roc_auc_100d ?? 0).toFixed(4);

    tr.append(th, tdN, tdObs, tdPred, tdAuc);
    subTbody.append(tr);
  }
}

function bindEvents() {
  const samplesGetter = () =>
    (Array.isArray(activeBundle.sample_pets) && activeBundle.sample_pets.length > 0)
      ? activeBundle.sample_pets
      : FALLBACK_MODEL_BUNDLE.sample_pets;

  document.getElementById('preset-pet-select').addEventListener('change', (e) => {
    const idx = Number(e.target.value) || 0;
    const pet = samplesGetter()[idx];
    if (pet) applyPetToForm(pet);
  });

  document.getElementById('random-rescue-btn').addEventListener('click', () => {
    generateRandomFreshRescue();
  });

  for (const radioId of ['species-dog', 'species-cat']) {
    document.getElementById(radioId).addEventListener('change', () => {
      activePetMeta.Breed2 = 0;
      const sp = document.getElementById('species-cat').checked ? 2 : 1;
      const breeds = normalizeBreedCatalog(activeBundle, sp);
      populateSelectOptions(document.getElementById('breed-select'), breeds, sp === 1 ? 307 : 266);
      refreshPlaygroundInference();
    });
  }

  document.getElementById('breed-select').addEventListener('change', () => {
    activePetMeta.Breed2 = 0;
  });

  const form = document.getElementById('rescue-playground-form');
  form.addEventListener('input', (e) => {
    if (e.target.name !== 'Type') refreshPlaygroundInference();
  });
  form.addEventListener('change', (e) => {
    if (e.target.name !== 'Type') refreshPlaygroundInference();
  });
  form.addEventListener('submit', (e) => e.preventDefault());

  document.querySelectorAll('.tail-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeTailDays = Number(btn.dataset.tail) || 135;
      document.querySelectorAll('.tail-btn').forEach((b) => {
        b.setAttribute('aria-pressed', b === btn ? 'true' : 'false');
      });
      refreshPlaygroundInference();
    });
  });

  document.getElementById('open-checkout-with-vet-btn').addEventListener('click', () => {
    openSandboxCheckoutModal({ days: 14, includeVet: true });
  });
  document.getElementById('open-checkout-care-only-btn').addEventListener('click', () => {
    openSandboxCheckoutModal({ days: 14, includeVet: false });
  });
  document.getElementById('widget-launch-modal-btn').addEventListener('click', () => {
    const w = document.getElementById('live-care-bowl-widget');
    openSandboxCheckoutModal({
      days: w?.selectedDays || 14,
      includeVet: w?.includeVetVoucher || false
    });
  });

  document.getElementById('live-care-bowl-widget').addEventListener('furshield-sponsor', (e) => {
    e.preventDefault();
    openSandboxCheckoutModal({
      days: e.detail?.selectedDays || 14,
      includeVet: Boolean(e.detail?.includeVet)
    });
  });

  document.getElementById('copy-snippet-btn').addEventListener('click', async () => {
    const text = document.getElementById('embed-snippet-code').textContent;
    const msgEl = document.getElementById('copy-status-msg');
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text);
        msgEl.textContent = 'Copied 1-line embed snippet!';
      } else {
        msgEl.textContent = 'Select snippet above and press Cmd/Ctrl+C.';
      }
    } catch {
      msgEl.textContent = 'Snippet ready above to copy.';
    }
  });

  const dialog = document.getElementById('checkout-dialog');
  const checkoutForm = document.getElementById('sandbox-checkout-form');
  const rearmCheckoutConfirm = () => {
    document.getElementById('dialog-confirm-btn').disabled = false;
    updateCheckoutEscrowMath();
  };
  document.getElementById('dialog-close-x').addEventListener('click', () => dialog.close());
  document.getElementById('dialog-cancel-btn').addEventListener('click', () => dialog.close());
  document.getElementById('receipt-done-btn').addEventListener('click', () => dialog.close());
  document.getElementById('modal-days-slider').addEventListener('input', rearmCheckoutConfirm);
  document.getElementById('modal-vet-check').addEventListener('change', rearmCheckoutConfirm);
  document.getElementById('modal-match-check').addEventListener('change', rearmCheckoutConfirm);
  checkoutForm.querySelectorAll('input[name="payment_rail"], #donor-name-input, #donor-email-input').forEach((el) => {
    el.addEventListener('input', rearmCheckoutConfirm);
    el.addEventListener('change', rearmCheckoutConfirm);
  });
  checkoutForm.addEventListener('submit', handleSandboxCheckoutSubmit);
  document.getElementById('download-receipt-btn').addEventListener('click', downloadLatestReceiptJson);

  document.getElementById('sim-normal-burst-btn').addEventListener('click', () => runStressBatch('normal'));
  document.getElementById('sim-bot-attack-btn').addEventListener('click', () => runStressBatch('bot_attack'));
  document.getElementById('sim-match-drain-btn').addEventListener('click', () => runStressBatch('match_drain'));
  document.getElementById('sim-reset-btn').addEventListener('click', resetStressLab);

  document.getElementById('mau-slider').addEventListener('input', refreshUnitEconomics);
  document.querySelectorAll('input[name="econ_scenario"]').forEach((r) => {
    r.addEventListener('change', refreshUnitEconomics);
  });
}

async function initApp() {
  setupModernAccessibilityEnhancements();
  await loadModelBundle();
  buildPawpularityToggles();
  populateSamplePets();
  populateOofTables();
  bindEvents();

  const samples = (Array.isArray(activeBundle.sample_pets) && activeBundle.sample_pets.length > 0)
    ? activeBundle.sample_pets
    : FALLBACK_MODEL_BUNDLE.sample_pets;
  applyPetToForm(samples[0]);

  refreshUnitEconomics();
  runStressBatch('normal');
}

initApp();
