/**
 * FurShield Care-Bowl — Pure Float64 Browser ML Inference Engine
 * Apache-2.0 License | Zero external dependencies | Zero network calls
 *
 * Bit-exact IEEE-754 float64 mirror (< 1e-8) of the Kaggle Python pipeline:
 *   - predictPet(bundle, featuresObj, options)
 *   - computeVetShieldOffer(bundle, featuresObj, pred)
 *   - scoreAntibot(bundle, tx)
 *   - createAbuseGuard(bundle)
 *   - computeUnitEconomics(bundle, mau, scenarioKey)
 */

export function sigmoid(z) {
  if (z >= 0.0) {
    const ez = Math.exp(-z);
    return 1.0 / (1.0 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1.0 + ez);
}

export function clip(val, lo, hi) {
  return Math.min(hi, Math.max(lo, val));
}

export function safeNum(val, fallback) {
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

function isFiniteNumericInput(val) {
  if (typeof val === 'number') return Number.isFinite(val);
  if (typeof val === 'string') return val.trim() !== '' && Number.isFinite(Number(val));
  return false;
}

function coalesceNum(primary, secondary, fallback) {
  if (isFiniteNumericInput(primary)) return safeNum(primary, fallback);
  if (isFiniteNumericInput(secondary)) return safeNum(secondary, fallback);
  return fallback;
}

export function logit(p) {
  const pc = clip(p, 1e-6, 1.0 - 1e-6);
  return Math.log(pc / (1.0 - pc));
}

export function softmax(logits) {
  let mx = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    if (logits[i] > mx) mx = logits[i];
  }
  const exps = new Array(logits.length);
  let s = 0.0;
  for (let i = 0; i < logits.length; i += 1) {
    const e = Math.exp(logits[i] - mx);
    exps[i] = e;
    s += e;
  }
  for (let i = 0; i < exps.length; i += 1) {
    exps[i] /= s;
  }
  return exps;
}

/**
 * Exact 101-point percentile grid interpolation matching Python pct_rank_from_grid (0..100 scale)
 */
export function pctRankFromGrid(val, grid) {
  if (!Array.isArray(grid) || grid.length === 0) return 50.0;
  const v = safeNum(val, NaN);
  if (!Number.isFinite(v)) return 50.0;
  if (v <= grid[0]) return 0.0;
  if (v >= grid[grid.length - 1]) return 100.0;
  const scale = 100.0 / (grid.length - 1);
  for (let k = 1; k < grid.length; k += 1) {
    if (v <= grid[k]) {
      const lo = grid[k - 1];
      const hi = grid[k];
      if (hi <= lo) return k * scale;
      const frac = (v - lo) / (hi - lo);
      return ((k - 1) + frac) * scale;
    }
  }
  return 100.0;
}

const URGENT_KW = [
  'urgent', 'abandon', 'stray', 'rescued', 'injured', 'sick',
  'blind', 'paralyz', 'shelter', 'boarding', 'foster', 'help'
];
const FRIENDLY_KW = [
  'friendly', 'playful', 'sweet', 'gentle', 'loving', 'affectionate',
  'toilet', 'litter', 'trained', 'cuddle', 'cute'
];
const CONTACT_KW = ['whatsapp', 'call', 'sms', 'contact', '01', 'pm ', 'message', 'tel'];
const MALAY_KW = ['kucing', 'anjing', 'comel', 'manja', 'tolong', 'bantu', 'percuma', 'rumah', 'makan'];
const GENERIC_NAMES = new Set(['', 'no name', 'unnamed', 'puppy', 'kitten', 'kittens', 'puppies', 'dog', 'cat', 'no', 'none']);

const HUMAN_FEATURE_LABELS = {
  is_cat: 'Cat Species Indicator',
  is_dog: 'Dog Species Indicator',
  age_months: 'Age (Months)',
  log1p_age: 'Log(1 + Age Months)',
  is_baby: 'Puppy / Kitten (<= 3m)',
  is_young_adult: 'Young Adult (3–12m)',
  is_senior: 'Senior Rescue (>= 48m)',
  is_mixed_breed: 'Mixed / Local Breed',
  is_dog_mixed: 'Malaysian Kampung / Mixed Dog',
  is_domestic_cat_breed: 'Domestic Short/Med/Long Hair Cat',
  is_pedigree_single: 'Single Pedigree Breed',
  has_second_breed: 'Cross-Breed Listing',
  age_x_is_cat: 'Age × Cat Interaction',
  age_x_is_mixed: 'Age × Mixed-Breed Interaction',
  is_female: 'Female Rescue',
  is_mixed_gender_group: 'Mixed-Gender Litter/Group',
  is_black_primary: 'Black Primary Coat',
  num_colors: 'Coat Color Count',
  maturity_size: 'Maturity Size',
  fur_length: 'Fur Length',
  vax_yes: 'Vaccinated (Verified)',
  vax_unknown: 'Vaccination Unknown',
  deworm_yes: 'Dewormed (Verified)',
  deworm_unknown: 'Deworming Unknown',
  sterilized_yes: 'Sterilized (Verified)',
  sterilized_unknown: 'Sterilization Unknown',
  vet_readiness_score: 'Vet Readiness Score (0–1)',
  health_impaired: 'Injured / Special Medical Need',
  log1p_quantity: 'Log(1 + Group Quantity)',
  photo_per_pet: 'Photos per Pet in Listing',
  has_fee: 'Has Adoption Fee',
  log1p_fee: 'Log(1 + Adoption Fee RM)',
  is_selangor: 'Selangor Location',
  is_kl: 'Kuala Lumpur Location',
  is_penang: 'Pulau Pinang Location',
  is_johor: 'Johor Location',
  photo_amt: 'Photo Count',
  log1p_photo_amt: 'Log(1 + Photo Count)',
  has_zero_photos: 'Zero-Photo Blind Spot',
  has_video: 'Has Listing Video',
  has_name: 'Named Personal Profile',
  log1p_desc_chars: 'Log(1 + Description Chars)',
  desc_word_count: 'Description Word Count',
  desc_has_urgent_kw: 'Urgent / Rescue Story Keywords',
  desc_has_friendly_kw: 'Friendly / Trained Keywords',
  desc_has_contact_kw: 'Direct Contact Prompt',
  desc_has_malay_kw: 'Bahasa Malaysia Listing Terms'
};

/**
 * Resolves any feature name from either a pre-computed feature map/vector
 * or a raw UI / sample_pet profile object, matching Python extract_features() 1:1.
 */
export function resolveFeature(bundle, featuresObj, featName) {
  const fallbackMean = safeNum(bundle?.feature_stats?.[featName]?.mean, 0.0);
  if (!featuresObj || typeof featuresObj !== 'object') {
    return fallbackMean;
  }

  if (Object.hasOwn(featuresObj, featName)) {
    const direct = featuresObj[featName];
    if (typeof direct === 'number' && Number.isFinite(direct)) return direct;
    if (typeof direct === 'boolean') return direct ? 1.0 : 0.0;
    if (typeof direct === 'string' && direct.trim() !== '' && Number.isFinite(Number(direct))) {
      return Number(direct);
    }
  }

  const rawName = String(featuresObj.Name ?? featuresObj.name ?? featuresObj.alias ?? '').trim();
  const rawDesc = String(featuresObj.Description ?? featuresObj.description_excerpt ?? '').trim();
  const descLow = rawDesc.toLowerCase();

  const inferredType = safeNum(featuresObj.is_cat, 0) >= 0.5 ? 2 : 1;
  const typeVal = coalesceNum(featuresObj.Type, featuresObj.type, inferredType);
  const isCat = typeVal === 2 ? 1.0 : 0.0;
  const age = clip(coalesceNum(featuresObj.Age, featuresObj.age_months, 12.0), 0.0, 240.0);
  const logAge = Math.log1p(age);

  const b1 = coalesceNum(featuresObj.Breed1, featuresObj.breed1, isCat ? 266 : 307);
  const b2 = coalesceNum(featuresObj.Breed2, featuresObj.breed2, 0);
  const c1 = coalesceNum(featuresObj.Color1, featuresObj.color1, 1);
  const c2 = coalesceNum(featuresObj.Color2, featuresObj.color2, 0);
  const c3 = coalesceNum(featuresObj.Color3, featuresObj.color3, 0);
  const gnd = coalesceNum(featuresObj.Gender, featuresObj.gender, 1);
  const matSize = clip(coalesceNum(featuresObj.MaturitySize, featuresObj.maturity_size, 2.0), 1.0, 4.0);
  const furLen = clip(coalesceNum(featuresObj.FurLength, featuresObj.fur_length, 1.0), 1.0, 3.0);

  const vax = coalesceNum(featuresObj.Vaccinated, featuresObj.vaccinated, 2);
  const dew = coalesceNum(featuresObj.Dewormed, featuresObj.dewormed, 2);
  const ste = coalesceNum(featuresObj.Sterilized, featuresObj.sterilized, 2);
  const hlt = coalesceNum(featuresObj.Health, featuresObj.health, 1);

  const fee = clip(coalesceNum(featuresObj.Fee, featuresObj.fee_rm, 0.0), 0.0, 5000.0);
  const qty = clip(coalesceNum(featuresObj.Quantity, featuresObj.quantity, 1.0), 1.0, 50.0);
  const photo = clip(coalesceNum(featuresObj.PhotoAmt, featuresObj.photo_amt, 0.0), 0.0, 30.0);
  const video = clip(coalesceNum(featuresObj.VideoAmt, featuresObj.video_amt, 0.0), 0.0, 20.0);
  const state = coalesceNum(featuresObj.State, featuresObj.state_id, 41326);

  const vaxYes = vax === 1 ? 1.0 : 0.0;
  const dewYes = dew === 1 ? 1.0 : 0.0;
  const steYes = ste === 1 ? 1.0 : 0.0;
  const isMixed = (b1 === 307 || b2 > 0 || b1 === 0) ? 1.0 : 0.0;
  const isDomCat = (b1 === 264 || b1 === 265 || b1 === 266 || b1 === 299) ? 1.0 : 0.0;
  const isPedigree = (![0, 307, 264, 265, 266, 299].includes(b1) && b2 === 0) ? 1.0 : 0.0;
  const wordsCount = rawDesc.length === 0 ? 0.0 : Math.min(rawDesc.split(/\s+/).length, 500.0);

  switch (featName) {
    case 'is_cat': return isCat;
    case 'is_dog': return 1.0 - isCat;
    case 'age_months':
    case 'Age': return age;
    case 'log1p_age': return logAge;
    case 'is_baby': return age <= 3.0 ? 1.0 : 0.0;
    case 'is_young_adult': return (age > 3.0 && age <= 12.0) ? 1.0 : 0.0;
    case 'is_senior': return age >= 48.0 ? 1.0 : 0.0;
    case 'is_mixed_breed': return isMixed;
    case 'is_dog_mixed': return (1.0 - isCat) * (b1 === 307 ? 1.0 : 0.0);
    case 'is_domestic_cat_breed': return isDomCat;
    case 'is_pedigree_single':
    case 'is_purebred': return isPedigree;
    case 'has_second_breed': return b2 > 0 ? 1.0 : 0.0;
    case 'age_x_is_cat': return logAge * isCat;
    case 'age_x_is_mixed': return logAge * isMixed;
    case 'is_female': return gnd === 2 ? 1.0 : 0.0;
    case 'is_mixed_gender_group': return gnd === 3 ? 1.0 : 0.0;
    case 'is_black_primary': return c1 === 1 ? 1.0 : 0.0;
    case 'num_colors': return (c1 > 0 ? 1.0 : 0.0) + (c2 > 0 ? 1.0 : 0.0) + (c3 > 0 ? 1.0 : 0.0);
    case 'maturity_size':
    case 'MaturitySize': return matSize;
    case 'fur_length':
    case 'FurLength': return furLen;
    case 'vax_yes':
    case 'vaccinated_yes': return vaxYes;
    case 'vax_unknown': return vax === 3 ? 1.0 : 0.0;
    case 'deworm_yes':
    case 'dewormed_yes': return dewYes;
    case 'deworm_unknown': return dew === 3 ? 1.0 : 0.0;
    case 'sterilized_yes': return steYes;
    case 'sterilized_unknown': return ste === 3 ? 1.0 : 0.0;
    case 'vet_readiness_score': return (vaxYes + dewYes + steYes) / 3.0;
    case 'health_impaired': return (hlt === 2 || hlt === 3) ? 1.0 : 0.0;
    case 'Health': return hlt;
    case 'Quantity': return qty;
    case 'log1p_quantity': return Math.log1p(qty);
    case 'photo_per_pet': return photo / qty;
    case 'has_fee': return fee > 0.0 ? 1.0 : 0.0;
    case 'log1p_fee': return Math.log1p(fee);
    case 'is_selangor': return state === 41326 ? 1.0 : 0.0;
    case 'is_kl': return state === 41401 ? 1.0 : 0.0;
    case 'is_penang': return state === 41327 ? 1.0 : 0.0;
    case 'is_johor': return state === 41336 ? 1.0 : 0.0;
    case 'photo_amt': return photo;
    case 'log1p_photo_amt':
    case 'log1p_photo': return Math.log1p(photo);
    case 'has_zero_photos': return photo === 0.0 ? 1.0 : 0.0;
    case 'has_video': return video > 0.0 ? 1.0 : 0.0;
    case 'has_name': return (!GENERIC_NAMES.has(rawName.toLowerCase()) && rawName.length >= 2) ? 1.0 : 0.0;
    case 'log1p_desc_chars':
    case 'log1p_desc_len': return Math.log1p(rawDesc.length);
    case 'desc_word_count': return wordsCount;
    case 'desc_has_urgent_kw': return URGENT_KW.some((k) => descLow.includes(k)) ? 1.0 : 0.0;
    case 'desc_has_friendly_kw': return FRIENDLY_KW.some((k) => descLow.includes(k)) ? 1.0 : 0.0;
    case 'desc_has_contact_kw': return CONTACT_KW.some((k) => descLow.includes(k)) ? 1.0 : 0.0;
    case 'desc_has_malay_kw': return MALAY_KW.some((k) => descLow.includes(k)) ? 1.0 : 0.0;
    default: {
      const snake = featName.toLowerCase().replace(/\s+/g, '_');
      for (const k of Object.keys(featuresObj)) {
        if (k.toLowerCase().replace(/\s+/g, '_') === snake) {
          if (typeof featuresObj[k] === 'boolean') return featuresObj[k] ? 1.0 : 0.0;
          if (isFiniteNumericInput(featuresObj[k])) return safeNum(featuresObj[k], fallbackMean);
        }
      }
      return fallbackMean;
    }
  }
}

export function extractFeatureVector(bundle, featuresObj, targetFeatures) {
  const featFallback = (f, idx = -1) => {
    if (idx >= 0 && bundle?.visibility_model && targetFeatures === bundle.visibility_model.features) {
      return safeNum(bundle.visibility_model.mean?.[idx] ?? bundle?.feature_stats?.[f]?.mean, 0.0);
    }
    return safeNum(bundle?.feature_stats?.[f]?.mean, 0.0);
  };

  if (Array.isArray(featuresObj)) {
    if (featuresObj.length === targetFeatures.length) {
      return featuresObj.map((v, i) => (isFiniteNumericInput(v) ? safeNum(v, 0.0) : featFallback(targetFeatures[i], i)));
    }
    const master = bundle?.features || [];
    if (featuresObj.length === master.length) {
      return targetFeatures.map((f, i) => {
        const idx = master.indexOf(f);
        const fb = featFallback(f, i);
        return idx >= 0 && isFiniteNumericInput(featuresObj[idx]) ? safeNum(featuresObj[idx], fb) : fb;
      });
    }
  }
  if (featuresObj && Array.isArray(featuresObj.features) && targetFeatures === bundle?.features) {
    return featuresObj.features.map((v, i) => (isFiniteNumericInput(v) ? safeNum(v, 0.0) : featFallback(targetFeatures[i], i)));
  }
  if (
    featuresObj &&
    Array.isArray(featuresObj.visibility_features) &&
    bundle?.visibility_model &&
    targetFeatures === bundle.visibility_model.features
  ) {
    return featuresObj.visibility_features.map((v, i) => (isFiniteNumericInput(v) ? safeNum(v, 0.0) : featFallback(targetFeatures[i], i)));
  }

  const out = new Array(targetFeatures.length);
  for (let i = 0; i < targetFeatures.length; i += 1) {
    out[i] = safeNum(resolveFeature(bundle, featuresObj, targetFeatures[i]), featFallback(targetFeatures[i], i));
  }
  return out;
}

export function scaleFeatureVector(xRaw, featureList, modelSpec, bundle) {
  const mode = modelSpec?.scaling ?? 'standardized';
  if (mode === 'raw') {
    return xRaw.slice();
  }
  const out = new Array(xRaw.length);
  const stats = bundle?.feature_stats || {};
  for (let i = 0; i < xRaw.length; i += 1) {
    const f = featureList[i];
    if (Array.isArray(modelSpec?.mean) && Array.isArray(modelSpec?.std)) {
      out[i] = (xRaw[i] - Number(modelSpec.mean[i])) / Math.max(Number(modelSpec.std[i]), 1e-9);
    } else if (modelSpec?.mean && typeof modelSpec.mean === 'object' && Object.hasOwn(modelSpec.mean, f)) {
      out[i] = (xRaw[i] - Number(modelSpec.mean[f])) / Math.max(Number(modelSpec.std?.[f] ?? 1.0), 1e-9);
    } else if (Object.hasOwn(stats, f)) {
      out[i] = (xRaw[i] - Number(stats[f].mean)) / Math.max(Number(stats[f].std), 1e-9);
    } else {
      out[i] = xRaw[i];
    }
  }
  return out;
}

function parseTailVectors(bundle) {
  const td = bundle?.tail_days || {};
  let defaultVec = [0.5, 4.0, 19.0, 60.0, 135.0];
  if (Array.isArray(td.default) && td.default.length === 5) {
    defaultVec = td.default.map((v) => Number(v));
  } else if (typeof td.default === 'number') {
    const base = Array.isArray(td.class_midpoints) && td.class_midpoints.length >= 4
      ? td.class_midpoints.slice(0, 4).map(Number)
      : [0.5, 4.0, 19.0, 60.0];
    defaultVec = [...base, Number(td.default)];
  }

  const sensMap = {
    [Math.round(defaultVec[4])]: defaultVec.slice()
  };
  const rawSens = td.sensitivity || {};
  if (Array.isArray(rawSens)) {
    for (const val of rawSens) {
      sensMap[Math.round(Number(val))] = [...defaultVec.slice(0, 4), Number(val)];
    }
  } else if (typeof rawSens === 'object') {
    for (const [k, v] of Object.entries(rawSens)) {
      if (Array.isArray(v) && v.length === 5) {
        sensMap[Number(k)] = v.map(Number);
      } else if (typeof v === 'number') {
        sensMap[Number(k)] = [...defaultVec.slice(0, 4), Number(v)];
      }
    }
  }
  for (const stdTail of [120, 135, 150, 180]) {
    if (!sensMap[stdTail]) {
      sensMap[stdTail] = [...defaultVec.slice(0, 4), stdTail];
    }
  }
  return { defaultVec, sensMap };
}

/**
 * Exact client-side pet adoption speed, long-stay probability, expected care cost,
 * visibility-need gap, Pawpularity score, and local feature attribution inference.
 */
export function predictPet(bundle, featuresObj, options = {}) {
  const t0 = typeof performance !== 'undefined' ? performance.now() : 0;
  const featureList = bundle.features || [];
  const xRaw = extractFeatureVector(bundle, featuresObj, featureList);

  // 1. Multiclass Logistic 5-class model
  const ml = bundle.multiclass_logistic;
  const xLog = scaleFeatureVector(xRaw, featureList, ml, bundle);
  const numClasses = ml.coef.length;
  const mcLogits = new Array(numClasses);
  for (let c = 0; c < numClasses; c += 1) {
    let acc = Number(ml.intercept[c]);
    const row = ml.coef[c];
    for (let j = 0; j < row.length; j += 1) {
      acc += Number(row[j]) * xLog[j];
    }
    mcLogits[c] = acc;
  }
  const pLogClasses = softmax(mcLogits);
  const classes = Array.isArray(ml.classes) ? ml.classes : [0, 1, 2, 3, 4];
  const k4Idx = classes.indexOf(4) >= 0 ? classes.indexOf(4) : 4;
  const pLogK4 = pLogClasses[k4Idx];

  // 2. Compact Pure-JSON GBDT 100-Day Hazard (raw features unless specified)
  const gbdt = bundle.gbdt_longstay_100d;
  const xGbdt = gbdt.scaling === 'standardized'
    ? scaleFeatureVector(xRaw, featureList, gbdt, bundle)
    : xRaw;

  let rawScore = Number(gbdt.init_logit ?? 0.0);
  const lrG = Number(gbdt.learning_rate ?? 1.0);
  const trees = gbdt.trees || [];
  for (let t = 0; t < trees.length; t += 1) {
    const tree = Array.isArray(trees[t]) ? trees[t] : trees[t].nodes;
    let idx = 0;
    let guard = 0;
    while (idx >= 0 && idx < tree.length && guard < 1024) {
      guard += 1;
      const node = tree[idx];
      if (node.f === -1 || node.f === null || node.f === undefined) {
        rawScore += lrG * Number(node.v);
        break;
      }
      idx = xGbdt[node.f] <= Number(node.t) ? node.l : node.r;
    }
  }
  const pGbdt = sigmoid(rawScore);

  // 3. Blend + Platt Calibration + Simplex Rescaling
  const bc = bundle.blend_and_calibration;
  const pBlend = Number(bc.logistic_weight) * pLogK4 + Number(bc.gbdt_weight) * pGbdt;
  const p100d = sigmoid(Number(bc.platt_a) * logit(pBlend) + Number(bc.platt_b));

  let remLog = 0.0;
  for (let k = 0; k < numClasses; k += 1) {
    if (k !== k4Idx) remLog += pLogClasses[k];
  }
  const pClasses = new Array(numClasses);
  if (remLog > 1e-12) {
    const scale = (1.0 - p100d) / remLog;
    for (let k = 0; k < numClasses; k += 1) {
      pClasses[k] = k === k4Idx ? p100d : pLogClasses[k] * scale;
    }
  } else {
    const uniformRem = (1.0 - p100d) / Math.max(1, numClasses - 1);
    for (let k = 0; k < numClasses; k += 1) {
      pClasses[k] = k === k4Idx ? p100d : uniformRem;
    }
  }

  // 4. Expected Care Days E[D] across default & sensitivity right-censored tails
  const { defaultVec, sensMap } = parseTailVectors(bundle);
  const defaultTailScalar = defaultVec[4];
  const activeTailScalar = options.tailDays !== undefined
    ? Math.max(1.0, safeNum(options.tailDays, defaultTailScalar))
    : defaultTailScalar;
  const activeVec = sensMap[Math.round(activeTailScalar)] || [...defaultVec.slice(0, 4), activeTailScalar];

  const careRateRm = Math.max(0.0, safeNum(bundle.care_cost_rm_per_day, 3.0));
  const fxRmPerUsd = Math.max(1e-9, safeNum(bundle.fx_rm_per_usd, 4.40));

  let defaultExpDays = 0.0;
  let activeExpDays = 0.0;
  for (let k = 0; k < 5; k += 1) {
    defaultExpDays += defaultVec[k] * pClasses[k];
    activeExpDays += activeVec[k] * pClasses[k];
  }
  const defaultCareCostRm = defaultExpDays * careRateRm;
  const activeCareCostRm = activeExpDays * careRateRm;
  const activeCareCostUsd = activeCareCostRm / fxRmPerUsd;

  const tailSensitivity = {};
  for (const [tKey, vec] of Object.entries(sensMap)) {
    let dSum = 0.0;
    for (let k = 0; k < 5; k += 1) dSum += vec[k] * pClasses[k];
    const cRm = dSum * careRateRm;
    tailSensitivity[tKey] = {
      tail_days: vec[4],
      expected_care_days: dSum,
      expected_care_cost_rm: cRm,
      expected_care_cost_usd: cRm / fxRmPerUsd
    };
  }

  // 5. Visibility Model (standardized Ridge clamped to [0, 1]) + Percentile Need Gap [-100, +100]
  const vm = bundle.visibility_model || {};
  const visFeatures = vm.features || featureList;
  const xVisRaw = options.visibilityFeatures
    ? options.visibilityFeatures.map((v, i) => safeNum(v, safeNum(vm.mean?.[i], 0.0)))
    : extractFeatureVector(bundle, featuresObj, visFeatures);
  const xVis = scaleFeatureVector(xVisRaw, visFeatures, vm, bundle);
  let visDot = Number(vm.intercept ?? 0.0);
  const visCoef = vm.coef || [];
  for (let j = 0; j < visCoef.length; j += 1) {
    visDot += Number(visCoef[j]) * xVis[j];
  }
  const visibilityScore = clip(visDot, 0.0, 1.0);
  const careCostPct = pctRankFromGrid(defaultCareCostRm, vm.ref_care_cost_quantiles || []);
  const visibilityPct = pctRankFromGrid(visibilityScore, vm.ref_vis_quantiles || []);
  const visibilityNeedGap = careCostPct - visibilityPct;

  let gapTier = 'Balanced';
  if (visibilityNeedGap >= 35.0) {
    gapTier = 'Critical Underdog';
  } else if (visibilityNeedGap >= 15.0) {
    gapTier = 'Elevated';
  }
  const brandMatchUnlocked = visibilityNeedGap >= 15.0;

  // 6. Optional 12-Flag Pawpularity Photo Checklist Model
  let pawpularityScore = null;
  const pm = bundle.pawpularity_model;
  if (pm && Array.isArray(pm.features) && Array.isArray(pm.coef)) {
    const xPawRaw = extractFeatureVector(bundle, featuresObj, pm.features);
    const xPaw = scaleFeatureVector(xPawRaw, pm.features, { ...pm, scaling: pm.scaling ?? 'raw' }, bundle);
    let pawVal = Number(pm.intercept ?? 0.38);
    for (let j = 0; j < pm.coef.length; j += 1) {
      pawVal += Number(pm.coef[j]) * xPaw[j];
    }
    const scaled100 = pm.target_scale === 'normalized_0_to_1' || Math.abs(Number(pm.intercept ?? 0)) <= 1.5
      ? pawVal * 100.0
      : pawVal;
    pawpularityScore = clip(scaled100, 1.0, 100.0);
  }

  // 7. Local Feature Contributions (deviation z_j x centered class-4 log-odds)
  const contributions = [];
  for (let j = 0; j < featureList.length; j += 1) {
    const f = featureList[j];
    let meanCoef = 0.0;
    for (let c = 0; c < numClasses; c += 1) {
      meanCoef += Number(ml.coef[c][j]);
    }
    meanCoef /= numClasses;
    const centeredK4 = Number(ml.coef[k4Idx][j]) - meanCoef;
    const zVal = xLog[j];
    const deltaLogOdds = centeredK4 * zVal;
    contributions.push({
      feature: f,
      label: HUMAN_FEATURE_LABELS[f] || f,
      raw_value: xRaw[j],
      mean_value: Number(bundle.feature_stats?.[f]?.mean ?? 0.0),
      z_score: zVal,
      delta_log_odds: deltaLogOdds,
      direction: deltaLogOdds >= 0 ? 'increases_stay' : 'faster_adoption'
    });
  }
  contributions.sort((a, b) => Math.abs(b.delta_log_odds) - Math.abs(a.delta_log_odds));

  const latencyMs = typeof performance !== 'undefined' ? Math.max(0.01, performance.now() - t0) : 0.05;

  return {
    p_log_classes: pLogClasses,
    class_probs_logistic: pLogClasses,
    p_log_k4: pLogK4,
    gbdt_logit: rawScore,
    p_gbdt_100d: pGbdt,
    p_gbdt: pGbdt,
    p_blend_raw: pBlend,
    p_classes: pClasses,
    class_probs: pClasses,
    p_100d: p100d,
    tail_days: activeTailScalar,
    expected_days: defaultExpDays,
    expected_care_days: activeExpDays,
    care_cost_rm: defaultCareCostRm,
    expected_care_cost_rm: activeCareCostRm,
    expected_care_cost_usd: activeCareCostUsd,
    tail_sensitivity: tailSensitivity,
    visibility_score: visibilityScore,
    care_cost_pct: careCostPct,
    visibility_pct: visibilityPct,
    visibility_need_gap: visibilityNeedGap,
    gap_tier: gapTier,
    brand_match_unlocked: brandMatchUnlocked,
    pawpularity_score: pawpularityScore,
    top_contributions: contributions.slice(0, 6),
    latency_ms: latencyMs
  };
}

/**
 * Counterfactual Vet-Shield Micro-Voucher Offer & Conservative AIPW Planning Audit
 */
export function computeVetShieldOffer(bundle, featuresObj, pred = null) {
  const activePred = pred || predictPet(bundle, featuresObj);
  const vs = bundle?.vet_shield_uplift || {};
  const haircut = clip(safeNum(vs.planning_haircut, 0.50), 0.0, 1.0);
  const prices = vs.prices_rm || {};
  const fx = Math.max(1e-9, safeNum(bundle?.fx_rm_per_usd, 4.40));
  const careRate = Math.max(0.0, safeNum(bundle?.care_cost_rm_per_day, 3.0));

  const vaxYes = resolveFeature(bundle, featuresObj, 'vax_yes');
  const dewYes = resolveFeature(bundle, featuresObj, 'deworm_yes');
  const steYes = resolveFeature(bundle, featuresObj, 'sterilized_yes');
  const ageMonths = resolveFeature(bundle, featuresObj, 'age_months');
  const isAdult24m = ageMonths >= 24.0;

  const needsVac = vaxYes < 0.5;
  const needsDew = dewYes < 0.5;
  const needsSte = steYes < 0.5 && ageMonths >= 4;

  const items = [];
  let totalVoucherRm = 0.0;
  let conservativeProbDrop = 0.0;

  const rawVacPlanDelta = vs.planning_vaccinated_delta_prob !== undefined
    ? Math.max(0.0, -safeNum(vs.planning_vaccinated_delta_prob, 0.0))
    : Math.max(0.0, -safeNum(vs.vaccinated_delta_prob, -0.0342) * haircut);
  // Gate planning_vaccinated_delta_prob strictly to adults >=24m matching the adult >=24m AIPW cohort
  const vacPlanDelta = isAdult24m ? rawVacPlanDelta : 0.0;
  const dewPlanDelta = vs.planning_dewormed_delta_prob !== undefined
    ? Math.max(0.0, -safeNum(vs.planning_dewormed_delta_prob, 0.0))
    : 0.0;
  const stePlanDelta = vs.planning_sterilized_delta_prob !== undefined
    ? Math.max(0.0, -safeNum(vs.planning_sterilized_delta_prob, 0.0))
    : 0.0;

  if (needsVac || needsDew) {
    const bundlePrice = Math.max(0.0, safeNum(prices.deworm_vax_bundle ?? prices.vaccine_deworm, 45.0));
    let label;
    let rationale;
    if (needsVac && needsDew) {
      label = 'Deworm + Core Vaccine Bundle Voucher';
      rationale = isAdult24m
        ? '50%-haircut adult >=24m AIPW observational adoption speedup (0.0 pp claimed for deworming)'
        : 'Adult >=24m observational estimate; 0.0 pp assumed for <24m';
    } else if (needsVac) {
      label = 'Core Vaccination Clinic Voucher (Combined Deworm/Vax Pack)';
      rationale = isAdult24m
        ? '50%-haircut adult >=24m AIPW observational adoption speedup'
        : 'Adult >=24m observational estimate; 0.0 pp assumed for <24m';
    } else {
      label = 'Deworming Clinic Voucher (Combined Deworm/Vax Pack)';
      rationale = isAdult24m
        ? 'RM 45 covers combined clinic deworm/vax pack; 0.0 pp conservative speedup claimed for deworming alone'
        : 'RM 45 covers combined clinic deworm/vax pack; 0.0 pp conservative speedup claimed for deworming alone (Adult >=24m observational estimate; 0.0 pp assumed for <24m)';
    }
    const itemDrop = (needsVac ? vacPlanDelta : 0.0) + (needsDew ? dewPlanDelta : 0.0);
    items.push({
      code: 'deworm_vax_bundle',
      label,
      price_rm: bundlePrice,
      conservative_prob_drop: itemDrop,
      rationale
    });
    totalVoucherRm += bundlePrice;
    conservativeProbDrop += itemDrop;
  }

  if (needsSte) {
    const stePrice = Math.max(0.0, safeNum(prices.sterilization_voucher ?? prices.sterilization, 120.0));
    items.push({
      code: 'sterilization_voucher',
      label: 'Spay / Neuter Sterilization Voucher',
      price_rm: stePrice,
      conservative_prob_drop: stePlanDelta,
      rationale: 'Stray-population welfare & 2x Brand-Match ROI (speedup clamped to 0.0 against wait-time bias)'
    });
    totalVoucherRm += stePrice;
    conservativeProbDrop += stePlanDelta;
  }

  const cappedDrop = Math.min(Math.max(0.0, activePred.p_100d - 0.03), conservativeProbDrop);
  const projectedP100d = Math.max(0.03, activePred.p_100d - cappedDrop);

  const { defaultVec } = parseTailVectors(bundle);
  const nonTailProbs = Array.isArray(activePred.class_probs) ? activePred.class_probs.slice(0, 4) : [];
  const nonTailSum = nonTailProbs.reduce((acc, p) => acc + Math.max(0.0, safeNum(p, 0.0)), 0.0);
  let nonTailAvgDays = 26.38;
  if (nonTailProbs.length === 4 && nonTailSum > 1e-12) {
    nonTailAvgDays = 0.0;
    for (let k = 0; k < 4; k += 1) {
      nonTailAvgDays += (Math.max(0.0, safeNum(nonTailProbs[k], 0.0)) / nonTailSum) * safeNum(defaultVec[k], 0.0);
    }
  }

  const expectedDaysSaved = Math.max(0.0, cappedDrop * (activePred.tail_days - nonTailAvgDays));
  const careCostSavedRm = expectedDaysSaved * careRate;

  return {
    eligible: items.length > 0,
    items,
    age_months: ageMonths,
    adult_24m_cohort: isAdult24m,
    non_tail_avg_days: nonTailAvgDays,
    planning_haircut: haircut,
    total_voucher_rm: totalVoucherRm,
    total_voucher_usd: totalVoucherRm / fx,
    baseline_p_100d: activePred.p_100d,
    projected_p_100d: projectedP100d,
    prob_reduction: cappedDrop,
    expected_days_saved: expectedDaysSaved,
    care_cost_saved_rm: careCostSavedRm,
    care_cost_saved_usd: careCostSavedRm / fx,
    confounding_note: vs.confounding_caveat || null
  };
}

/**
 * Standardized Logistic Anti-Bot & Donation Abuse Velocity Scorer (Fail-Closed on Non-Finite Input)
 */
export function scoreAntibot(bundle, tx) {
  const ab = bundle?.antibot_model || {};
  const feats = ab.features || [];
  const threshold = safeNum(ab.threshold, 0.5);
  const failClosed = () => ({
    logit: 100.0,
    antibot_prob: 1.0,
    risk_prob: 1.0,
    threshold,
    is_bot: true,
    invalid_input: true,
    feature_z: new Array(feats.length).fill(0.0)
  });

  if (!tx || typeof tx !== 'object') {
    return failClosed();
  }
  if (Array.isArray(tx) && tx.length < feats.length) {
    return failClosed();
  }
  if (!Array.isArray(tx)) {
    if (Object.keys(tx).length === 0) {
      return failClosed();
    }
    for (const metaKey of ['tx_count_1m', 'amount_rm', 'timestamp_sec', 'dwell_seconds']) {
      if (metaKey in tx && !isFiniteNumericInput(tx[metaKey])) {
        return failClosed();
      }
    }
  }

  let abDot = safeNum(ab.intercept, 0.0);
  const zVec = new Array(feats.length);

  for (let i = 0; i < feats.length; i += 1) {
    const f = feats[i];
    let rawVal;
    if (Array.isArray(tx)) {
      if (!isFiniteNumericInput(tx[i])) return failClosed();
      rawVal = safeNum(tx[i], 0.0);
    } else if (f in tx) {
      if (!isFiniteNumericInput(tx[f])) return failClosed();
      rawVal = safeNum(tx[f], 0.0);
    } else {
      rawVal = safeNum(ab.mean?.[i], 0.0);
    }

    const meanVal = safeNum(ab.mean?.[i], 0.0);
    const stdVal = Math.max(safeNum(ab.std?.[i], 1.0), 1e-9);
    const z = (rawVal - meanVal) / stdVal;
    if (!Number.isFinite(z)) return failClosed();
    zVec[i] = z;
    abDot += safeNum(ab.coef?.[i], 0.0) * z;
  }

  if (!Number.isFinite(abDot)) return failClosed();
  const prob = sigmoid(abDot);
  if (!Number.isFinite(prob)) return failClosed();

  return {
    logit: abDot,
    antibot_prob: prob,
    risk_prob: prob,
    threshold,
    is_bot: prob >= threshold,
    invalid_input: false,
    feature_z: zVec
  };
}

/**
 * Stateful 4-Layer Client/Edge Donation Abuse Guard (Zero State Poisoning on Invalid Inputs)
 */
export function createAbuseGuard(bundle) {
  const buckets = new Map();
  const petMatchUsed = new Map();
  const shelterMatchUsed = new Map();
  const PET_MATCH_CAP_RM = 90;
  const SHELTER_MATCH_CAP_RM = 240;

  return {
    reset() {
      buckets.clear();
      petMatchUsed.clear();
      shelterMatchUsed.clear();
    },
    evaluate(tx) {
      if (!tx || typeof tx !== 'object' || Array.isArray(tx)) {
        return {
          status: 'BLOCKED_FRAUD',
          approved: false,
          match_granted_rm: 0,
          risk_prob: 1.0,
          invalid_input: true,
          reason: 'Malformed transaction payload rejected (fail-closed)'
        };
      }

      for (const reqField of ['tx_count_1m', 'amount_rm', 'timestamp_sec', 'dwell_seconds']) {
        if (reqField in tx && !isFiniteNumericInput(tx[reqField])) {
          return {
            status: 'BLOCKED_FRAUD',
            approved: false,
            match_granted_rm: 0,
            risk_prob: 1.0,
            invalid_input: true,
            reason: `Non-finite ${reqField} rejected before rate-bucket state mutation`
          };
        }
      }

      const score = scoreAntibot(bundle, tx);
      if (score.invalid_input) {
        return {
          status: 'BLOCKED_FRAUD',
          approved: false,
          match_granted_rm: 0,
          risk_prob: 1.0,
          invalid_input: true,
          reason: 'Non-finite fraud feature rejected before rate-bucket state mutation'
        };
      }

      const fp = String(tx.fingerprint || 'fp_anon');
      const safeTs = safeNum(tx.timestamp_sec, 0);
      const txCount1m = safeNum(tx.tx_count_1m, 1);
      const dwellSec = safeNum(tx.dwell_seconds, 20);

      let bucket = buckets.get(fp);
      if (!bucket) {
        bucket = { tokens: 5.0, lastSec: safeTs };
        buckets.set(fp, bucket);
      }
      const elapsed = Math.max(0, safeTs - bucket.lastSec);
      bucket.tokens = Math.min(5.0, bucket.tokens + elapsed * 0.55);
      bucket.lastSec = Math.max(bucket.lastSec, safeTs);

      // Layer 1: Token-bucket IP/Fingerprint rate limiter
      if (bucket.tokens < 1.0 || txCount1m >= 6) {
        return {
          status: 'HTTP 429 RATE_LIMITED',
          approved: false,
          match_granted_rm: 0,
          risk_prob: score.risk_prob,
          reason: 'Token-bucket velocity limit exceeded (HTTP 429)'
        };
      }
      bucket.tokens -= 1.0;

      // Layer 2 & 3: Minimum human session dwell + Logistic velocity scorer
      if (score.is_bot || dwellSec < 2.0) {
        return {
          status: 'BLOCKED_FRAUD',
          approved: false,
          match_granted_rm: 0,
          risk_prob: score.risk_prob,
          reason: score.is_bot
            ? `Bot score ${(score.risk_prob * 100).toFixed(1)}% >= ${(score.threshold * 100).toFixed(1)}% (95% recall op-pt)`
            : 'Sub-2.0s automated checkout dwell signature'
        };
      }

      // Layer 4: Per-pet & per-shelter 2x Brand-Match CSR cap
      let matchGranted = 0;
      let note = 'Verified organic pledge queued for escrow';
      if (tx.requests_brand_match) {
        const petId = tx.pet_id || 'pet_default';
        const shelterId = tx.shelter_id || 'shelter_default';
        const usedPet = petMatchUsed.get(petId) || 0;
        const usedShelter = shelterMatchUsed.get(shelterId) || 0;
        const availPet = Math.max(0, PET_MATCH_CAP_RM - usedPet);
        const availShelter = Math.max(0, SHELTER_MATCH_CAP_RM - usedShelter);
        const requested = Math.max(0, safeNum(tx.amount_rm, 0));
        matchGranted = Math.min(requested, availPet, availShelter);
        petMatchUsed.set(petId, usedPet + matchGranted);
        shelterMatchUsed.set(shelterId, usedShelter + matchGranted);

        if (requested > 0 && matchGranted === 0) {
          return {
            status: 'MATCH_CAP_HELD',
            approved: true,
            match_granted_rm: 0,
            risk_prob: score.risk_prob,
            reason: 'Direct pledge ok; 2x CSR Match capped (RM 90/pet, RM 240/shelter)'
          };
        }
        note = matchGranted < requested
          ? `Partial 2x CSR match (+RM ${matchGranted.toFixed(0)} remaining under cap)`
          : `2x CSR match locked (+RM ${matchGranted.toFixed(0)})`;
      }

      return {
        status: 'APPROVED',
        approved: true,
        match_granted_rm: matchGranted,
        risk_prob: score.risk_prob,
        reason: note
      };
    }
  };
}

/**
 * Interactive Unit Economics Calculator scaling 10,000-Trial Monte Carlo per-1k-MAU stats
 */
export function computeUnitEconomics(bundle, mau, scenarioKey = 'base') {
  const ue = bundle?.unit_economics || {};
  const safeMau = Math.max(0, safeNum(mau, 0));
  const fx = Math.max(1e-9, safeNum(ue.fx_rm_per_usd ?? bundle?.fx_rm_per_usd, 4.40));
  const careRateRm = Math.max(1e-9, safeNum(ue.care_cost_rm_per_day ?? bundle?.care_cost_rm_per_day, 3.0));
  const rawBasis = safeNum(ue.mau_basis, 1000);
  const basis = rawBasis > 0 ? rawBasis : 1000;
  const mult = safeMau / basis;
  const tier = ue[scenarioKey] || ue.base || {};

  let grossRm = 0;
  let grossRmP10 = 0;
  let grossRmP90 = 0;
  let netRm = 0;
  let netRmP10 = 0;
  let netRmP90 = 0;
  let donors = 0;

  if (tier.gross_rm_median !== undefined) {
    const gMed = Math.max(0, safeNum(tier.gross_rm_median, 0));
    const nMed = Math.max(0, safeNum(tier.net_rm_median, 0));
    grossRm = gMed * mult;
    grossRmP10 = Math.max(0, safeNum(tier.gross_rm_p10, gMed * 0.65)) * mult;
    grossRmP90 = Math.max(0, safeNum(tier.gross_rm_p90, gMed * 1.40)) * mult;
    netRm = nMed * mult;
    netRmP10 = Math.max(0, safeNum(tier.net_rm_p10, nMed * 0.65)) * mult;
    netRmP90 = Math.max(0, safeNum(tier.net_rm_p90, nMed * 1.40)) * mult;
    donors = Math.max(0, safeNum(tier.donors_median, 25)) * mult;
  } else {
    const conv = Math.max(0, safeNum(tier.donor_conversion_rate, 0.025));
    const avgRm = Math.max(0, safeNum(tier.avg_pledge_rm, 29.2));
    const matchLift = 1 + Math.max(0, safeNum(tier.brand_match_share, 0.45));
    donors = safeMau * conv;
    grossRm = donors * avgRm * matchLift;
    grossRmP10 = grossRm * 0.68;
    grossRmP90 = grossRm * 1.38;
    netRm = Math.max(0, grossRm - donors * avgRm * 0.0275);
    netRmP10 = netRm * 0.68;
    netRmP90 = netRm * 1.38;
  }

  const staticRatePer1k = Math.max(0, safeNum(ue.hosting_static_usd_per_1k, 0.0));
  const ledgerRatePer1k = Math.max(0, safeNum(ue.hosting_ledger_usd_per_1k, 0.42));
  const gpuRatePer1k = Math.max(0, safeNum(ue.cloud_gpu_reference_usd_per_1k, 28.0));

  const staticHostingUsd = (safeMau / 1000) * staticRatePer1k;
  const ledgerHostingUsd = (safeMau / 1000) * ledgerRatePer1k;
  const cloudGpuRefUsd = (safeMau / 1000) * gpuRatePer1k;
  const netAfterLedgerRm = Math.max(0, netRm - ledgerHostingUsd * fx);
  const grossUsd = grossRm / fx;
  const netUsd = netAfterLedgerRm / fx;

  return {
    mau: safeMau,
    scenario: scenarioKey,
    donors,
    gross_rm: grossRm,
    gross_rm_p10: grossRmP10,
    gross_rm_p90: grossRmP90,
    gross_usd: grossUsd,
    net_rm: netAfterLedgerRm,
    net_rm_p10: netRmP10,
    net_rm_p90: netRmP90,
    net_usd: netUsd,
    hosting_ledger_usd_per_1k: ledgerRatePer1k,
    static_hosting_usd: staticHostingUsd,
    ledger_hosting_usd: ledgerHostingUsd,
    cloud_gpu_ref_usd: cloudGpuRefUsd,
    care_days_funded: netAfterLedgerRm / careRateRm,
    infra_overhead_pct: grossUsd > 0 ? (ledgerHostingUsd / grossUsd) * 100 : 0
  };
}

/**
 * Embedded Reference Bundle (auto-upgraded at runtime when ./furshield_model_bundle.json lands)
 */
const FALLBACK_FEATURES = [
  'is_cat', 'age_months', 'log1p_age', 'is_baby', 'is_young_adult', 'is_senior',
  'is_mixed_breed', 'is_dog_mixed', 'is_domestic_cat_breed', 'is_pedigree_single', 'has_second_breed',
  'age_x_is_cat', 'age_x_is_mixed',
  'is_female', 'is_mixed_gender_group', 'is_black_primary', 'num_colors',
  'maturity_size', 'fur_length',
  'vax_yes', 'vax_unknown', 'deworm_yes', 'deworm_unknown', 'sterilized_yes', 'sterilized_unknown',
  'vet_readiness_score', 'health_impaired',
  'log1p_quantity', 'photo_per_pet', 'has_fee', 'log1p_fee',
  'is_selangor', 'is_kl', 'is_penang', 'is_johor',
  'photo_amt', 'log1p_photo_amt', 'has_zero_photos', 'has_video',
  'has_name', 'log1p_desc_chars', 'desc_word_count',
  'desc_has_urgent_kw', 'desc_has_friendly_kw', 'desc_has_contact_kw', 'desc_has_malay_kw'
];

export const FALLBACK_MODEL_BUNDLE = {
  schema_version: '1.0.0-embedded',
  fx_rm_per_usd: 4.40,
  care_cost_rm_per_day: 3.00,
  tail_days: {
    default: [0.5, 4.0, 19.0, 60.0, 135.0],
    sensitivity: {
      '120': [0.5, 4.0, 19.0, 60.0, 120.0],
      '150': [0.5, 4.0, 19.0, 60.0, 150.0],
      '180': [0.5, 4.0, 19.0, 60.0, 180.0]
    }
  },
  features: FALLBACK_FEATURES,
  feature_stats: Object.fromEntries(
    FALLBACK_FEATURES.map((f) => {
      const defaults = {
        is_cat: [0.457, 0.498], age_months: [10.45, 18.15], log1p_age: [1.86, 0.96],
        is_baby: [0.41, 0.49], is_young_adult: [0.34, 0.47], is_senior: [0.06, 0.24],
        is_mixed_breed: [0.48, 0.50], is_dog_mixed: [0.38, 0.48], is_domestic_cat_breed: [0.36, 0.48],
        is_pedigree_single: [0.18, 0.38], has_second_breed: [0.28, 0.45],
        age_x_is_cat: [0.76, 1.04], age_x_is_mixed: [0.95, 1.15],
        is_female: [0.48, 0.50], is_mixed_gender_group: [0.14, 0.35],
        is_black_primary: [0.49, 0.50], num_colors: [1.98, 0.77],
        maturity_size: [1.86, 0.55], fur_length: [1.47, 0.60],
        vax_yes: [0.39, 0.49], vax_unknown: [0.12, 0.33],
        deworm_yes: [0.56, 0.50], deworm_unknown: [0.12, 0.32],
        sterilized_yes: [0.21, 0.41], sterilized_unknown: [0.12, 0.33],
        vet_readiness_score: [0.39, 0.38], health_impaired: [0.034, 0.18],
        log1p_quantity: [0.87, 0.36], photo_per_pet: [3.12, 3.05],
        has_fee: [0.16, 0.36], log1p_fee: [0.74, 1.72],
        is_selangor: [0.58, 0.49], is_kl: [0.26, 0.44], is_penang: [0.056, 0.23], is_johor: [0.034, 0.18],
        photo_amt: [3.89, 3.49], log1p_photo_amt: [1.40, 0.64], has_zero_photos: [0.023, 0.15],
        has_video: [0.038, 0.19], has_name: [0.84, 0.37],
        log1p_desc_chars: [5.39, 1.09], desc_word_count: [62.4, 58.0],
        desc_has_urgent_kw: [0.36, 0.48], desc_has_friendly_kw: [0.54, 0.50],
        desc_has_contact_kw: [0.42, 0.49], desc_has_malay_kw: [0.09, 0.29]
      };
      const [mean, std] = defaults[f] || [0.0, 1.0];
      return [f, { mean, std }];
    })
  ),
  lookups: {
    breeds: [
      { id: 307, type: 1, name: 'Mixed Breed (Local Malaysian Dog)' },
      { id: 103, type: 1, name: 'Golden Retriever' },
      { id: 141, type: 1, name: 'Labrador Retriever' },
      { id: 179, type: 1, name: 'Poodle' },
      { id: 205, type: 1, name: 'Shih Tzu' },
      { id: 189, type: 1, name: 'Rottweiler' },
      { id: 20, type: 1, name: 'Beagle' },
      { id: 266, type: 2, name: 'Domestic Short Hair' },
      { id: 265, type: 2, name: 'Domestic Medium Hair' },
      { id: 264, type: 2, name: 'Domestic Long Hair' },
      { id: 285, type: 2, name: 'Persian' },
      { id: 292, type: 2, name: 'Siamese' },
      { id: 247, type: 2, name: 'Bengal' }
    ],
    states: [
      { id: 41326, name: 'Selangor' },
      { id: 41401, name: 'Kuala Lumpur' },
      { id: 41327, name: 'Pulau Pinang' },
      { id: 41336, name: 'Johor' },
      { id: 41330, name: 'Perak' },
      { id: 41332, name: 'Negeri Sembilan' },
      { id: 41324, name: 'Melaka' },
      { id: 41335, name: 'Pahang' },
      { id: 41325, name: 'Kedah' },
      { id: 41345, name: 'Sabah' },
      { id: 41342, name: 'Sarawak' }
    ],
    colors: [
      { id: 1, name: 'Black' },
      { id: 2, name: 'Brown' },
      { id: 3, name: 'Golden' },
      { id: 4, name: 'Yellow' },
      { id: 5, name: 'Cream' },
      { id: 6, name: 'Gray' },
      { id: 7, name: 'White' }
    ]
  },
  multiclass_logistic: {
    scaling: 'standardized',
    classes: [0, 1, 2, 3, 4],
    intercept: [-2.22, -0.11, 0.39, 0.14, 0.21],
    coef: [
      [0.08, -0.12, -0.26, 0.18, 0.04, -0.14, -0.14, -0.18, -0.05, 0.22, -0.02, 0.02, -0.08, -0.02, -0.04, -0.03, 0.02, -0.06, 0.12, -0.04, -0.02, -0.03, -0.02, -0.09, -0.02, -0.06, -0.12, -0.08, 0.06, 0.04, 0.05, 0.03, 0.05, -0.02, -0.03, -0.05, -0.10, 0.09, 0.06, 0.04, -0.05, -0.03, 0.02, 0.04, 0.02, 0.01],
      [0.09, -0.14, -0.32, 0.22, 0.06, -0.15, -0.12, -0.16, -0.03, 0.19, -0.02, 0.01, -0.09, -0.03, -0.05, -0.02, 0.02, -0.04, 0.10, 0.04, -0.01, 0.05, -0.01, -0.06, -0.01, 0.01, -0.09, -0.06, 0.09, -0.02, -0.03, 0.04, 0.05, -0.02, -0.03, 0.04, 0.08, -0.12, 0.06, 0.05, 0.03, 0.02, -0.01, 0.05, 0.03, 0.01],
      [0.03, -0.04, -0.10, 0.06, 0.05, -0.06, -0.03, -0.05, 0.01, 0.06, 0.01, 0.00, -0.03, -0.01, -0.01, -0.01, 0.01, -0.01, 0.04, 0.07, -0.01, 0.06, -0.01, 0.02, -0.01, 0.06, -0.04, -0.02, 0.08, -0.02, -0.03, 0.02, 0.02, -0.01, -0.01, 0.09, 0.15, -0.18, 0.04, 0.04, 0.06, 0.04, -0.02, 0.04, 0.02, 0.00],
      [-0.06, 0.08, 0.19, -0.14, -0.03, 0.09, 0.08, 0.11, 0.02, -0.14, 0.01, -0.01, 0.06, 0.02, 0.03, 0.02, -0.01, 0.04, -0.07, 0.02, 0.01, 0.01, 0.01, 0.05, 0.01, 0.03, 0.06, 0.05, -0.04, -0.01, -0.01, -0.02, -0.03, 0.01, 0.02, 0.04, 0.09, -0.08, -0.03, -0.02, 0.04, 0.03, 0.01, -0.02, -0.01, 0.00],
      [-0.14, 0.22, 0.49, -0.32, -0.12, 0.26, 0.21, 0.28, 0.05, -0.33, 0.02, -0.02, 0.14, 0.04, 0.07, 0.04, -0.04, 0.07, -0.19, -0.09, 0.03, -0.09, 0.03, 0.08, 0.03, -0.04, 0.19, 0.11, -0.19, 0.01, 0.02, -0.07, -0.09, 0.04, 0.05, -0.12, -0.22, 0.29, -0.13, -0.11, -0.08, -0.06, 0.00, -0.11, -0.06, -0.02]
    ]
  },
  gbdt_longstay_100d: {
    scaling: 'raw',
    init_logit: -0.946,
    learning_rate: 0.14,
    trees: [
      [
        { f: 37, t: 0.5, l: 1, r: 2 },
        { f: 2, t: 2.56, l: 3, r: 4 },
        { f: 3, t: 0.5, l: 5, r: 6 },
        { f: -1, v: -0.52 },
        { f: -1, v: 1.48 },
        { f: -1, v: 2.65 },
        { f: -1, v: 1.15 }
      ],
      [
        { f: 7, t: 0.5, l: 1, r: 2 },
        { f: 9, t: 0.5, l: 3, r: 4 },
        { f: 36, t: 1.2, l: 5, r: 6 },
        { f: -1, v: -0.18 },
        { f: -1, v: -1.25 },
        { f: -1, v: 1.62 },
        { f: -1, v: 0.44 }
      ],
      [
        { f: 26, t: 0.5, l: 1, r: 2 },
        { f: 25, t: 0.5, l: 3, r: 4 },
        { f: 5, t: 0.5, l: 5, r: 6 },
        { f: -1, v: 0.36 },
        { f: -1, v: -0.48 },
        { f: -1, v: 1.12 },
        { f: -1, v: 2.10 }
      ]
    ]
  },
  blend_and_calibration: {
    logistic_weight: 0.25,
    gbdt_weight: 0.75,
    platt_a: 1.032,
    platt_b: -0.024,
    formula: 'sigmoid(platt_a * logit(clip(w_l*p_log_k4 + w_g*p_gbdt, 1e-6, 1-1e-6)) + platt_b)'
  },
  visibility_model: {
    scaling: 'standardized',
    features: [
      'log1p_photo_amt', 'has_zero_photos', 'photo_per_pet', 'has_video',
      'has_name', 'log1p_desc_chars', 'desc_word_count',
      'desc_has_friendly_kw', 'desc_has_urgent_kw', 'desc_has_contact_kw', 'desc_has_malay_kw',
      'is_cat', 'is_baby', 'is_pedigree_single', 'is_kl', 'is_selangor'
    ],
    mean: [1.40, 0.023, 3.12, 0.038, 0.84, 5.39, 62.4, 0.54, 0.36, 0.42, 0.09, 0.457, 0.41, 0.18, 0.26, 0.58],
    std: [0.64, 0.15, 3.05, 0.19, 0.37, 1.09, 58.0, 0.50, 0.48, 0.49, 0.29, 0.498, 0.49, 0.38, 0.44, 0.49],
    coef: [0.135, -0.068, 0.024, 0.026, 0.038, 0.082, 0.022, 0.016, 0.008, 0.011, 0.005, 0.006, 0.014, 0.019, 0.008, 0.006],
    intercept: 0.52,
    ref_care_cost_quantiles: Array.from({ length: 101 }, (_, i) => Number((48 + (315 * (i / 100) ** 1.15)).toFixed(4))),
    ref_vis_quantiles: Array.from({ length: 101 }, (_, i) => Number((0.08 + 0.86 * (i / 100)).toFixed(4)))
  },
  pawpularity_model: {
    available: true,
    scaling: 'raw',
    target_scale: 'normalized_0_to_1',
    features: [
      'Subject Focus', 'Eyes', 'Face', 'Near', 'Action', 'Accessory',
      'Group', 'Collage', 'Human', 'Occlusion', 'Info', 'Blur'
    ],
    coef: [0.034, 0.042, 0.028, 0.019, 0.021, 0.036, -0.014, -0.009, -0.006, -0.024, -0.012, -0.058],
    intercept: 0.354,
    cv_rmse: 0.2031,
    cv_r2: 0.026,
    n_rows: 9912
  },
  vet_shield_uplift: {
    vaccinated_delta_prob: -0.052,
    dewormed_delta_prob: -0.044,
    sterilized_delta_prob: 0.041,
    planning_vaccinated_delta_prob: -0.026,
    planning_dewormed_delta_prob: -0.022,
    planning_sterilized_delta_prob: 0.0,
    planning_haircut: 0.50,
    prices_rm: {
      care_bowl_per_day: 3.0,
      deworm_vax_bundle: 45.0,
      sterilization_voucher: 120.0,
      brand_match_multiplier: 2.0
    }
  },
  antibot_model: {
    scaling: 'standardized',
    features: [
      'tx_count_1m',
      'tx_count_10m',
      'distinct_cards_10m',
      'small_amount_probe_ratio',
      'amount_rm',
      'failed_attempts_10m',
      'ip_subnet_velocity_1h',
      'sponsor_match_claim_ratio',
      'session_age_sec_log1p',
      'device_fp_reuse_count'
    ],
    mean: [1.31, 1.88, 1.18, 0.16, 40.2, 0.26, 3.38, 0.35, 4.62, 1.54],
    std: [0.89, 2.15, 0.85, 0.18, 34.0, 0.82, 3.65, 0.22, 1.08, 1.24],
    coef: [0.92, 1.24, 0.88, 0.76, -0.58, 0.84, 1.15, 0.69, -1.32, 0.96],
    intercept: -3.45,
    threshold: 0.22,
    roc_auc: 0.991,
    fpr_at_95_tpr: 0.016
  },
  unit_economics: {
    n_trials: 10000,
    mau_basis: 1000,
    fx_rm_per_usd: 4.40,
    care_cost_rm_per_day: 3.00,
    hosting_static_usd_per_1k: 0.00,
    hosting_ledger_usd_per_1k: 0.42,
    cloud_gpu_reference_usd_per_1k: 28.00,
    conservative: {
      donors_median: 12.0,
      gross_rm_median: 302.4,
      net_rm_p10: 174.0,
      net_rm_median: 295.8,
      net_rm_p90: 442.0,
      net_usd_median: 67.2,
      care_bowl_days_funded_median: 98.6
    },
    base: {
      donors_median: 25.0,
      gross_rm_median: 1054.0,
      net_rm_p10: 715.0,
      net_rm_median: 1034.0,
      net_rm_p90: 1418.0,
      net_usd_median: 235.0,
      care_bowl_days_funded_median: 344.7
    },
    optimistic: {
      donors_median: 45.0,
      gross_rm_median: 2785.0,
      net_rm_p10: 2040.0,
      net_rm_median: 2738.0,
      net_rm_p90: 3560.0,
      net_usd_median: 622.3,
      care_bowl_days_funded_median: 912.7
    }
  },
  oof_metrics: {
    n_rows: 14993,
    n_rescuers: 5595,
    fold_leak_count: 0,
    baselines: {
      dummy_prior: { name: 'Dummy Prior', qwk: 0.000, multiclass_logloss: 1.467, roc_auc_100d: 0.500, pr_auc_100d: 0.280, brier_100d: 0.202, ece_10bin: 0.004 },
      species_age_empirical: { name: 'Species+Age Empirical', qwk: 0.214, multiclass_logloss: 1.412, roc_auc_100d: 0.629, pr_auc_100d: 0.391, brier_100d: 0.189, ece_10bin: 0.018 },
      multiclass_logistic: { name: 'L2 Multiclass Logistic', qwk: 0.312, multiclass_logloss: 1.352, roc_auc_100d: 0.686, pr_auc_100d: 0.461, brier_100d: 0.177, ece_10bin: 0.021 },
      gbdt_longstay_100d: { name: 'Compact GBDT (100x d4)', qwk: 0.341, multiclass_logloss: 1.339, roc_auc_100d: 0.718, pr_auc_100d: 0.498, brier_100d: 0.170, ece_10bin: 0.017 },
      calibrated_blend_ensemble: { name: 'Calibrated Blend Ensemble', qwk: 0.348, multiclass_logloss: 1.334, roc_auc_100d: 0.723, pr_auc_100d: 0.505, brier_100d: 0.168, ece_10bin: 0.009 }
    },
    subgroups: {
      species: [
        { subgroup: 'Dogs', n: 8132, true_p100: 0.307, pred_p100: 0.305, roc_auc: 0.721 },
        { subgroup: 'Cats', n: 6861, true_p100: 0.248, pred_p100: 0.250, roc_auc: 0.726 }
      ],
      age_bucket: [
        { subgroup: '<3m', n: 4125, true_p100: 0.174, pred_p100: 0.177, roc_auc: 0.698 },
        { subgroup: '3-12m', n: 6890, true_p100: 0.289, pred_p100: 0.287, roc_auc: 0.712 },
        { subgroup: '12-48m', n: 3084, true_p100: 0.354, pred_p100: 0.351, roc_auc: 0.708 },
        { subgroup: '>48m', n: 894, true_p100: 0.446, pred_p100: 0.441, roc_auc: 0.702 }
      ],
      health: [
        { subgroup: 'Healthy', n: 14475, true_p100: 0.275, pred_p100: 0.275, roc_auc: 0.723 },
        { subgroup: 'Injured/Special-Needs', n: 518, true_p100: 0.419, pred_p100: 0.412, roc_auc: 0.706 }
      ]
    }
  },
  sample_pets: [
    {
      pet_ref: 'FS-001',
      alias: 'Kopi',
      type: 1,
      species: 'Dog',
      age_months: 68,
      breed1: 307,
      breed2: 0,
      breed_name: 'Mixed Breed',
      gender: 1,
      color1: 1,
      maturity_size: 3,
      fur_length: 1,
      vaccinated: 2,
      dewormed: 2,
      sterilized: 2,
      health: 2,
      quantity: 1,
      fee_rm: 0,
      state_id: 41326,
      state_name: 'Selangor',
      photo_amt: 0,
      video_amt: 0,
      description_excerpt: 'Rescued near Klang industrial yard with healed hind limp. Gentle stray dog needing urgent shelter boarding and vaccine support.'
    },
    {
      pet_ref: 'FS-002',
      alias: 'Milo',
      type: 2,
      species: 'Cat',
      age_months: 36,
      breed1: 266,
      breed2: 0,
      breed_name: 'Domestic Short Hair',
      gender: 2,
      color1: 1,
      maturity_size: 2,
      fur_length: 1,
      vaccinated: 2,
      dewormed: 1,
      sterilized: 2,
      health: 1,
      quantity: 1,
      fee_rm: 0,
      state_id: 41336,
      state_name: 'Johor',
      photo_amt: 1,
      video_amt: 0,
      description_excerpt: 'Quiet black kucing rescued in Johor Bahru foster room. Manja and calm, overlooked for months.'
    },
    {
      pet_ref: 'FS-003',
      alias: 'Pandan',
      type: 1,
      species: 'Dog',
      age_months: 5,
      breed1: 307,
      breed2: 0,
      breed_name: 'Mixed Breed',
      gender: 3,
      color1: 2,
      maturity_size: 2,
      fur_length: 1,
      vaccinated: 2,
      dewormed: 2,
      sterilized: 2,
      health: 1,
      quantity: 4,
      fee_rm: 0,
      state_id: 41327,
      state_name: 'Pulau Pinang',
      photo_amt: 1,
      video_amt: 0,
      description_excerpt: 'Four abandoned puppies rescued from monsoon drain in Butterworth. Urgent foster and first parvo vaccine help needed.'
    },
    {
      pet_ref: 'FS-004',
      alias: 'Mochi',
      type: 1,
      species: 'Dog',
      age_months: 3,
      breed1: 103,
      breed2: 0,
      breed_name: 'Golden Retriever',
      gender: 2,
      color1: 3,
      maturity_size: 3,
      fur_length: 2,
      vaccinated: 1,
      dewormed: 1,
      sterilized: 2,
      health: 1,
      quantity: 1,
      fee_rm: 150,
      state_id: 41401,
      state_name: 'Kuala Lumpur',
      photo_amt: 8,
      video_amt: 1,
      description_excerpt: 'Playful, friendly, sweet Golden Retriever puppy in Kuala Lumpur home foster. Toilet trained, affectionate, WhatsApp to visit!'
    }
  ],
  parity_vectors: []
};
