import { BASE_VISEME_CLASSES, FEATURE_DIM, type VisemeClassDef } from './visemeDefinitions';

export type ModelMode = 'hybrid' | 'base' | 'custom';

export interface TrainingSample {
  id: string;
  visemeId: string;
  features: number[];
  thumbnail?: string;
  source: 'webcam' | 'upload' | 'video';
  createdAt: number;
}

export interface TrainedMLPModel {
  classOrder: string[];
  inputDim: number;
  hiddenDim: number;
  featureMean: number[];
  featureStd: number[];
  w1: number[][];
  b1: number[];
  w2: number[][];
  b2: number[];
  lossHistory: number[];
  accuracy: number;
  sampleCount: number;
  trainedAt: number;
}

export interface VisemePrediction {
  visemeId: string;
  viseme: VisemeClassDef;
  confidence: number;
  probabilities: Record<string, number>;
  topCandidates: Array<{ viseme: VisemeClassDef; probability: number }>;
}

/**
 * Adaptive rest-pose baseline for speaker-invariant lip geometry.
 * Automatically tracks resting width/jaw/aperture so different face proportions
 * and camera focal lengths classify vowels and consonants accurately.
 */
export class SpeakerBaselineTracker {
  restOuterWidth = 0.52;
  restInnerWidth = 0.44;
  restJawDrop = 1.08;
  calibratedSamples = 0;

  reset() {
    this.restOuterWidth = 0.52;
    this.restInnerWidth = 0.44;
    this.restJawDrop = 1.08;
    this.calibratedSamples = 0;
  }

  update(features: number[], forceCalibrate = false) {
    const innerHeight = features[0] ?? 0;
    const innerWidth = features[1] ?? 0.44;
    const outerWidth = features[3] ?? 0.52;
    const jawDrop = features[11] ?? 1.08;
    const jawOpen = features[13] ?? 0;
    const mouthPucker = features[16] ?? 0;
    const mouthSmile = features[18] ?? 0;

    // Only adapt baseline during relaxed/near-closed neutral posture (unless forced)
    const isNeutralRest =
      forceCalibrate ||
      (jawOpen < 0.08 && innerHeight < 0.03 && mouthPucker < 0.14 && mouthSmile < 0.18);

    if (!isNeutralRest) return;

    const rate = forceCalibrate ? 0.5 : this.calibratedSamples < 15 ? 0.25 : 0.04;
    this.restOuterWidth = (1 - rate) * this.restOuterWidth + rate * outerWidth;
    this.restInnerWidth = (1 - rate) * this.restInnerWidth + rate * innerWidth;
    this.restJawDrop = (1 - rate) * this.restJawDrop + rate * jawDrop;
    this.calibratedSamples += 1;
  }

  getRelativeFeatures(features: number[]) {
    const innerHeight = features[0] ?? 0;
    const outerWidth = Math.max(features[3] ?? 0.5, 0.2);
    const widthRatio = outerWidth / Math.max(this.restOuterWidth, 0.25);
    const apertureByWidth = innerHeight / outerWidth;
    const jawDelta = (features[11] ?? 1.08) - this.restJawDrop;
    return { widthRatio, apertureByWidth, jawDelta };
  }
}

function softmax(logits: number[]): number[] {
  const safe = logits.map((v) => (Number.isFinite(v) ? v : -10));
  const maxLogit = Math.max(...safe);
  const exps = safe.map((l) => Math.exp(Math.max(-25, Math.min(25, l - maxLogit))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

/**
 * Natural conversational-scale articulatory viseme scoring.
 * Uses speaker-normalized geometry + MediaPipe's 52 ARKit blendshapes so
 * vowels (AA, EH, EE, OH, OO) and consonants (PBM, FV, TH, SZ, TDNL, SHCH, KG, WR, H)
 * separate cleanly during normal speech without requiring exaggerated faces.
 */
export function scoreCanonicalVisemes(
  features: number[],
  baseline?: SpeakerBaselineTracker
): Record<string, number> {
  const innerHeight = features[0] ?? 0;
  const aspectRatio = features[4] ?? 0;
  const roundness = features[7] ?? 0;
  const cornerLift = features[10] ?? 0;
  const protrusionZ = features[12] ?? 0;

  const jawOpen = features[13] ?? 0;
  const mouthClose = features[14] ?? 0;
  const mouthFunnel = features[15] ?? 0;
  const mouthPucker = features[16] ?? 0;
  const mouthStretch = features[17] ?? 0;
  const mouthSmile = features[18] ?? 0;
  const mouthPress = features[19] ?? 0;
  const mouthRollLower = features[20] ?? 0;
  const mouthRollUpper = features[21] ?? 0;
  const mouthUpperUp = features[22] ?? 0;
  const mouthLowerDown = features[23] ?? 0;

  const rel = baseline
    ? baseline.getRelativeFeatures(features)
    : {
        widthRatio: (features[3] ?? 0.52) / 0.52,
        apertureByWidth: innerHeight / Math.max(features[3] ?? 0.52, 0.25),
        jawDelta: (features[11] ?? 1.08) - 1.08,
      };

  const spread = Math.max(mouthStretch, mouthSmile) + Math.max(0, rel.widthRatio - 1.0) * 1.4;
  const openScore = Math.max(jawOpen, rel.apertureByWidth * 1.65);

  const g = (val: number, target: number, sigma: number) => {
    const d = (val - target) / sigma;
    return -(d * d);
  };

  // Log-likelihood scores across natural conversational ranges
  const logits: Record<string, number> = {
    SIL:
      1.6 +
      g(innerHeight, 0.008, 0.018) * 2.2 +
      g(jawOpen, 0.015, 0.045) * 2.0 +
      g(mouthPress, 0.02, 0.09) * 1.6 +
      g(mouthClose, 0.03, 0.10) * 1.0 +
      g(mouthPucker, 0.03, 0.10) * 1.4 +
      g(mouthRollLower, 0.02, 0.09) * 1.4 +
      g(spread, 0.05, 0.14) * 1.2,

    PBM:
      1.35 +
      g(innerHeight, 0.006, 0.016) * 2.4 +
      g(jawOpen, 0.02, 0.05) * 1.6 +
      g(mouthPress, 0.26, 0.14) * 2.2 +
      g(mouthClose, 0.22, 0.14) * 1.8 +
      (mouthRollUpper + mouthRollLower > 0.15 ? 0.55 : -0.25) -
      (mouthPress < 0.07 && mouthClose < 0.07 ? 1.8 : 0),

    FV:
      1.05 +
      g(innerHeight, 0.035, 0.035) * 1.4 +
      g(mouthRollLower, 0.28, 0.13) * 2.6 +
      g(mouthUpperUp, 0.18, 0.12) * 1.6 +
      g(jawOpen, 0.08, 0.07) * 1.2 +
      g(mouthPucker, 0.04, 0.10) * 1.2 -
      (mouthRollLower < 0.09 ? 1.6 : 0),

    TH:
      0.55 +
      g(innerHeight, 0.052, 0.028) * 1.8 +
      g(jawOpen, 0.11, 0.06) * 1.6 +
      g(aspectRatio, 0.14, 0.08) * 1.4 +
      g(mouthPucker, 0.04, 0.09) * 1.2 +
      g(spread, 0.10, 0.12) * 1.0 +
      g(mouthRollLower, 0.05, 0.08) * 1.0,

    SZ:
      1.15 +
      g(innerHeight, 0.040, 0.026) * 1.8 +
      g(jawOpen, 0.08, 0.055) * 1.6 +
      g(aspectRatio, 0.10, 0.065) * 1.8 +
      g(spread, 0.22, 0.13) * 1.6 +
      g(mouthUpperUp + mouthLowerDown, 0.24, 0.15) * 1.2 +
      g(mouthPucker, 0.03, 0.08) * 1.4,

    TDNL:
      1.25 +
      g(innerHeight, 0.075, 0.035) * 1.8 +
      g(jawOpen, 0.14, 0.07) * 1.8 +
      g(rel.widthRatio, 1.0, 0.09) * 1.4 +
      g(aspectRatio, 0.20, 0.09) * 1.4 +
      g(mouthPucker, 0.05, 0.10) * 1.4 +
      g(mouthFunnel, 0.06, 0.10) * 1.2 +
      g(spread, 0.10, 0.13) * 1.1,

    SHCH:
      1.15 +
      g(innerHeight, 0.085, 0.045) * 1.3 +
      g(jawOpen, 0.16, 0.08) * 1.2 +
      g(mouthFunnel, 0.30, 0.14) * 2.5 +
      g(mouthPucker, 0.16, 0.12) * 1.2 +
      g(roundness, 0.58, 0.20) * 1.2 +
      (mouthFunnel < 0.12 ? -1.4 : 0),

    KG:
      1.0 +
      g(innerHeight, 0.11, 0.04) * 1.6 +
      g(jawOpen, 0.21, 0.08) * 1.7 +
      g(rel.widthRatio, 0.99, 0.09) * 1.2 +
      g(mouthFunnel, 0.07, 0.10) * 1.2 +
      g(mouthPucker, 0.04, 0.10) * 1.2 +
      g(spread, 0.09, 0.13) * 1.0,

    WR:
      1.05 +
      g(innerHeight, 0.055, 0.035) * 1.5 +
      g(rel.widthRatio, 0.85, 0.09) * 1.8 +
      g(mouthPucker, 0.34, 0.14) * 2.2 +
      g(roundness, 0.72, 0.18) * 1.4 +
      g(protrusionZ, 0.09, 0.06) * 1.0 -
      (mouthPucker < 0.15 && rel.widthRatio > 0.96 ? 1.5 : 0),

    OO:
      1.15 +
      g(innerHeight, 0.075, 0.04) * 1.4 +
      g(rel.widthRatio, 0.82, 0.09) * 1.8 +
      g(mouthPucker, 0.48, 0.16) * 2.4 +
      g(mouthFunnel, 0.24, 0.14) * 1.3 +
      g(roundness, 0.78, 0.18) * 1.5 -
      (mouthPucker < 0.18 ? 1.7 : 0),

    OH:
      1.20 +
      g(innerHeight, 0.14, 0.05) * 1.6 +
      g(jawOpen, 0.26, 0.09) * 1.5 +
      g(mouthFunnel, 0.36, 0.15) * 2.2 +
      g(mouthPucker, 0.22, 0.14) * 1.3 +
      g(aspectRatio, 0.42, 0.14) * 1.4 +
      g(roundness, 0.72, 0.18) * 1.3 -
      (mouthFunnel < 0.14 && mouthPucker < 0.12 ? 1.4 : 0),

    AA:
      1.35 +
      g(innerHeight, 0.19, 0.065) * 2.0 +
      g(openScore, 0.36, 0.11) * 2.4 +
      g(aspectRatio, 0.42, 0.14) * 1.4 +
      g(mouthPucker, 0.04, 0.10) * 1.5 +
      g(mouthFunnel, 0.08, 0.11) * 1.2 +
      (jawOpen < 0.15 && innerHeight < 0.11 ? -1.8 : 0),

    EH:
      1.30 +
      g(innerHeight, 0.12, 0.045) * 1.8 +
      g(jawOpen, 0.23, 0.08) * 1.9 +
      g(rel.widthRatio, 1.03, 0.09) * 1.4 +
      g(aspectRatio, 0.28, 0.11) * 1.4 +
      g(mouthPucker, 0.04, 0.10) * 1.5 +
      g(mouthFunnel, 0.07, 0.10) * 1.3,

    EE:
      1.30 +
      g(innerHeight, 0.065, 0.035) * 1.5 +
      g(rel.widthRatio, 1.12, 0.09) * 2.0 +
      g(spread, 0.36, 0.16) * 2.3 +
      g(cornerLift, 0.035, 0.04) * 1.2 +
      g(aspectRatio, 0.14, 0.07) * 1.5 +
      g(mouthPucker, 0.02, 0.08) * 1.5 -
      (spread < 0.14 && rel.widthRatio < 1.03 ? 1.4 : 0),

    H:
      0.75 +
      g(innerHeight, 0.095, 0.04) * 1.5 +
      g(jawOpen, 0.17, 0.07) * 1.5 +
      g(mouthPress, 0.02, 0.08) * 1.2 +
      g(mouthPucker, 0.05, 0.10) * 1.2,
  };

  const keys = Object.keys(logits);
  const probs = softmax(keys.map((k) => logits[k]));
  const out: Record<string, number> = {};
  keys.forEach((k, i) => {
    out[k] = probs[i];
  });
  return out;
}

export function predictWithMLP(
  model: TrainedMLPModel,
  features: number[]
): Record<string, number> {
  const x = new Array<number>(model.inputDim);
  for (let i = 0; i < model.inputDim; i++) {
    const std = Math.max(model.featureStd[i] || 1, 1e-3);
    x[i] = ((features[i] ?? 0) - (model.featureMean[i] || 0)) / std;
  }

  const h = new Array<number>(model.hiddenDim);
  for (let j = 0; j < model.hiddenDim; j++) {
    let sum = model.b1[j];
    const row = model.w1[j];
    for (let i = 0; i < model.inputDim; i++) {
      sum += row[i] * x[i];
    }
    h[j] = sum > 0 ? sum : 0;
  }

  const logits = new Array<number>(model.classOrder.length);
  for (let k = 0; k < model.classOrder.length; k++) {
    let sum = model.b2[k];
    const row = model.w2[k];
    for (let j = 0; j < model.hiddenDim; j++) {
      sum += row[j] * h[j];
    }
    logits[k] = sum;
  }

  const probs = softmax(logits);
  const result: Record<string, number> = {};
  model.classOrder.forEach((clsId, idx) => {
    result[clsId] = probs[idx];
  });
  return result;
}

export function trainVisemeMLP(
  samples: TrainingSample[],
  options: { epochs?: number; learningRate?: number; hiddenDim?: number } = {}
): TrainedMLPModel {
  const epochs = options.epochs ?? 140;
  const lr = options.learningRate ?? 0.045;
  const hiddenDim = options.hiddenDim ?? 32;
  const l2 = 0.0015;

  const classSet = new Set<string>();
  for (const s of samples) classSet.add(s.visemeId);
  const classOrder = Array.from(classSet);
  const numClasses = classOrder.length;

  if (numClasses < 2 || samples.length < 2) {
    throw new Error('Add mouth-shape samples for at least 2 different sounds before training.');
  }

  const classToIdx = new Map<string, number>();
  classOrder.forEach((id, i) => classToIdx.set(id, i));

  const n = samples.length;
  const featureMean = new Array<number>(FEATURE_DIM).fill(0);
  const featureStd = new Array<number>(FEATURE_DIM).fill(0);

  for (const s of samples) {
    for (let i = 0; i < FEATURE_DIM; i++) {
      featureMean[i] += s.features[i] ?? 0;
    }
  }
  for (let i = 0; i < FEATURE_DIM; i++) featureMean[i] /= n;

  for (const s of samples) {
    for (let i = 0; i < FEATURE_DIM; i++) {
      const d = (s.features[i] ?? 0) - featureMean[i];
      featureStd[i] += d * d;
    }
  }
  for (let i = 0; i < FEATURE_DIM; i++) {
    featureStd[i] = Math.max(Math.sqrt(featureStd[i] / n), 0.02);
  }

  const X: number[][] = samples.map((s) =>
    s.features.map((v, i) => (v - featureMean[i]) / featureStd[i])
  );
  const Y: number[] = samples.map((s) => classToIdx.get(s.visemeId)!);

  let seed = 4219;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296 - 0.5;
  };

  const scale1 = Math.sqrt(2 / FEATURE_DIM);
  const scale2 = Math.sqrt(2 / hiddenDim);

  const w1 = Array.from({ length: hiddenDim }, () =>
    Array.from({ length: FEATURE_DIM }, () => rand() * 2 * scale1)
  );
  const b1 = new Array<number>(hiddenDim).fill(0);
  const w2 = Array.from({ length: numClasses }, () =>
    Array.from({ length: hiddenDim }, () => rand() * 2 * scale2)
  );
  const b2 = new Array<number>(numClasses).fill(0);

  const vw1 = Array.from({ length: hiddenDim }, () => new Array<number>(FEATURE_DIM).fill(0));
  const vb1 = new Array<number>(hiddenDim).fill(0);
  const vw2 = Array.from({ length: numClasses }, () => new Array<number>(hiddenDim).fill(0));
  const vb2 = new Array<number>(numClasses).fill(0);
  const momentum = 0.85;
  const lossHistory: number[] = [];

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gw1 = Array.from({ length: hiddenDim }, () => new Array<number>(FEATURE_DIM).fill(0));
    const gb1 = new Array<number>(hiddenDim).fill(0);
    const gw2 = Array.from({ length: numClasses }, () => new Array<number>(hiddenDim).fill(0));
    const gb2 = new Array<number>(numClasses).fill(0);
    let totalLoss = 0;

    for (let idx = 0; idx < n; idx++) {
      const x = X[idx];
      const yTrue = Y[idx];

      const h = new Array<number>(hiddenDim);
      for (let j = 0; j < hiddenDim; j++) {
        let sum = b1[j];
        const row = w1[j];
        for (let i = 0; i < FEATURE_DIM; i++) sum += row[i] * x[i];
        h[j] = sum > 0 ? sum : 0;
      }

      const logits = new Array<number>(numClasses);
      for (let k = 0; k < numClasses; k++) {
        let sum = b2[k];
        const row = w2[k];
        for (let j = 0; j < hiddenDim; j++) sum += row[j] * h[j];
        logits[k] = sum;
      }

      const probs = softmax(logits);
      totalLoss -= Math.log(Math.max(probs[yTrue], 1e-7));

      const dLogits = probs.slice();
      dLogits[yTrue] -= 1;

      const dh = new Array<number>(hiddenDim).fill(0);
      for (let k = 0; k < numClasses; k++) {
        const dl = dLogits[k];
        gb2[k] += dl;
        const w2Row = w2[k];
        const gw2Row = gw2[k];
        for (let j = 0; j < hiddenDim; j++) {
          gw2Row[j] += dl * h[j];
          dh[j] += dl * w2Row[j];
        }
      }

      for (let j = 0; j < hiddenDim; j++) {
        if (h[j] <= 0) continue;
        const dz = dh[j];
        gb1[j] += dz;
        const gw1Row = gw1[j];
        for (let i = 0; i < FEATURE_DIM; i++) gw1Row[i] += dz * x[i];
      }
    }

    const invN = 1 / n;
    for (let k = 0; k < numClasses; k++) {
      vb2[k] = momentum * vb2[k] - lr * (gb2[k] * invN);
      b2[k] += vb2[k];
      for (let j = 0; j < hiddenDim; j++) {
        const grad = gw2[k][j] * invN + l2 * w2[k][j];
        vw2[k][j] = momentum * vw2[k][j] - lr * grad;
        w2[k][j] += vw2[k][j];
      }
    }

    for (let j = 0; j < hiddenDim; j++) {
      vb1[j] = momentum * vb1[j] - lr * (gb1[j] * invN);
      b1[j] += vb1[j];
      for (let i = 0; i < FEATURE_DIM; i++) {
        const grad = gw1[j][i] * invN + l2 * w1[j][i];
        vw1[j][i] = momentum * vw1[j][i] - lr * grad;
        w1[j][i] += vw1[j][i];
      }
    }

    lossHistory.push(Number((totalLoss * invN).toFixed(4)));
  }

  let correct = 0;
  for (let idx = 0; idx < n; idx++) {
    const probs = predictWithMLP(
      {
        classOrder,
        inputDim: FEATURE_DIM,
        hiddenDim,
        featureMean,
        featureStd,
        w1,
        b1,
        w2,
        b2,
        lossHistory,
        accuracy: 0,
        sampleCount: n,
        trainedAt: Date.now(),
      },
      samples[idx].features
    );
    let bestId = classOrder[0];
    let bestP = -1;
    for (const cid of classOrder) {
      if ((probs[cid] ?? 0) > bestP) {
        bestP = probs[cid] ?? 0;
        bestId = cid;
      }
    }
    if (bestId === samples[idx].visemeId) correct++;
  }

  return {
    classOrder,
    inputDim: FEATURE_DIM,
    hiddenDim,
    featureMean,
    featureStd,
    w1,
    b1,
    w2,
    b2,
    lossHistory,
    accuracy: correct / n,
    sampleCount: n,
    trainedAt: Date.now(),
  };
}

export function classifyMouthFrame(
  features: number[],
  allClasses: VisemeClassDef[],
  mode: ModelMode,
  customModel: TrainedMLPModel | null,
  baseline?: SpeakerBaselineTracker
): VisemePrediction {
  const classMap = new Map<string, VisemeClassDef>();
  for (const c of allClasses) classMap.set(c.id, c);

  if (baseline) {
    baseline.update(features, false);
  }

  const baseProbs = scoreCanonicalVisemes(features, baseline);
  const hasCustom = customModel !== null && customModel.classOrder.length >= 2;
  const customProbs = hasCustom ? predictWithMLP(customModel!, features) : null;

  const combined: Record<string, number> = {};
  let sum = 0;

  for (const cls of allClasses) {
    const bp = baseProbs[cls.id] ?? 0;
    const cp = customProbs?.[cls.id];

    let p = 0;
    if (mode === 'custom' && customProbs) {
      p = cp ?? 0;
    } else if (mode === 'hybrid' && customProbs) {
      if (cp !== undefined) {
        p = cls.isCustom ? cp : 0.35 * bp + 0.65 * cp;
      } else {
        p = bp * 0.6;
      }
    } else {
      p = bp;
    }
    combined[cls.id] = Number.isFinite(p) ? p : 0;
    sum += combined[cls.id];
  }

  if (sum > 0) {
    for (const k of Object.keys(combined)) {
      combined[k] /= sum;
    }
  } else {
    combined['SIL'] = 1;
  }

  const sorted = Object.entries(combined)
    .filter(([id]) => classMap.has(id))
    .sort((a, b) => b[1] - a[1]);

  const topId = sorted[0]?.[0] ?? 'SIL';
  const topConf = sorted[0]?.[1] ?? 0;

  return {
    visemeId: topId,
    viseme: classMap.get(topId) ?? BASE_VISEME_CLASSES[0],
    confidence: topConf,
    probabilities: combined,
    topCandidates: sorted.slice(0, 4).map(([id, prob]) => ({
      viseme: classMap.get(id) ?? BASE_VISEME_CLASSES[0],
      probability: prob,
    })),
  };
}
