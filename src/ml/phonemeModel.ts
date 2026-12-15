import type { VisemePrediction } from './visemeClassifier';
import type { VisemeClassDef } from './visemeDefinitions';

export type PhonemeManner =
  | 'rest'
  | 'plosive'
  | 'nasal'
  | 'fricative'
  | 'affricate'
  | 'liquid'
  | 'glide'
  | 'vowel';

export interface PhonemeClassDef {
  id: string;
  visemeId: string;
  letter: string;
  ipa: string;
  manner: PhonemeManner;
  color: string;
}

export const PHONEME_CLASSES: PhonemeClassDef[] = [
  { id: 'sil', visemeId: 'SIL', letter: '', ipa: '∅', manner: 'rest', color: '#94A3B8' },
  { id: 'p', visemeId: 'PBM', letter: 'p', ipa: '/p/', manner: 'plosive', color: '#0284C7' },
  { id: 'b', visemeId: 'PBM', letter: 'b', ipa: '/b/', manner: 'plosive', color: '#0369A1' },
  { id: 'm', visemeId: 'PBM', letter: 'm', ipa: '/m/', manner: 'nasal', color: '#0EA5E9' },
  { id: 'f', visemeId: 'FV', letter: 'f', ipa: '/f/', manner: 'fricative', color: '#0891B2' },
  { id: 'v', visemeId: 'FV', letter: 'v', ipa: '/v/', manner: 'fricative', color: '#06B6D4' },
  { id: 'th', visemeId: 'TH', letter: 'th', ipa: '/θ/', manner: 'fricative', color: '#0D9488' },
  { id: 's', visemeId: 'SZ', letter: 's', ipa: '/s/', manner: 'fricative', color: '#2563EB' },
  { id: 'z', visemeId: 'SZ', letter: 'z', ipa: '/z/', manner: 'fricative', color: '#3B82F6' },
  { id: 't', visemeId: 'TDNL', letter: 't', ipa: '/t/', manner: 'plosive', color: '#4F46E5' },
  { id: 'd', visemeId: 'TDNL', letter: 'd', ipa: '/d/', manner: 'plosive', color: '#4338CA' },
  { id: 'n', visemeId: 'TDNL', letter: 'n', ipa: '/n/', manner: 'nasal', color: '#6366F1' },
  { id: 'l', visemeId: 'TDNL', letter: 'l', ipa: '/l/', manner: 'liquid', color: '#818CF8' },
  { id: 'sh', visemeId: 'SHCH', letter: 'sh', ipa: '/ʃ/', manner: 'fricative', color: '#7C3AED' },
  { id: 'ch', visemeId: 'SHCH', letter: 'ch', ipa: '/tʃ/', manner: 'affricate', color: '#8B5CF6' },
  { id: 'k', visemeId: 'KG', letter: 'k', ipa: '/k/', manner: 'plosive', color: '#6366F1' },
  { id: 'g', visemeId: 'KG', letter: 'g', ipa: '/g/', manner: 'plosive', color: '#4F46E5' },
  { id: 'w', visemeId: 'WR', letter: 'w', ipa: '/w/', manner: 'glide', color: '#0EA5E9' },
  { id: 'r', visemeId: 'WR', letter: 'r', ipa: '/ɹ/', manner: 'liquid', color: '#0284C7' },
  { id: 'h', visemeId: 'H', letter: 'h', ipa: '/h/', manner: 'fricative', color: '#64748B' },
  { id: 'oo', visemeId: 'OO', letter: 'oo', ipa: '/uː/', manner: 'vowel', color: '#0369A1' },
  { id: 'o', visemeId: 'OH', letter: 'o', ipa: '/oʊ/', manner: 'vowel', color: '#0284C7' },
  { id: 'a', visemeId: 'AA', letter: 'a', ipa: '/ɑː/', manner: 'vowel', color: '#D97706' },
  { id: 'ae', visemeId: 'AA', letter: 'a', ipa: '/æ/', manner: 'vowel', color: '#F59E0B' },
  { id: 'e', visemeId: 'EH', letter: 'e', ipa: '/ɛ/', manner: 'vowel', color: '#EA580C' },
  { id: 'uh', visemeId: 'EH', letter: 'u', ipa: '/ʌ/', manner: 'vowel', color: '#F97316' },
  { id: 'ee', visemeId: 'EE', letter: 'ee', ipa: '/iː/', manner: 'vowel', color: '#059669' },
  { id: 'i', visemeId: 'EE', letter: 'i', ipa: '/ɪ/', manner: 'vowel', color: '#10B981' },
];

export interface KinematicState {
  velAperture: number; // + opening, - closing (units/sec)
  velWidth: number; // + spreading, - rounding (units/sec)
  velPucker: number; // + puckering, - releasing (units/sec)
  holdMs: number;
  gestureType: 'Burst Release' | 'Closure' | 'Glide' | 'Sustained' | 'Rest';
}

export interface PhonemePrediction {
  phoneme: PhonemeClassDef;
  confidence: number;
  topPhonemes: Array<{ phoneme: PhonemeClassDef; probability: number }>;
  kinematics: KinematicState;
}

interface FrameSample {
  ts: number;
  aperture: number;
  width: number;
  pucker: number;
  jawOpen: number;
  aspectRatio: number;
  mouthStretch: number;
  mouthPress: number;
  visemeId: string;
}

/**
 * Dynamic Phoneme Model running alongside the static Viseme Classifier.
 * Resolves homophenes (p/b/m, t/d/n/l, f/v, sh/ch, w/r, a/ae, e/uh, ee/i)
 * using kinematic lip velocity, closure duration, and English phonotactic bigram priors.
 */
export class DynamicPhonemeModel {
  private history: FrameSample[] = [];
  private currentVisemeHoldStartMs = 0;
  private lastVisemeId = 'SIL';
  private lastSpeechPhoneme: PhonemeClassDef | null = null;
  private phonemeMap = new Map<string, PhonemeClassDef>();
  private customPhonemes: PhonemeClassDef[] = [];

  constructor(allVisemes: VisemeClassDef[]) {
    this.syncCustomVisemes(allVisemes);
  }

  syncCustomVisemes(allVisemes: VisemeClassDef[]) {
    this.phonemeMap.clear();
    for (const p of PHONEME_CLASSES) {
      this.phonemeMap.set(p.id, p);
    }
    this.customPhonemes = allVisemes
      .filter((v) => v.isCustom)
      .map((v) => ({
        id: `c_${v.id}`,
        visemeId: v.id,
        letter: v.primaryLetter,
        ipa: v.ipa,
        manner: v.category === 'vowel' ? 'vowel' : 'fricative',
        color: v.color,
      }));
    for (const cp of this.customPhonemes) {
      this.phonemeMap.set(cp.id, cp);
    }
  }

  reset() {
    this.history = [];
    this.currentVisemeHoldStartMs = 0;
    this.lastVisemeId = 'SIL';
    this.lastSpeechPhoneme = null;
  }

  setLastEmittedPhoneme(phonemeId: string) {
    const found = this.phonemeMap.get(phonemeId);
    if (found && found.manner !== 'rest') {
      this.lastSpeechPhoneme = found;
    }
  }

  predict(
    timestampMs: number,
    features: number[],
    visemePred: VisemePrediction
  ): PhonemePrediction {
    const aperture = features[0] ?? 0;
    const width = features[3] ?? 0.52;
    const aspectRatio = features[4] ?? 0;
    const jawOpen = features[13] ?? 0;
    const mouthPucker = features[16] ?? 0;
    const mouthStretch = Math.max(features[17] ?? 0, features[18] ?? 0);
    const mouthPress = features[19] ?? 0;

    if (visemePred.visemeId !== this.lastVisemeId) {
      this.lastVisemeId = visemePred.visemeId;
      this.currentVisemeHoldStartMs = timestampMs;
    }
    const holdMs = Math.max(0, timestampMs - this.currentVisemeHoldStartMs);

    this.history.push({
      ts: timestampMs,
      aperture,
      width,
      pucker: mouthPucker,
      jawOpen,
      aspectRatio,
      mouthStretch,
      mouthPress,
      visemeId: visemePred.visemeId,
    });
    if (this.history.length > 8) this.history.shift();

    // Compute smoothed finite-difference velocities over ~100ms window
    let velAperture = 0;
    let velWidth = 0;
    let velPucker = 0;

    if (this.history.length >= 2) {
      const oldest = this.history[Math.max(0, this.history.length - 4)];
      const latest = this.history[this.history.length - 1];
      const dtSec = Math.max(0.025, (latest.ts - oldest.ts) / 1000);
      velAperture = (latest.aperture - oldest.aperture) / dtSec;
      velWidth = (latest.width - oldest.width) / dtSec;
      velPucker = (latest.pucker - oldest.pucker) / dtSec;
    }

    let gestureType: KinematicState['gestureType'] = 'Sustained';
    if (visemePred.visemeId === 'SIL' && Math.abs(velAperture) < 0.08) {
      gestureType = 'Rest';
    } else if (velAperture > 0.28) {
      gestureType = 'Burst Release';
    } else if (velAperture < -0.25) {
      gestureType = 'Closure';
    } else if (Math.abs(velWidth) > 0.22 || Math.abs(velPucker) > 0.35) {
      gestureType = 'Glide';
    }

    const activePhonemes = [...PHONEME_CLASSES, ...this.customPhonemes];
    const scores: Array<{ phoneme: PhonemeClassDef; score: number }> = [];

    const prevManner = this.lastSpeechPhoneme?.manner ?? 'rest';
    const prevWasConsonant =
      prevManner !== 'rest' && prevManner !== 'vowel';
    const prevWasClosure =
      prevManner === 'plosive' || prevManner === 'nasal';

    for (const ph of activePhonemes) {
      const vProb = Math.max(visemePred.probabilities[ph.visemeId] ?? 0, 1e-4);
      let logScore = Math.log(vProb);

      // Phonotactic Coarticulation & Syllable Alternation Prior:
      // Speech naturally alternates consonants and vowels
      if (ph.manner === 'vowel' && prevWasConsonant) {
        logScore += 0.28;
      } else if (
        (ph.manner === 'plosive' || ph.manner === 'fricative' || ph.manner === 'nasal') &&
        prevManner === 'vowel'
      ) {
        logScore += 0.22;
      }

      // Dynamic Kinematic Disambiguation within each Homophene Viseme Group
      switch (ph.id) {
        case 'p':
          // Sharp bilabial release burst, strong press, short hold
          logScore += velAperture > 0.22 ? 0.85 : -0.2;
          logScore += mouthPress > 0.26 ? 0.35 : -0.1;
          logScore += holdMs < 130 ? 0.25 : -0.35;
          break;
        case 'b':
          // Moderate bilabial release into vowel, softer press
          logScore += velAperture > 0.10 ? 0.55 : 0.05;
          logScore += mouthPress >= 0.12 && mouthPress <= 0.32 ? 0.3 : 0;
          break;
        case 'm':
          // Sustained gentle bilabial nasal closure (not sharp burst)
          logScore += holdMs >= 115 ? 0.65 : -0.15;
          logScore += Math.abs(velAperture) < 0.18 ? 0.35 : -0.25;
          break;

        case 'f':
          logScore += velAperture > 0.08 || holdMs < 140 ? 0.35 : 0.05;
          break;
        case 'v':
          logScore += holdMs >= 130 ? 0.35 : -0.05;
          break;

        case 't':
          // Brief alveolar burst
          logScore += velAperture > 0.18 && holdMs < 120 ? 0.55 : 0.05;
          break;
        case 'd':
          logScore += velAperture > 0.08 ? 0.35 : 0.1;
          break;
        case 'n':
          logScore += Math.abs(velAperture) < 0.14 && holdMs > 90 ? 0.4 : 0;
          break;
        case 'l':
          logScore += holdMs > 100 && width > 0.49 ? 0.45 : -0.05;
          break;

        case 's':
          logScore += mouthStretch > 0.15 ? 0.3 : 0.1;
          break;
        case 'z':
          logScore += holdMs > 140 ? 0.2 : -0.1;
          break;

        case 'ch':
          logScore += prevWasClosure || velAperture > 0.2 ? 0.55 : -0.2;
          break;
        case 'sh':
          logScore += holdMs > 100 ? 0.45 : 0.1;
          break;

        case 'k':
          logScore += velAperture > 0.15 ? 0.35 : 0.05;
          break;
        case 'g':
          logScore += prevManner === 'vowel' ? 0.25 : 0.1;
          break;

        case 'w':
          // Glide: puckered lip rapidly opening/un-puckering into vowel
          logScore += velAperture > 0.10 || velPucker < -0.18 ? 0.55 : 0.1;
          break;
        case 'r':
          logScore += holdMs > 95 && Math.abs(velPucker) < 0.2 ? 0.45 : 0.05;
          break;

        case 'a':
          logScore += jawOpen > 0.28 && mouthStretch < 0.18 ? 0.4 : 0.1;
          break;
        case 'ae':
          logScore += mouthStretch >= 0.16 && jawOpen >= 0.20 ? 0.45 : -0.1;
          break;

        case 'e':
          logScore += mouthStretch >= 0.14 ? 0.35 : 0.1;
          break;
        case 'uh':
          logScore += mouthStretch < 0.14 && aspectRatio > 0.24 ? 0.35 : 0;
          break;

        case 'ee':
          logScore += mouthStretch > 0.24 || holdMs > 120 ? 0.4 : 0.1;
          break;
        case 'i':
          logScore += holdMs <= 120 && mouthStretch <= 0.26 ? 0.35 : 0;
          break;

        default:
          break;
      }

      scores.push({ phoneme: ph, score: logScore });
    }

    const maxScore = Math.max(...scores.map((s) => s.score));
    const exps = scores.map((s) => Math.exp(Math.max(-25, Math.min(25, s.score - maxScore))));
    const sum = exps.reduce((a, b) => a + b, 0) || 1;

    const ranked = scores
      .map((s, idx) => ({ phoneme: s.phoneme, probability: exps[idx] / sum }))
      .sort((a, b) => b.probability - a.probability);

    const top = ranked[0] ?? { phoneme: PHONEME_CLASSES[0], probability: 1 };

    return {
      phoneme: top.phoneme,
      confidence: top.probability,
      topPhonemes: ranked.slice(0, 4),
      kinematics: {
        velAperture,
        velWidth,
        velPucker,
        holdMs,
        gestureType,
      },
    };
  }
}
