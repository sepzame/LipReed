import type { VisemeClassDef } from './visemeDefinitions';
import type { VisemePrediction } from './visemeClassifier';
import type { PhonemeClassDef, PhonemePrediction } from './phonemeModel';

export interface DecodedToken {
  id: string;
  visemeId: string;
  phonemeId: string;
  letter: string;
  alternates: string[];
  ipa: string;
  phonetic: string;
  startMs: number;
  endMs: number;
  confidence: number;
  wordGroup: number;
  color: string;
  topCandidates: Array<{ id: string; letter: string; probability: number }>;
}

export interface DecoderSnapshot {
  tokens: DecodedToken[];
  plainLettersText: string;
  phoneticsText: string;
  smoothedProbs: Record<string, number>;
  currentViseme: VisemeClassDef | null;
  currentPhoneme: PhonemeClassDef | null;
  currentConfidence: number;
}

/**
 * Dual-model temporal lip-reading decoder.
 * Fuses Viseme Classifier probabilities with Dynamic Phoneme Model outputs
 * to emit raw, uncorrected plain English letters and closest IPA phonetics.
 */
export class TemporalLipDecoder {
  private smoothedProbs: Record<string, number> = {};
  private activeVisemeId = 'SIL';
  private activeStartMs = 0;
  private activeConfSum = 0;
  private activeFrameCount = 0;
  private activePhonemeVotes = new Map<string, number>();
  private lastTimestampMs = 0;

  private candidateId = 'SIL';
  private candidateStreakMs = 0;
  private candidateStartMs = 0;

  private silenceDurationMs = 0;
  private wordGroup = 0;
  private hasEmittedInWord = false;
  private tokens: DecodedToken[] = [];
  private tokenCounter = 0;

  private classLookup = new Map<string, VisemeClassDef>();
  private phonemeLookup = new Map<string, PhonemeClassDef>();

  constructor(classes: VisemeClassDef[]) {
    this.updateClasses(classes);
  }

  updateClasses(classes: VisemeClassDef[]) {
    this.classLookup.clear();
    for (const c of classes) this.classLookup.set(c.id, c);
  }

  reset() {
    this.smoothedProbs = {};
    this.activeVisemeId = 'SIL';
    this.activeStartMs = 0;
    this.activeConfSum = 0;
    this.activeFrameCount = 0;
    this.activePhonemeVotes.clear();
    this.lastTimestampMs = 0;
    this.candidateId = 'SIL';
    this.candidateStreakMs = 0;
    this.candidateStartMs = 0;
    this.silenceDurationMs = 0;
    this.wordGroup = 0;
    this.hasEmittedInWord = false;
    this.tokens = [];
    this.tokenCounter = 0;
  }

  pushFrame(
    timestampMs: number,
    prediction: VisemePrediction,
    phonemePred?: PhonemePrediction,
    sensitivity = 0.55
  ): DecoderSnapshot {
    const dt =
      this.lastTimestampMs > 0
        ? Math.max(8, Math.min(120, timestampMs - this.lastTimestampMs))
        : 33;
    this.lastTimestampMs = timestampMs;

    if (phonemePred) {
      this.phonemeLookup.set(phonemePred.phoneme.id, phonemePred.phoneme);
      for (const tp of phonemePred.topPhonemes) {
        this.phonemeLookup.set(tp.phoneme.id, tp.phoneme);
      }
    }

    const alpha = 0.42 + sensitivity * 0.30;
    const nextSmoothed: Record<string, number> = {};
    const keys = new Set([
      ...Object.keys(this.smoothedProbs),
      ...Object.keys(prediction.probabilities),
    ]);

    for (const k of keys) {
      const prev = this.smoothedProbs[k] ?? 0;
      const curr = prediction.probabilities[k] ?? 0;
      nextSmoothed[k] = prev === 0 ? curr : alpha * curr + (1 - alpha) * prev;
    }
    this.smoothedProbs = nextSmoothed;

    let bestId = 'SIL';
    let bestProb = -1;
    const ranked: Array<{ id: string; prob: number }> = [];
    for (const [id, prob] of Object.entries(nextSmoothed)) {
      ranked.push({ id, prob });
      if (prob > bestProb) {
        bestProb = prob;
        bestId = id;
      }
    }
    ranked.sort((a, b) => b.prob - a.prob);

    const isShortConsonant =
      bestId === 'PBM' || bestId === 'FV' || bestId === 'TDNL' || bestId === 'KG';
    const minTransitionMs = isShortConsonant
      ? Math.max(38, 82 - sensitivity * 40)
      : Math.max(55, 115 - sensitivity * 50);

    const minConfidenceGate = 0.13;

    if (bestId !== this.activeVisemeId && bestProb >= minConfidenceGate) {
      if (bestId === this.candidateId) {
        this.candidateStreakMs += dt;
      } else {
        this.candidateId = bestId;
        this.candidateStreakMs = dt;
        this.candidateStartMs = timestampMs;
      }

      if (this.candidateStreakMs >= minTransitionMs) {
        this.finalizeActiveSegment(this.candidateStartMs, ranked);

        this.activeVisemeId = bestId;
        this.activeStartMs = this.candidateStartMs;
        this.activeConfSum = bestProb;
        this.activeFrameCount = 1;
        this.activePhonemeVotes.clear();
        this.candidateStreakMs = 0;

        if (bestId !== 'SIL') {
          this.silenceDurationMs = 0;
        }
      }
    } else {
      this.candidateId = this.activeVisemeId;
      this.candidateStreakMs = 0;
      this.activeConfSum += bestProb;
      this.activeFrameCount += 1;
    }

    // Accumulate dynamic phoneme votes belonging to the active viseme (or top phoneme)
    if (phonemePred && this.activeVisemeId !== 'SIL') {
      for (const tp of phonemePred.topPhonemes) {
        if (tp.phoneme.visemeId === this.activeVisemeId) {
          this.activePhonemeVotes.set(
            tp.phoneme.id,
            (this.activePhonemeVotes.get(tp.phoneme.id) ?? 0) + tp.probability
          );
        }
      }
    }

    if (this.activeVisemeId === 'SIL') {
      this.silenceDurationMs += dt;
      if (this.silenceDurationMs >= 360 && this.hasEmittedInWord) {
        this.wordGroup += 1;
        this.hasEmittedInWord = false;
      }
    } else {
      const activeDur = timestampMs - this.activeStartMs;
      if (activeDur > 1100) {
        this.finalizeActiveSegment(timestampMs, ranked);
        this.activeStartMs = timestampMs;
        this.activeConfSum = bestProb;
        this.activeFrameCount = 1;
        this.activePhonemeVotes.clear();
      }
    }

    return this.getSnapshot(bestId, phonemePred?.phoneme ?? null, bestProb);
  }

  flush(endMs: number): DecoderSnapshot {
    if (this.activeVisemeId !== 'SIL') {
      const ranked = Object.entries(this.smoothedProbs)
        .map(([id, prob]) => ({ id, prob }))
        .sort((a, b) => b.prob - a.prob);
      this.finalizeActiveSegment(endMs, ranked);
      this.activeVisemeId = 'SIL';
    }
    return this.getSnapshot(this.activeVisemeId, null, 0);
  }

  private finalizeActiveSegment(
    endMs: number,
    ranked: Array<{ id: string; prob: number }>
  ): string | null {
    if (this.activeVisemeId === 'SIL') return null;
    const def = this.classLookup.get(this.activeVisemeId);
    if (!def || !def.primaryLetter) return null;

    const avgConf =
      this.activeFrameCount > 0 ? this.activeConfSum / this.activeFrameCount : 0;
    const duration = endMs - this.activeStartMs;

    if (duration < 32 && avgConf < 0.30) return null;

    // Pick winning dynamic phoneme for this viseme segment
    let winningPhoneme: PhonemeClassDef | undefined;
    let bestVote = -1;
    for (const [pid, vote] of this.activePhonemeVotes.entries()) {
      if (vote > bestVote) {
        bestVote = vote;
        winningPhoneme = this.phonemeLookup.get(pid);
      }
    }

    const letter = winningPhoneme?.letter || def.primaryLetter;
    const ipa = winningPhoneme?.ipa || def.ipa;
    const phonemeId = winningPhoneme?.id || def.id.toLowerCase();

    const lastToken = this.tokens[this.tokens.length - 1];
    if (
      lastToken &&
      lastToken.visemeId === def.id &&
      lastToken.wordGroup === this.wordGroup &&
      this.activeStartMs - lastToken.endMs < 180
    ) {
      lastToken.endMs = Math.max(lastToken.endMs, endMs);
      lastToken.confidence = Math.max(lastToken.confidence, avgConf);
      return lastToken.phonemeId;
    }

    const token: DecodedToken = {
      id: `tok_${++this.tokenCounter}`,
      visemeId: def.id,
      phonemeId,
      letter,
      alternates: def.letterCandidates,
      ipa,
      phonetic: def.phonetic,
      startMs: this.activeStartMs,
      endMs: Math.max(endMs, this.activeStartMs + 45),
      confidence: avgConf,
      wordGroup: this.wordGroup,
      color: winningPhoneme?.color || def.color,
      topCandidates: ranked.slice(0, 3).map((r) => {
        const c = this.classLookup.get(r.id);
        return {
          id: r.id,
          letter: c?.primaryLetter || '·',
          probability: r.prob,
        };
      }),
    };

    this.tokens.push(token);
    this.hasEmittedInWord = true;
    return phonemeId;
  }

  getSnapshot(
    currentId = this.activeVisemeId,
    currentPhoneme: PhonemeClassDef | null = null,
    currentConf = 0
  ): DecoderSnapshot {
    const groups = new Map<number, DecodedToken[]>();
    for (const t of this.tokens) {
      const list = groups.get(t.wordGroup) ?? [];
      list.push(t);
      groups.set(t.wordGroup, list);
    }

    const plainWords: string[] = [];
    const phoneticWords: string[] = [];

    for (const [, list] of Array.from(groups.entries()).sort((a, b) => a[0] - b[0])) {
      plainWords.push(list.map((t) => t.letter).join(''));
      const ipaGroup = list
        .map((t) => t.ipa.replace(/^\/|\/$/g, '').split(',')[0].trim())
        .join(' ');
      phoneticWords.push(`/${ipaGroup}/`);
    }

    return {
      tokens: [...this.tokens],
      plainLettersText: plainWords.join('  '),
      phoneticsText: phoneticWords.join('  '),
      smoothedProbs: { ...this.smoothedProbs },
      currentViseme: this.classLookup.get(currentId) ?? null,
      currentPhoneme,
      currentConfidence: currentConf,
    };
  }
}
