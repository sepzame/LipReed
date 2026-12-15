import { useState } from 'react';
import type { VisemeClassDef } from '../ml/visemeDefinitions';
import { MouthShapeSvg } from './MouthShapeSvg';

interface VisemeAtlasViewProps {
  visemes: VisemeClassDef[];
  sampleCounts: Record<string, number>;
  onSelectForTraining: (visemeId: string) => void;
}

export function VisemeAtlasView({
  visemes,
  sampleCounts,
  onSelectForTraining,
}: VisemeAtlasViewProps) {
  const [filter, setFilter] = useState<'all' | 'vowel' | 'consonant'>('all');

  const filtered = visemes.filter((v) => {
    if (filter === 'all') return v.category !== 'rest';
    return v.category === filter;
  });

  return (
    <div className="mx-auto max-w-[1280px] px-6 py-8">
      <div className="flex flex-wrap items-end justify-between gap-6 border-b border-slate-200 pb-6">
        <div className="max-w-2xl">
          <p className="font-mono text-xs uppercase tracking-wider text-slate-500">
            Articulatory Reference · {filtered.length} Speech Visemes
          </p>
          <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-900">
            Mouth-Shape Viseme &amp; Phonetic Atlas
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-slate-600">
            Visual speech groups homophenous letters that share identical external lip geometry.
            The decoder maps raw lip contours directly to these letter groups and IPA phonetics
            without dictionary auto-correction.
          </p>
        </div>

        <div className="flex items-center gap-1 rounded-md border border-slate-200 bg-slate-100 p-1">
          {(['all', 'vowel', 'consonant'] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              onClick={() => setFilter(tab)}
              className={`rounded px-3 py-1.5 text-xs font-medium capitalize transition-colors whitespace-nowrap shrink-0 ${
                filter === tab
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {tab === 'all' ? 'All Speech Sounds' : `${tab}s`}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {filtered.map((v) => {
          const count = sampleCounts[v.id] ?? 0;
          return (
            <div
              key={v.id}
              className="flex flex-col justify-between rounded-md border border-slate-200 bg-white p-5"
            >
              <div>
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <div className="flex items-center gap-2 font-mono text-xs text-slate-500">
                      <span className="font-semibold text-slate-900">{v.id}</span>
                      <span aria-hidden="true">·</span>
                      <span className="capitalize">{v.category}</span>
                      <span aria-hidden="true">·</span>
                      <span className="tabular-nums">{count} custom samples</span>
                    </div>
                    <h2 className="mt-1 text-base font-semibold text-slate-900">{v.name}</h2>
                  </div>

                  <MouthShapeSvg guide={v.shapeGuide} accentColor={v.color} size={76} />
                </div>

                <div className="mt-4 grid grid-cols-2 gap-3 border-y border-slate-100 py-3">
                  <div>
                    <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                      Plain Letters
                    </div>
                    <div className="mt-0.5 font-mono text-base font-semibold text-slate-900">
                      {v.letterCandidates.join(' / ')}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                      Closest Phonetics
                    </div>
                    <div className="mt-0.5 font-mono text-base font-medium text-cyan-700">
                      {v.ipa}
                    </div>
                  </div>
                </div>

                <p className="mt-3 text-sm leading-relaxed text-slate-600">
                  {v.articulatoryCue}
                </p>
              </div>

              <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3">
                <div className="font-mono text-xs text-slate-500">
                  e.g. {v.exampleWords.join(', ')}
                </div>
                <button
                  type="button"
                  onClick={() => onSelectForTraining(v.id)}
                  className="text-xs font-medium text-cyan-700 hover:text-cyan-900 hover:underline whitespace-nowrap shrink-0"
                >
                  Train this shape →
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
