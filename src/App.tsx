import { useCallback, useEffect, useMemo, useState } from 'react';
import { DecoderWorkbench } from './components/DecoderWorkbench';
import { ErrorBoundary } from './components/ErrorBoundary';
import { MouthTrainerStudio } from './components/MouthTrainerStudio';
import { VisemeAtlasView } from './components/VisemeAtlasView';
import type { ModelMode, TrainedMLPModel, TrainingSample } from './ml/visemeClassifier';
import { BASE_VISEME_CLASSES, type VisemeClassDef } from './ml/visemeDefinitions';

type AppTab = 'decoder' | 'trainer' | 'atlas';

const STORAGE_KEY_CUSTOM_VISEMES = 'lipphoneme_custom_visemes_v1';
const STORAGE_KEY_SAMPLES = 'lipphoneme_training_samples_v1';
const STORAGE_KEY_MODEL = 'lipphoneme_trained_mlp_v1';

function loadJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>('decoder');
  const [trainerVisemeId, setTrainerVisemeId] = useState<string>('AA');

  const [customVisemes, setCustomVisemes] = useState<VisemeClassDef[]>(() =>
    loadJson<VisemeClassDef[]>(STORAGE_KEY_CUSTOM_VISEMES, [])
  );
  const [samples, setSamples] = useState<TrainingSample[]>(() =>
    loadJson<TrainingSample[]>(STORAGE_KEY_SAMPLES, [])
  );
  const [customModel, setCustomModel] = useState<TrainedMLPModel | null>(() =>
    loadJson<TrainedMLPModel | null>(STORAGE_KEY_MODEL, null)
  );
  const [modelMode, setModelMode] = useState<ModelMode>(() =>
    loadJson<TrainedMLPModel | null>(STORAGE_KEY_MODEL, null) ? 'hybrid' : 'base'
  );

  const [cameraActive, setCameraActive] = useState(false);
  const [liveStream, setLiveStream] = useState<MediaStream | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const allVisemes = useMemo(
    () => [...BASE_VISEME_CLASSES, ...customVisemes],
    [customVisemes]
  );

  const sampleCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const s of samples) {
      counts[s.visemeId] = (counts[s.visemeId] ?? 0) + 1;
    }
    return counts;
  }, [samples]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY_CUSTOM_VISEMES, JSON.stringify(customVisemes));
    } catch {
      // ignore quota error
    }
  }, [customVisemes]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY_SAMPLES, JSON.stringify(samples));
    } catch {
      try {
        const compact = samples.map(({ thumbnail: _t, ...rest }) => rest);
        localStorage.setItem(STORAGE_KEY_SAMPLES, JSON.stringify(compact));
      } catch {
        // ignore
      }
    }
  }, [samples]);

  useEffect(() => {
    try {
      if (customModel) {
        localStorage.setItem(STORAGE_KEY_MODEL, JSON.stringify(customModel));
      } else {
        localStorage.removeItem(STORAGE_KEY_MODEL);
      }
    } catch {
      // ignore
    }
  }, [customModel]);

  const stopCameraStream = useCallback(() => {
    setLiveStream((prev) => {
      if (prev) {
        prev.getTracks().forEach((t) => t.stop());
      }
      return null;
    });
    setCameraActive(false);
  }, []);

  const toggleCamera = useCallback(async () => {
    setCameraError(null);
    if (cameraActive) {
      stopCameraStream();
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('Camera access is not supported in this browser context.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      setLiveStream(stream);
      setCameraActive(true);
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? `Camera unavailable: ${err.message}`
          : 'Could not access webcam. Check browser permissions or upload a selfie video.'
      );
      setCameraActive(false);
    }
  }, [cameraActive, stopCameraStream]);

  useEffect(() => {
    return () => {
      if (liveStream) {
        liveStream.getTracks().forEach((t) => t.stop());
      }
    };
  }, [liveStream]);

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900">
      <header className="sticky top-0 z-30 flex items-center justify-between gap-8 border-b border-slate-200 bg-white px-4 py-3 sm:px-6">
        <a
          href="#decoder"
          onClick={(e) => {
            e.preventDefault();
            setActiveTab('decoder');
          }}
          className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
        >
          LipPhoneme
        </a>

        <nav className="flex items-center gap-6 text-sm font-medium text-slate-600">
          {(
            [
              { id: 'decoder', label: 'Decoder' },
              { id: 'trainer', label: 'Mouth Model' },
              { id: 'atlas', label: 'Viseme Atlas' },
            ] as const
          ).map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`border-b-2 py-1 transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'border-cyan-600 text-slate-900'
                    : 'border-transparent text-slate-600 hover:border-slate-300 hover:text-slate-900'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={toggleCamera}
            className={`rounded px-4 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
              cameraActive
                ? 'border border-rose-300 bg-rose-50 text-rose-800 hover:bg-rose-100'
                : 'bg-slate-900 text-white hover:bg-slate-800'
            }`}
          >
            {cameraActive ? 'Stop Camera' : 'Start Live Camera'}
          </button>
        </div>
      </header>

      {cameraError && (
        <div className="border-b border-rose-200 bg-rose-50 px-6 py-2 text-xs text-rose-800">
          {cameraError}
        </div>
      )}

      <ErrorBoundary>
        {activeTab === 'decoder' && (
          <DecoderWorkbench
            visemes={allVisemes}
            modelMode={modelMode}
            onChangeModelMode={setModelMode}
            customModel={customModel}
            cameraActive={cameraActive}
            onToggleCamera={toggleCamera}
            onStopCamera={stopCameraStream}
            liveStream={liveStream}
            onGoToTrainer={() => setActiveTab('trainer')}
          />
        )}

        {activeTab === 'trainer' && (
          <MouthTrainerStudio
            visemes={allVisemes}
            onAddCustomViseme={(v) => setCustomVisemes((prev) => [...prev, v])}
            samples={samples}
            onAddSamples={(newSmps) => setSamples((prev) => [...prev, ...newSmps])}
            onRemoveSample={(id) =>
              setSamples((prev) => prev.filter((item) => item.id !== id))
            }
            onClearSamplesForViseme={(vid) =>
              setSamples((prev) => prev.filter((item) => item.visemeId !== vid))
            }
            customModel={customModel}
            onModelTrained={(m) => setCustomModel(m)}
            onImportBundle={({ customVisemes: cv, samples: smps, model }) => {
              if (cv) setCustomVisemes(cv);
              if (smps) setSamples(smps);
              if (model !== undefined) setCustomModel(model);
            }}
            cameraActive={cameraActive}
            liveStream={liveStream}
            onToggleCamera={toggleCamera}
            onUseModelInDecoder={(mode) => {
              setModelMode(mode);
              setActiveTab('decoder');
            }}
            initialSelectedVisemeId={trainerVisemeId}
          />
        )}

        {activeTab === 'atlas' && (
          <VisemeAtlasView
            visemes={allVisemes}
            sampleCounts={sampleCounts}
            onSelectForTraining={(vid) => {
              setTrainerVisemeId(vid);
              setActiveTab('trainer');
            }}
          />
        )}
      </ErrorBoundary>
    </div>
  );
}
