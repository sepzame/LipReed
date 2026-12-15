import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Download,
  ImagePlus,
  Plus,
  Sparkles,
  Trash2,
  Upload,
  Zap,
} from 'lucide-react';
import { detectFaceSafe } from '../ml/faceLandmarkerService';
import {
  captureMouthThumbnail,
  drawLipOverlay,
  extractMouthFeatures,
} from '../ml/mouthFeatures';
import {
  trainVisemeMLP,
  type ModelMode,
  type TrainedMLPModel,
  type TrainingSample,
} from '../ml/visemeClassifier';
import type { VisemeCategory, VisemeClassDef } from '../ml/visemeDefinitions';
import { MouthShapeSvg } from './MouthShapeSvg';

interface MouthTrainerStudioProps {
  visemes: VisemeClassDef[];
  onAddCustomViseme: (v: VisemeClassDef) => void;
  samples: TrainingSample[];
  onAddSamples: (newSamples: TrainingSample[]) => void;
  onRemoveSample: (sampleId: string) => void;
  onClearSamplesForViseme: (visemeId: string) => void;
  customModel: TrainedMLPModel | null;
  onModelTrained: (model: TrainedMLPModel) => void;
  onImportBundle: (data: {
    customVisemes?: VisemeClassDef[];
    samples?: TrainingSample[];
    model?: TrainedMLPModel | null;
  }) => void;
  cameraActive: boolean;
  liveStream: MediaStream | null;
  onToggleCamera: () => void;
  onUseModelInDecoder: (mode: ModelMode) => void;
  initialSelectedVisemeId?: string;
}

export function MouthTrainerStudio({
  visemes,
  onAddCustomViseme,
  samples,
  onAddSamples,
  onRemoveSample,
  onClearSamplesForViseme,
  customModel,
  onModelTrained,
  onImportBundle,
  cameraActive,
  liveStream,
  onToggleCamera,
  onUseModelInDecoder,
  initialSelectedVisemeId,
}: MouthTrainerStudioProps) {
  const [selectedId, setSelectedId] = useState<string>(
    initialSelectedVisemeId || 'AA'
  );
  const [categoryFilter, setCategoryFilter] = useState<'all' | 'vowel' | 'consonant' | 'rest'>(
    'all'
  );

  // Add custom sound state
  const [showAddCustom, setShowAddCustom] = useState(false);
  const [newLetter, setNewLetter] = useState('');
  const [newIpa, setNewIpa] = useState('');
  const [newName, setNewName] = useState('');
  const [newCategory, setNewCategory] = useState<VisemeCategory>('vowel');

  // Upload & capture status
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [isProcessingImages, setIsProcessingImages] = useState(false);
  const [isBurstCapturing, setIsBurstCapturing] = useState(false);

  // Training hyperparameters
  const [epochs, setEpochs] = useState(140);
  const [hiddenDim, setHiddenDim] = useState(32);
  const [trainError, setTrainError] = useState<string | null>(null);

  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const clipInputRef = useRef<HTMLInputElement | null>(null);
  const importJsonRef = useRef<HTMLInputElement | null>(null);
  const webcamVideoRef = useRef<HTMLVideoElement | null>(null);
  const webcamCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const latestFrameRef = useRef<{
    features: number[];
    lipBounds: { minX: number; minY: number; maxX: number; maxY: number };
  } | null>(null);

  useEffect(() => {
    if (initialSelectedVisemeId) setSelectedId(initialSelectedVisemeId);
  }, [initialSelectedVisemeId]);

  const selectedViseme = visemes.find((v) => v.id === selectedId) ?? visemes[0];
  const selectedSamples = samples.filter((s) => s.visemeId === selectedViseme.id);

  const sampleCounts: Record<string, number> = {};
  for (const s of samples) {
    sampleCounts[s.visemeId] = (sampleCounts[s.visemeId] ?? 0) + 1;
  }

  const classesWithSamples = Object.keys(sampleCounts).filter((k) => sampleCounts[k] > 0);

  // Live webcam preview loop for mouth-shape capture
  useEffect(() => {
    const video = webcamVideoRef.current;
    if (!cameraActive || !liveStream || !video) {
      latestFrameRef.current = null;
      return;
    }

    video.srcObject = liveStream;
    video.play().catch(() => {});

    let cancelled = false;
    let rafId = 0;
    let busy = false;

    const loop = async () => {
      if (cancelled) return;
      if (!busy && video.readyState >= 2 && video.videoWidth > 0) {
        busy = true;
        try {
          const res = await detectFaceSafe(video);
          const canvas = webcamCanvasRef.current;
          if (res && canvas) {
            const rect = video.getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0) {
              canvas.width = Math.round(rect.width);
              canvas.height = Math.round(rect.height);
              const ctx = canvas.getContext('2d');
              if (ctx) {
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                const lm = res.faceLandmarks?.[0];
                const bs = res.faceBlendshapes?.[0];
                if (lm) {
                  const ext = extractMouthFeatures(lm, bs);
                  if (ext) {
                    latestFrameRef.current = {
                      features: ext.features,
                      lipBounds: ext.lipBounds,
                    };
                    const videoAspect = video.videoWidth / video.videoHeight;
                    const boxAspect = canvas.width / canvas.height;
                    let rw = canvas.width,
                      rh = canvas.height,
                      ox = 0,
                      oy = 0;
                    if (videoAspect > boxAspect) {
                      rh = canvas.width / videoAspect;
                      oy = (canvas.height - rh) * 0.5;
                    } else {
                      rw = canvas.height * videoAspect;
                      ox = (canvas.width - rw) * 0.5;
                    }
                    ctx.save();
                    ctx.translate(ox, oy);
                    drawLipOverlay(ctx, lm, rw, rh, {
                      mirror: true,
                      showCalipers: true,
                      showRoiBox: true,
                      activeColor: selectedViseme.color,
                    });
                    ctx.restore();
                  } else {
                    latestFrameRef.current = null;
                  }
                } else {
                  latestFrameRef.current = null;
                }
              }
            }
          }
        } catch {
          // ignore transient frame error
        }
        busy = false;
      }
      rafId = requestAnimationFrame(loop);
    };

    rafId = requestAnimationFrame(loop);
    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
    };
  }, [cameraActive, liveStream, selectedViseme.color]);

  const handleCaptureSingleFrame = useCallback(() => {
    const video = webcamVideoRef.current;
    const frame = latestFrameRef.current;
    if (!video || !frame) {
      setStatusMessage('No face detected in camera frame yet.');
      return false;
    }
    const thumb = captureMouthThumbnail(video, frame.lipBounds, true);
    onAddSamples([
      {
        id: `smp_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        visemeId: selectedViseme.id,
        features: frame.features,
        thumbnail: thumb,
        source: 'webcam',
        createdAt: Date.now(),
      },
    ]);
    return true;
  }, [onAddSamples, selectedViseme.id]);

  const handleBurstCapture = async () => {
    if (!cameraActive || isBurstCapturing) return;
    setIsBurstCapturing(true);
    setStatusMessage(`Capturing 8 frames for "${selectedViseme.primaryLetter || selectedViseme.id}"…`);

    const captured: TrainingSample[] = [];
    for (let i = 0; i < 8; i++) {
      const video = webcamVideoRef.current;
      const frame = latestFrameRef.current;
      if (video && frame) {
        captured.push({
          id: `smp_${Date.now()}_${i}_${Math.random().toString(36).slice(2, 6)}`,
          visemeId: selectedViseme.id,
          features: frame.features,
          thumbnail: captureMouthThumbnail(video, frame.lipBounds, true),
          source: 'webcam',
          createdAt: Date.now(),
        });
      }
      await new Promise((r) => setTimeout(r, 110));
    }

    if (captured.length > 0) {
      onAddSamples(captured);
      setStatusMessage(
        `Added ${captured.length} live mouth-shape samples for ${selectedViseme.name}.`
      );
    } else {
      setStatusMessage('Could not detect face during burst capture. Center your face in view.');
    }
    setIsBurstCapturing(false);
  };

  const handleUploadMouthImages = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setIsProcessingImages(true);
    setStatusMessage(`Analyzing ${files.length} uploaded image(s)…`);

    try {
      const added: TrainingSample[] = [];
      let skipped = 0;

      for (const file of Array.from(files)) {
        const url = URL.createObjectURL(file);
        try {
          const img = await new Promise<HTMLImageElement>((resolve, reject) => {
            const el = new Image();
            el.onload = () => resolve(el);
            el.onerror = () => reject(new Error('Failed to load image'));
            el.src = url;
          });
          if (img.decode) {
            await img.decode().catch(() => {});
          }

          const result = await detectFaceSafe(img);
          const lm = result?.faceLandmarks?.[0];
          const bs = result?.faceBlendshapes?.[0];
          if (lm) {
            const ext = extractMouthFeatures(lm, bs);
            if (ext) {
              const thumb = captureMouthThumbnail(img, ext.lipBounds, false);
              added.push({
                id: `img_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
                visemeId: selectedViseme.id,
                features: ext.features,
                thumbnail: thumb,
                source: 'upload',
                createdAt: Date.now(),
              });
            } else {
              skipped++;
            }
          } else {
            skipped++;
          }
        } catch {
          skipped++;
        } finally {
          URL.revokeObjectURL(url);
        }
      }

      if (added.length > 0) onAddSamples(added);
      setStatusMessage(
        `Extracted ${added.length} mouth-shape sample(s) for "${selectedViseme.name}"${
          skipped > 0 ? ` (${skipped} skipped — no face detected)` : ''
        }.`
      );
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : 'Failed to process images.');
    } finally {
      setIsProcessingImages(false);
    }
  };

  const handleUploadSoundVideoClip = async (file: File | undefined) => {
    if (!file) return;
    setIsProcessingImages(true);
    setStatusMessage(`Sampling mouth shapes from "${file.name}"…`);

    const url = URL.createObjectURL(file);
    const tempVideo = document.createElement('video');
    tempVideo.muted = true;
    tempVideo.playsInline = true;
    tempVideo.src = url;

    try {
      await new Promise<void>((resolve, reject) => {
        tempVideo.onloadedmetadata = () => resolve();
        tempVideo.onerror = () => reject(new Error('Could not read video clip.'));
      });

      const dur = tempVideo.duration;
      if (!Number.isFinite(dur) || dur <= 0.05) {
        throw new Error('Video duration is too short.');
      }

      const numFrames = Math.min(12, Math.max(4, Math.floor(dur * 4)));
      const added: TrainingSample[] = [];

      for (let i = 0; i < numFrames; i++) {
        const t = ((i + 0.5) / numFrames) * dur;
        await new Promise<void>((resolve) => {
          const timer = window.setTimeout(resolve, 600);
          tempVideo.onseeked = () => {
            window.clearTimeout(timer);
            resolve();
          };
          tempVideo.currentTime = t;
        });

        const res = await detectFaceSafe(tempVideo);
        const lm = res?.faceLandmarks?.[0];
        const bs = res?.faceBlendshapes?.[0];
        if (lm) {
          const ext = extractMouthFeatures(lm, bs);
          if (ext) {
            added.push({
              id: `vid_${Date.now()}_${i}_${Math.random().toString(36).slice(2, 6)}`,
              visemeId: selectedViseme.id,
              features: ext.features,
              thumbnail: captureMouthThumbnail(tempVideo, ext.lipBounds, false),
              source: 'video',
              createdAt: Date.now(),
            });
          }
        }
      }

      if (added.length > 0) onAddSamples(added);
      setStatusMessage(
        `Sampled ${added.length} mouth-shape frames from video for "${selectedViseme.name}".`
      );
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : 'Video sampling failed.');
    } finally {
      URL.revokeObjectURL(url);
      setIsProcessingImages(false);
    }
  };

  const handleTrainModel = () => {
    setTrainError(null);
    try {
      const trained = trainVisemeMLP(samples, {
        epochs,
        hiddenDim,
        learningRate: 0.045,
      });
      onModelTrained(trained);
      setStatusMessage(
        `Trained MLP on ${trained.sampleCount} samples across ${trained.classOrder.length} sounds (${(
          trained.accuracy * 100
        ).toFixed(1)}% fit accuracy).`
      );
    } catch (err) {
      setTrainError(err instanceof Error ? err.message : 'Training failed.');
    }
  };

  const handleCreateCustomSound = (e: React.FormEvent) => {
    e.preventDefault();
    const letter = newLetter.trim().toLowerCase();
    if (!letter) return;
    const id = `CUST_${letter.toUpperCase().replace(/[^A-Z0-9]/g, '')}_${Date.now()
      .toString()
      .slice(-3)}`;
    const customDef: VisemeClassDef = {
      id,
      category: newCategory,
      name: newName.trim() || `Custom "${letter}"`,
      primaryLetter: letter,
      letterCandidates: [letter],
      ipa: newIpa.trim() || `/${letter}/`,
      phonetic: letter,
      articulatoryCue: 'User-defined mouth posture trained from custom samples.',
      exampleWords: [letter],
      color: '#0891B2',
      shapeGuide: { rx: 0.66, ry: 0.30, round: 0.40 },
      isCustom: true,
    };
    onAddCustomViseme(customDef);
    setSelectedId(id);
    setNewLetter('');
    setNewIpa('');
    setNewName('');
    setShowAddCustom(false);
  };

  const handleExportModelJson = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      customVisemes: visemes.filter((v) => v.isCustom),
      samples,
      model: customModel,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `lipphoneme_mouth_model_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportModelJson = async (file: File | undefined) => {
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      onImportBundle({
        customVisemes: Array.isArray(parsed.customVisemes) ? parsed.customVisemes : [],
        samples: Array.isArray(parsed.samples) ? parsed.samples : [],
        model: parsed.model ?? null,
      });
      setStatusMessage(`Imported model & samples from "${file.name}".`);
    } catch {
      setStatusMessage('Invalid model JSON file.');
    }
  };

  const filteredVisemes = visemes.filter(
    (v) => categoryFilter === 'all' || v.category === categoryFilter
  );

  // SVG Loss curve path
  const lossHistory = customModel?.lossHistory ?? [];
  const maxLoss = Math.max(...lossHistory, 1.5);
  const lossPath =
    lossHistory.length > 1
      ? lossHistory
          .map((val, idx) => {
            const x = (idx / (lossHistory.length - 1)) * 280;
            const y = 84 - Math.min(80, (val / maxLoss) * 76);
            return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
          })
          .join(' ')
      : '';

  return (
    <div className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6">
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[310px_minmax(0,1fr)_340px]">
        {/* Column 1: Sound / Vowel / Consonant Classes */}
        <aside className="rounded-md border border-slate-200 bg-white p-4">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Target Sounds
            </h2>
            <button
              type="button"
              onClick={() => setShowAddCustom((v) => !v)}
              className="flex items-center gap-1 text-xs font-medium text-cyan-700 hover:underline"
            >
              <Plus className="h-3.5 w-3.5" />
              New Sound
            </button>
          </div>

          {showAddCustom && (
            <form
              onSubmit={handleCreateCustomSound}
              className="mt-3 space-y-2 rounded border border-slate-200 bg-slate-50 p-3"
            >
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="text"
                  required
                  maxLength={6}
                  placeholder="Letters (e.g. zh)"
                  value={newLetter}
                  onChange={(e) => setNewLetter(e.target.value)}
                  className="rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
                />
                <input
                  type="text"
                  maxLength={10}
                  placeholder="IPA (e.g. /ʒ/)"
                  value={newIpa}
                  onChange={(e) => setNewIpa(e.target.value)}
                  className="rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900"
                />
              </div>
              <input
                type="text"
                placeholder="Label (e.g. Voiced Postalveolar)"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                className="w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
              />
              <div className="flex items-center justify-between gap-2">
                <select
                  value={newCategory}
                  onChange={(e) => setNewCategory(e.target.value as VisemeCategory)}
                  className="rounded border border-slate-300 bg-white px-2 py-1 text-xs text-slate-800"
                >
                  <option value="vowel">Vowel</option>
                  <option value="consonant">Consonant</option>
                </select>
                <button
                  type="submit"
                  className="rounded bg-slate-900 px-3 py-1 text-xs font-medium text-white hover:bg-slate-800"
                >
                  Add
                </button>
              </div>
            </form>
          )}

          <div className="mt-3 flex items-center gap-1 rounded border border-slate-200 bg-slate-100 p-0.5">
            {(['all', 'vowel', 'consonant', 'rest'] as const).map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCategoryFilter(cat)}
                className={`flex-1 rounded py-1 text-[11px] font-medium capitalize transition-colors ${
                  categoryFilter === cat
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          <div className="mt-3 max-h-[540px] space-y-1.5 overflow-y-auto pr-1">
            {filteredVisemes.map((v) => {
              const count = sampleCounts[v.id] ?? 0;
              const active = v.id === selectedViseme.id;
              return (
                <button
                  key={v.id}
                  type="button"
                  onClick={() => setSelectedId(v.id)}
                  className={`flex w-full items-center justify-between rounded border px-3 py-2 text-left transition-colors ${
                    active
                      ? 'border-cyan-600 bg-cyan-50/70'
                      : 'border-slate-200 bg-white hover:bg-slate-50'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-bold text-slate-900">
                        {v.primaryLetter || 'REST'}
                      </span>
                      <span className="font-mono text-[11px] text-cyan-700">{v.ipa}</span>
                    </div>
                    <div className="truncate text-[11px] text-slate-500">{v.name}</div>
                  </div>
                  <span
                    className={`ml-2 shrink-0 font-mono text-xs tabular-nums ${
                      count > 0 ? 'font-semibold text-emerald-700' : 'text-slate-400'
                    }`}
                  >
                    {count}
                  </span>
                </button>
              );
            })}
          </div>
        </aside>

        {/* Column 2: Upload Mouth Photos / Live Camera Capture / Sample Gallery */}
        <main className="flex min-w-0 flex-col gap-4">
          <section className="rounded-md border border-slate-200 bg-white p-5">
            <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-4">
              <div>
                <div className="flex items-center gap-2 font-mono text-xs text-slate-500">
                  <span className="font-semibold text-slate-900">{selectedViseme.id}</span>
                  <span aria-hidden="true">·</span>
                  <span className="capitalize">{selectedViseme.category}</span>
                  <span aria-hidden="true">·</span>
                  <span className="text-cyan-700">{selectedViseme.ipa}</span>
                </div>
                <h1 className="mt-1 text-xl font-semibold text-slate-900">
                  {selectedViseme.name} ({selectedViseme.letterCandidates.join(' / ')})
                </h1>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">
                  {selectedViseme.articulatoryCue}
                </p>
              </div>
              <MouthShapeSvg
                guide={selectedViseme.shapeGuide}
                accentColor={selectedViseme.color}
                size={84}
              />
            </div>

            {/* Capture & Upload Controls */}
            <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
              {/* Upload Photos or Clip */}
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleUploadMouthImages(e.dataTransfer.files);
                }}
                className="flex flex-col justify-between rounded border border-dashed border-slate-300 bg-slate-50 p-4"
              >
                <div>
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                    Upload Mouth-Shape Photos / Clip
                  </h3>
                  <p className="mt-1 text-xs leading-relaxed text-slate-500">
                    Upload one or more selfie photos holding this sound, or upload a short clip
                    repeating this sound.
                  </p>
                </div>

                <div className="mt-4 flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={isProcessingImages}
                    onClick={() => imageInputRef.current?.click()}
                    className="flex items-center gap-1.5 rounded bg-slate-900 px-3 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
                  >
                    <ImagePlus className="h-3.5 w-3.5" />
                    Upload Photos
                  </button>
                  <button
                    type="button"
                    disabled={isProcessingImages}
                    onClick={() => clipInputRef.current?.click()}
                    className="flex items-center gap-1.5 rounded border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-100 disabled:opacity-50"
                  >
                    <Upload className="h-3.5 w-3.5" />
                    Sample Video Clip
                  </button>
                </div>

                <input
                  ref={imageInputRef}
                  type="file"
                  accept="image/*"
                  multiple
                  onChange={(e) => {
                    handleUploadMouthImages(e.target.files);
                    e.target.value = '';
                  }}
                  className="hidden"
                />
                <input
                  ref={clipInputRef}
                  type="file"
                  accept="video/*"
                  onChange={(e) => {
                    handleUploadSoundVideoClip(e.target.files?.[0]);
                    e.target.value = '';
                  }}
                  className="hidden"
                />
              </div>

              {/* Live Camera Capture */}
              <div className="flex flex-col justify-between rounded border border-slate-200 bg-slate-950 p-3 text-white">
                <div className="relative flex aspect-video items-center justify-center overflow-hidden rounded bg-slate-900">
                  {cameraActive ? (
                    <>
                      <video
                        ref={webcamVideoRef}
                        playsInline
                        muted
                        className="h-full w-full -scale-x-100 object-contain"
                      />
                      <canvas
                        ref={webcamCanvasRef}
                        className="pointer-events-none absolute inset-0 h-full w-full"
                      />
                    </>
                  ) : (
                    <div className="px-4 text-center">
                      <Camera className="mx-auto h-6 w-6 text-slate-500" />
                      <p className="mt-1.5 text-xs text-slate-400">
                        Start live camera to capture mouth shapes directly
                      </p>
                    </div>
                  )}
                </div>

                <div className="mt-3 flex flex-wrap items-center gap-2">
                  {!cameraActive ? (
                    <button
                      type="button"
                      onClick={onToggleCamera}
                      className="flex w-full items-center justify-center gap-1.5 rounded bg-cyan-600 px-3 py-2 text-xs font-semibold text-white hover:bg-cyan-500"
                    >
                      <Camera className="h-3.5 w-3.5" />
                      Start Live Camera
                    </button>
                  ) : (
                    <>
                      <button
                        type="button"
                        onClick={handleCaptureSingleFrame}
                        className="flex flex-1 items-center justify-center gap-1.5 rounded border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-white hover:bg-slate-700 whitespace-nowrap"
                      >
                        Capture 1
                      </button>
                      <button
                        type="button"
                        disabled={isBurstCapturing}
                        onClick={handleBurstCapture}
                        className="flex flex-1 items-center justify-center gap-1.5 rounded bg-cyan-600 px-3 py-2 text-xs font-semibold text-white hover:bg-cyan-500 disabled:opacity-50 whitespace-nowrap"
                      >
                        <Zap className="h-3.5 w-3.5" />
                        {isBurstCapturing ? 'Capturing…' : 'Burst 8 Frames'}
                      </button>
                    </>
                  )}
                </div>
              </div>
            </div>

            {statusMessage && (
              <div className="mt-3 rounded border border-cyan-200 bg-cyan-50 px-3 py-2 font-mono text-xs text-cyan-900">
                {statusMessage}
              </div>
            )}
          </section>

          {/* Collected Mouth ROI Samples Gallery */}
          <section className="rounded-md border border-slate-200 bg-white p-5">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  Captured Samples for {selectedViseme.name} ({selectedSamples.length})
                </h2>
                <p className="text-xs text-slate-500">
                  Each sample stores a 24-dimensional scale-invariant lip geometry &amp; blendshape
                  vector.
                </p>
              </div>
              {selectedSamples.length > 0 && (
                <button
                  type="button"
                  onClick={() => onClearSamplesForViseme(selectedViseme.id)}
                  className="text-xs font-medium text-rose-600 hover:underline"
                >
                  Clear class samples
                </button>
              )}
            </div>

            {selectedSamples.length === 0 ? (
              <div className="mt-4 rounded border border-dashed border-slate-200 py-8 text-center text-xs text-slate-400">
                No mouth-shape samples recorded for "{selectedViseme.primaryLetter || selectedViseme.id}" yet. Upload photos or capture from camera above.
              </div>
            ) : (
              <div className="mt-4 grid grid-cols-3 gap-2.5 sm:grid-cols-4 md:grid-cols-6">
                {selectedSamples.map((smp) => (
                  <div
                    key={smp.id}
                    className="group relative overflow-hidden rounded border border-slate-200 bg-slate-900"
                  >
                    {smp.thumbnail ? (
                      <img
                        src={smp.thumbnail}
                        alt={`Mouth shape sample for ${selectedViseme.name}`}
                        referrerPolicy="no-referrer"
                        className="aspect-[3/2] w-full object-cover"
                      />
                    ) : (
                      <div className="flex aspect-[3/2] items-center justify-center font-mono text-[10px] text-slate-400">
                        24D vec
                      </div>
                    )}
                    <button
                      type="button"
                      onClick={() => onRemoveSample(smp.id)}
                      title="Remove sample"
                      className="absolute right-1 top-1 rounded bg-slate-950/75 p-1 text-white opacity-0 transition-opacity group-hover:opacity-100"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                    <div className="bg-white px-1.5 py-0.5 font-mono text-[10px] text-slate-500">
                      {smp.source}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        </main>

        {/* Column 3: Neural Network Trainer & Weights */}
        <aside className="flex flex-col gap-4">
          <section className="rounded-md border border-slate-200 bg-white p-4">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Neural Network Trainer
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              Trains a 2-layer Multi-Layer Perceptron (24 → {hiddenDim} → {Math.max(2, classesWithSamples.length)}) in your browser on your mouth-shape vectors.
            </p>

            <div className="mt-4 grid grid-cols-2 gap-2.5">
              <div className="rounded bg-slate-50 p-2.5">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">
                  Total Samples
                </div>
                <div className="font-mono text-lg font-semibold tabular-nums text-slate-900">
                  {samples.length}
                </div>
              </div>
              <div className="rounded bg-slate-50 p-2.5">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">
                  Labeled Sounds
                </div>
                <div className="font-mono text-lg font-semibold tabular-nums text-slate-900">
                  {classesWithSamples.length}
                </div>
              </div>
            </div>

            <div className="mt-4 space-y-3 border-t border-slate-100 pt-3">
              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="epochs-range" className="font-medium text-slate-700">
                    Training Epochs
                  </label>
                  <span className="font-mono tabular-nums text-slate-600">{epochs}</span>
                </div>
                <input
                  id="epochs-range"
                  type="range"
                  min={60}
                  max={280}
                  step={20}
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="mt-1 w-full accent-cyan-600"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="hidden-range" className="font-medium text-slate-700">
                    Hidden ReLU Units
                  </label>
                  <span className="font-mono tabular-nums text-slate-600">{hiddenDim}</span>
                </div>
                <input
                  id="hidden-range"
                  type="range"
                  min={16}
                  max={64}
                  step={8}
                  value={hiddenDim}
                  onChange={(e) => setHiddenDim(Number(e.target.value))}
                  className="mt-1 w-full accent-cyan-600"
                />
              </div>
            </div>

            {trainError && (
              <div className="mt-3 rounded border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                {trainError}
              </div>
            )}

            <button
              type="button"
              disabled={classesWithSamples.length < 2}
              onClick={handleTrainModel}
              className="mt-4 flex w-full items-center justify-center gap-2 rounded bg-cyan-600 px-4 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-cyan-700 disabled:cursor-not-allowed disabled:bg-slate-300"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Train Mouth-Shape Model
            </button>
            {classesWithSamples.length < 2 && (
              <p className="mt-2 text-center text-[11px] text-slate-400">
                Add samples for at least 2 different sounds (e.g. A, OO, M, or Rest) to train.
              </p>
            )}
          </section>

          {/* Trained Model Metrics & Loss Curve */}
          <section className="rounded-md border border-slate-200 bg-white p-4">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Trained Model Diagnostics
            </h2>

            {customModel ? (
              <div className="mt-3 space-y-3">
                <div className="grid grid-cols-2 gap-2.5">
                  <div className="rounded bg-slate-50 p-2.5">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">
                      Fit Accuracy
                    </div>
                    <div className="font-mono text-lg font-semibold tabular-nums text-emerald-700">
                      {(customModel.accuracy * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="rounded bg-slate-50 p-2.5">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">
                      Final Loss
                    </div>
                    <div className="font-mono text-lg font-semibold tabular-nums text-slate-900">
                      {customModel.lossHistory[customModel.lossHistory.length - 1]?.toFixed(3) ??
                        '—'}
                    </div>
                  </div>
                </div>

                {/* SVG Training Loss Curve */}
                <div>
                  <div className="mb-1 flex justify-between font-mono text-[10px] text-slate-400">
                    <span>Cross-Entropy Loss</span>
                    <span>Epoch 1 → {customModel.lossHistory.length}</span>
                  </div>
                  <div className="rounded border border-slate-200 bg-slate-50 p-2">
                    <svg viewBox="0 0 280 88" className="h-20 w-full">
                      <line x1="0" y1="84" x2="280" y2="84" stroke="#CBD5E1" strokeWidth="1" />
                      <line x1="0" y1="44" x2="280" y2="44" stroke="#E2E8F0" strokeDasharray="3 3" />
                      {lossPath && (
                        <path
                          d={lossPath}
                          fill="none"
                          stroke="#0284C7"
                          strokeWidth="2"
                          strokeLinecap="round"
                        />
                      )}
                    </svg>
                  </div>
                </div>

                <div className="flex flex-col gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => onUseModelInDecoder('hybrid')}
                    className="w-full rounded border border-cyan-600 bg-cyan-50 px-3 py-2 text-xs font-semibold text-cyan-800 hover:bg-cyan-100"
                  >
                    Use Fusion Model in Decoder
                  </button>
                  <button
                    type="button"
                    onClick={() => onUseModelInDecoder('custom')}
                    className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50"
                  >
                    Use Custom Model Only
                  </button>
                </div>
              </div>
            ) : (
              <div className="mt-3 rounded border border-dashed border-slate-200 p-4 text-center text-xs text-slate-400">
                No custom neural weights trained yet.
              </div>
            )}

            <div className="mt-4 flex items-center gap-2 border-t border-slate-100 pt-3">
              <button
                type="button"
                onClick={handleExportModelJson}
                className="flex flex-1 items-center justify-center gap-1.5 rounded border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" />
                Export JSON
              </button>
              <button
                type="button"
                onClick={() => importJsonRef.current?.click()}
                className="flex flex-1 items-center justify-center gap-1.5 rounded border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Upload className="h-3.5 w-3.5" />
                Import JSON
              </button>
              <input
                ref={importJsonRef}
                type="file"
                accept="application/json"
                onChange={(e) => {
                  handleImportModelJson(e.target.files?.[0]);
                  e.target.value = '';
                }}
                className="hidden"
              />
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
