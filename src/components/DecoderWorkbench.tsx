import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Check,
  CircleDot,
  Copy,
  Crosshair,
  FlipHorizontal2,
  Pause,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
  Square,
  Upload,
  Video,
  Volume2,
  VolumeX,
} from 'lucide-react';
import type { NormalizedLandmark } from '@mediapipe/tasks-vision';
import { detectFaceSafe, getFaceLandmarker } from '../ml/faceLandmarkerService';
import {
  drawLipOverlay,
  extractMouthFeatures,
  type MouthTelemetry,
} from '../ml/mouthFeatures';
import {
  classifyMouthFrame,
  SpeakerBaselineTracker,
  type ModelMode,
  type TrainedMLPModel,
  type VisemePrediction,
} from '../ml/visemeClassifier';
import {
  DynamicPhonemeModel,
  type PhonemePrediction,
} from '../ml/phonemeModel';
import {
  TemporalLipDecoder,
  type DecoderSnapshot,
} from '../ml/lipDecoder';
import type { VisemeClassDef } from '../ml/visemeDefinitions';

interface DecoderWorkbenchProps {
  visemes: VisemeClassDef[];
  modelMode: ModelMode;
  onChangeModelMode: (mode: ModelMode) => void;
  customModel: TrainedMLPModel | null;
  cameraActive: boolean;
  onToggleCamera: () => void;
  onStopCamera: () => void;
  liveStream: MediaStream | null;
  onGoToTrainer: () => void;
}

const INITIAL_SNAPSHOT: DecoderSnapshot = {
  tokens: [],
  plainLettersText: '',
  phoneticsText: '',
  smoothedProbs: {},
  currentViseme: null,
  currentPhoneme: null,
  currentConfidence: 0,
};

export function DecoderWorkbench({
  visemes,
  modelMode,
  onChangeModelMode,
  customModel,
  cameraActive,
  onToggleCamera,
  onStopCamera,
  liveStream,
  onGoToTrainer,
}: DecoderWorkbenchProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const roiCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const videoUrlRef = useRef<string | null>(null);

  const baselineRef = useRef<SpeakerBaselineTracker>(new SpeakerBaselineTracker());
  const phonemeModelRef = useRef<DynamicPhonemeModel>(new DynamicPhonemeModel(visemes));
  const decoderRef = useRef<TemporalLipDecoder>(new TemporalLipDecoder(visemes));
  const liveStartTsRef = useRef<number>(0);
  const rafRef = useRef<number | null>(null);

  // Film & Send recorder state
  const filmVideoRef = useRef<HTMLVideoElement | null>(null);
  const filmStreamRef = useRef<MediaStream | null>(null);
  const filmRecorderRef = useRef<MediaRecorder | null>(null);
  const filmChunksRef = useRef<Blob[]>([]);
  const filmTimerRef = useRef<number | null>(null);

  const [showFilmModal, setShowFilmModal] = useState(false);
  const [filmRecording, setFilmRecording] = useState(false);
  const [filmSeconds, setFilmSeconds] = useState(0);
  const [filmError, setFilmError] = useState<string | null>(null);

  const [sourceType, setSourceType] = useState<'none' | 'upload' | 'camera'>('none');
  const [videoName, setVideoName] = useState<string>('');
  const [videoError, setVideoError] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [mirrorCamera, setMirrorCamera] = useState(true);

  // Live stream quick clip recorder
  const streamRecorderRef = useRef<MediaRecorder | null>(null);
  const streamChunksRef = useRef<Blob[]>([]);
  const [isRecordingClip, setIsRecordingClip] = useState(false);

  const [modelReady, setModelReady] = useState(false);
  const [modelLoading, setModelLoading] = useState(true);
  const [modelError, setModelError] = useState<string | null>(null);
  const [faceDetected, setFaceDetected] = useState(false);
  const [calibratedFlash, setCalibratedFlash] = useState(false);

  const [sensitivity, setSensitivity] = useState(0.6);
  const [showContours, setShowContours] = useState(true);
  const [showCalipers, setShowCalipers] = useState(true);
  const [showRoiBox, setShowRoiBox] = useState(true);
  const [letterSpacingMode, setLetterSpacingMode] = useState<'chunks' | 'spaced'>('chunks');

  const [telemetry, setTelemetry] = useState<MouthTelemetry | null>(null);
  const [prediction, setPrediction] = useState<VisemePrediction | null>(null);
  const [phonemePred, setPhonemePred] = useState<PhonemePrediction | null>(null);
  const [snapshot, setSnapshot] = useState<DecoderSnapshot>(INITIAL_SNAPSHOT);
  const [copiedType, setCopiedType] = useState<'letters' | 'phonetics' | null>(null);
  const latestFeaturesRef = useRef<number[] | null>(null);

  const settingsRef = useRef({
    visemes,
    modelMode,
    customModel,
    sensitivity,
    showContours,
    showCalipers,
    showRoiBox,
    mirror: false,
    sourceType: 'none' as 'none' | 'upload' | 'camera',
  });

  useEffect(() => {
    settingsRef.current = {
      visemes,
      modelMode,
      customModel,
      sensitivity,
      showContours,
      showCalipers,
      showRoiBox,
      mirror: sourceType === 'camera' && mirrorCamera,
      sourceType,
    };
    decoderRef.current.updateClasses(visemes);
    phonemeModelRef.current.syncCustomVisemes(visemes);
  }, [
    visemes,
    modelMode,
    customModel,
    sensitivity,
    showContours,
    showCalipers,
    showRoiBox,
    sourceType,
    mirrorCamera,
  ]);

  // Preload unified MediaPipe FaceLandmarker on mount
  useEffect(() => {
    let mounted = true;
    setModelLoading(true);
    getFaceLandmarker()
      .then(() => {
        if (mounted) {
          setModelReady(true);
          setModelLoading(false);
          setModelError(null);
        }
      })
      .catch((err) => {
        if (mounted) {
          setModelLoading(false);
          setModelError(err instanceof Error ? err.message : 'Failed to initialize MediaPipe model.');
        }
      });
    return () => {
      mounted = false;
    };
  }, []);

  // Sync live camera stream cleanly
  useEffect(() => {
    const video = videoRef.current;
    if (cameraActive && liveStream) {
      setVideoError(null);
      setSourceType('camera');
      decoderRef.current.reset();
      phonemeModelRef.current.reset();
      baselineRef.current.reset();
      setSnapshot(INITIAL_SNAPSHOT);
      liveStartTsRef.current = performance.now();
      if (video) {
        video.srcObject = liveStream;
        video.removeAttribute('src');
        video.muted = true;
        video.play().catch(() => {});
        setIsPlaying(true);
      }
    } else if (!cameraActive && sourceType === 'camera') {
      if (video) {
        video.srcObject = null;
      }
      setSourceType(videoUrlRef.current ? 'upload' : 'none');
      setIsPlaying(false);
      setIsRecordingClip(false);
    }
  }, [cameraActive, liveStream, sourceType]);

  // Clean up object URL and film modal stream on unmount
  useEffect(() => {
    return () => {
      if (videoUrlRef.current) {
        URL.revokeObjectURL(videoUrlRef.current);
        videoUrlRef.current = null;
      }
      if (filmStreamRef.current) {
        filmStreamRef.current.getTracks().forEach((t) => t.stop());
      }
      if (filmTimerRef.current) {
        window.clearInterval(filmTimerRef.current);
      }
    };
  }, []);

  const drawMouthRoiZoom = useCallback(
    (
      video: HTMLVideoElement,
      landmarks: NormalizedLandmark[],
      lipBounds: { minX: number; minY: number; maxX: number; maxY: number },
      mirror: boolean,
      activeColor: string
    ) => {
      const roiCanvas = roiCanvasRef.current;
      if (!roiCanvas || !video.videoWidth || !video.videoHeight) return;
      const ctx = roiCanvas.getContext('2d');
      if (!ctx) return;

      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const boxW = Math.max(4, (lipBounds.maxX - lipBounds.minX) * vw);
      const boxH = Math.max(4, (lipBounds.maxY - lipBounds.minY) * vh);
      const cx = (lipBounds.minX + lipBounds.maxX) * 0.5 * vw;
      const cy = (lipBounds.minY + lipBounds.maxY) * 0.5 * vh;

      const cropW = Math.min(vw, Math.max(boxW * 1.85, 64));
      const cropH = Math.min(vh, Math.max(cropW * 0.62, boxH * 2.3));
      const sx = Math.max(0, Math.min(vw - cropW, cx - cropW / 2));
      const sy = Math.max(0, Math.min(vh - cropH, cy - cropH / 2));

      if (cropW <= 1 || cropH <= 1) return;

      ctx.clearRect(0, 0, roiCanvas.width, roiCanvas.height);
      ctx.save();
      if (mirror) {
        ctx.translate(roiCanvas.width, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(video, sx, sy, cropW, cropH, 0, 0, roiCanvas.width, roiCanvas.height);
      ctx.restore();

      const mapped = landmarks.map((lm) => ({
        x: (lm.x * vw - sx) / cropW,
        y: (lm.y * vh - sy) / cropH,
        z: lm.z,
        visibility: lm.visibility,
      }));
      drawLipOverlay(ctx, mapped, roiCanvas.width, roiCanvas.height, {
        mirror,
        showCalipers: false,
        showRoiBox: false,
        activeColor,
      });
    },
    []
  );

  const processSingleFrame = useCallback(
    async (pushToDecoder: boolean) => {
      const video = videoRef.current;
      const canvas = overlayCanvasRef.current;
      if (!video || !canvas || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
        return;
      }

      const rect = video.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      if (canvas.width !== Math.round(rect.width) || canvas.height !== Math.round(rect.height)) {
        canvas.width = Math.round(rect.width);
        canvas.height = Math.round(rect.height);
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const result = await detectFaceSafe(video);
      if (!result) return;

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const landmarks = result.faceLandmarks?.[0];
      const blendshapes = result.faceBlendshapes?.[0];

      if (!landmarks) {
        setFaceDetected(false);
        return;
      }

      const extracted = extractMouthFeatures(landmarks, blendshapes);
      if (!extracted) {
        setFaceDetected(false);
        return;
      }

      setFaceDetected(true);
      latestFeaturesRef.current = extracted.features;

      const {
        visemes: curVisemes,
        modelMode: curMode,
        customModel: curCustom,
        sensitivity: curSens,
        showContours: contours,
        showCalipers: calipers,
        showRoiBox: roiBox,
        mirror,
        sourceType: curSource,
      } = settingsRef.current;

      const logicalMs =
        curSource === 'camera'
          ? performance.now() - liveStartTsRef.current
          : video.currentTime * 1000;

      // Model 1: Static Mouth-Shape Viseme Classifier (self-calibrating)
      const pred = classifyMouthFrame(
        extracted.features,
        curVisemes,
        curMode,
        curCustom,
        baselineRef.current
      );
      setTelemetry(extracted.telemetry);
      setPrediction(pred);

      // Model 2: Dynamic Kinematic & Phonotactic Phoneme Model
      const phPred = phonemeModelRef.current.predict(logicalMs, extracted.features, pred);
      setPhonemePred(phPred);

      if (pushToDecoder) {
        const snap = decoderRef.current.pushFrame(logicalMs, pred, phPred, curSens);
        if (snap.tokens.length > 0) {
          phonemeModelRef.current.setLastEmittedPhoneme(
            snap.tokens[snap.tokens.length - 1].phonemeId
          );
        }
        setSnapshot(snap);
      }

      // Aspect-fit video coordinates inside canvas
      const videoAspect = video.videoWidth / video.videoHeight;
      const boxAspect = canvas.width / canvas.height;
      let renderW = canvas.width;
      let renderH = canvas.height;
      let offsetX = 0;
      let offsetY = 0;
      if (videoAspect > boxAspect) {
        renderW = canvas.width;
        renderH = canvas.width / videoAspect;
        offsetY = (canvas.height - renderH) * 0.5;
      } else {
        renderH = canvas.height;
        renderW = canvas.height * videoAspect;
        offsetX = (canvas.width - renderW) * 0.5;
      }

      if (contours) {
        ctx.save();
        ctx.translate(offsetX, offsetY);
        drawLipOverlay(ctx, landmarks, renderW, renderH, {
          mirror,
          showCalipers: calipers,
          showRoiBox: roiBox,
          activeColor: pred.viseme.color,
        });
        ctx.restore();
      }

      drawMouthRoiZoom(video, landmarks, extracted.lipBounds, mirror, pred.viseme.color);
    },
    [drawMouthRoiZoom]
  );

  // Continuous detection loop while live camera or uploaded video is playing
  useEffect(() => {
    if (!modelReady || sourceType === 'none') return;

    let cancelled = false;
    let running = false;

    const tick = async () => {
      if (cancelled) return;
      const video = videoRef.current;
      if (video && (sourceType === 'camera' || (!video.paused && !video.ended))) {
        if (!running) {
          running = true;
          try {
            await processSingleFrame(true);
          } catch {
            // keep loop alive
          }
          running = false;
        }
        if (sourceType === 'upload' && video) {
          setCurrentTime(video.currentTime);
        }
      }
      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [modelReady, sourceType, processSingleFrame]);

  const loadVideoFile = useCallback(
    (file: File) => {
      setVideoError(null);
      if (cameraActive) {
        onStopCamera();
      }

      const prevUrl = videoUrlRef.current;
      const url = URL.createObjectURL(file);
      videoUrlRef.current = url;

      setVideoName(file.name);
      setSourceType('upload');
      decoderRef.current.reset();
      phonemeModelRef.current.reset();
      baselineRef.current.reset();
      setSnapshot(INITIAL_SNAPSHOT);
      setCurrentTime(0);
      setIsPlaying(false);

      const video = videoRef.current;
      if (video) {
        video.srcObject = null;
        video.src = url;
        video.muted = isMuted;
        video.playbackRate = playbackRate;
        video.load();
        // Auto-start decoding right after load
        video
          .play()
          .then(() => {
            setIsPlaying(true);
          })
          .catch(() => {
            // If browser blocks unmuted autoplay, retry muted
            video.muted = true;
            setIsMuted(true);
            video
              .play()
              .then(() => setIsPlaying(true))
              .catch(() => {});
          });
      }

      if (prevUrl) {
        setTimeout(() => URL.revokeObjectURL(prevUrl), 500);
      }
    },
    [cameraActive, isMuted, onStopCamera, playbackRate]
  );

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) loadVideoFile(file);
    e.target.value = '';
  };

  // Dedicated Film & Send Camera Modal Handlers
  const closeFilmModal = useCallback(() => {
    if (filmTimerRef.current) {
      window.clearInterval(filmTimerRef.current);
      filmTimerRef.current = null;
    }
    if (filmRecorderRef.current && filmRecorderRef.current.state !== 'inactive') {
      try {
        filmRecorderRef.current.stop();
      } catch {
        // ignore
      }
    }
    if (filmStreamRef.current) {
      filmStreamRef.current.getTracks().forEach((t) => t.stop());
      filmStreamRef.current = null;
    }
    setFilmRecording(false);
    setFilmSeconds(0);
    setShowFilmModal(false);
  }, []);

  const openFilmModal = async () => {
    setFilmError(null);
    if (cameraActive) onStopCamera();
    if (!navigator.mediaDevices?.getUserMedia) {
      setFilmError('Camera recording is unavailable in this browser.');
      setShowFilmModal(true);
      return;
    }
    setShowFilmModal(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      filmStreamRef.current = stream;
      setTimeout(() => {
        if (filmVideoRef.current) {
          filmVideoRef.current.srcObject = stream;
          filmVideoRef.current.play().catch(() => {});
        }
      }, 40);
    } catch (err) {
      setFilmError(
        err instanceof Error
          ? `Could not open camera: ${err.message}`
          : 'Camera permission denied.'
      );
    }
  };

  const toggleFilmRecording = () => {
    const stream = filmStreamRef.current;
    if (!stream) return;

    if (filmRecording && filmRecorderRef.current) {
      filmRecorderRef.current.stop();
      return;
    }

    try {
      filmChunksRef.current = [];
      const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
        ? 'video/webm;codecs=vp9'
        : MediaRecorder.isTypeSupported('video/webm')
          ? 'video/webm'
          : '';
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) filmChunksRef.current.push(ev.data);
      };
      recorder.onstop = () => {
        if (filmTimerRef.current) {
          window.clearInterval(filmTimerRef.current);
          filmTimerRef.current = null;
        }
        const blobType = recorder.mimeType || 'video/webm';
        const blob = new Blob(filmChunksRef.current, { type: blobType });
        const ext = blobType.includes('mp4') ? 'mp4' : 'webm';
        const file = new File([blob], `filmed_selfie_${Date.now()}.${ext}`, {
          type: blobType,
        });
        if (filmStreamRef.current) {
          filmStreamRef.current.getTracks().forEach((t) => t.stop());
          filmStreamRef.current = null;
        }
        setFilmRecording(false);
        setShowFilmModal(false);
        if (blob.size > 0) {
          loadVideoFile(file);
        }
      };
      filmRecorderRef.current = recorder;
      recorder.start(200);
      setFilmRecording(true);
      setFilmSeconds(0);
      filmTimerRef.current = window.setInterval(() => {
        setFilmSeconds((s) => s + 1);
      }, 1000);
    } catch (err) {
      setFilmError(err instanceof Error ? err.message : 'Unable to start video recording.');
    }
  };

  const togglePlayPause = () => {
    const video = videoRef.current;
    if (!video || sourceType !== 'upload') return;
    if (video.paused || video.ended) {
      if (video.ended) {
        decoderRef.current.reset();
        phonemeModelRef.current.reset();
        setSnapshot(INITIAL_SNAPSHOT);
        video.currentTime = 0;
      }
      video.playbackRate = playbackRate;
      video.play().catch(() => {});
      setIsPlaying(true);
    } else {
      video.pause();
      setIsPlaying(false);
    }
  };

  const handleRestartDecode = () => {
    const video = videoRef.current;
    decoderRef.current.reset();
    phonemeModelRef.current.reset();
    setSnapshot(INITIAL_SNAPSHOT);
    if (sourceType === 'upload' && video) {
      video.currentTime = 0;
      video.playbackRate = playbackRate;
      video.play().catch(() => {});
      setIsPlaying(true);
    } else if (sourceType === 'camera') {
      liveStartTsRef.current = performance.now();
    }
  };

  const stepFrame = (deltaSeconds: number) => {
    const video = videoRef.current;
    if (!video || sourceType !== 'upload') return;
    video.pause();
    setIsPlaying(false);
    const next = Math.max(0, Math.min(video.duration || 0, video.currentTime + deltaSeconds));
    video.currentTime = next;
    setCurrentTime(next);
  };

  const handleSeek = (val: number) => {
    const video = videoRef.current;
    if (!video || sourceType !== 'upload') return;
    video.currentTime = val;
    setCurrentTime(val);
  };

  const handleStartStopClipRecord = () => {
    if (!liveStream) return;
    if (isRecordingClip && streamRecorderRef.current) {
      streamRecorderRef.current.stop();
      setIsRecordingClip(false);
      return;
    }

    try {
      streamChunksRef.current = [];
      const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
        ? 'video/webm;codecs=vp9'
        : 'video/webm';
      const recorder = new MediaRecorder(liveStream, { mimeType });
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) streamChunksRef.current.push(ev.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(streamChunksRef.current, { type: mimeType });
        const file = new File([blob], `selfie_clip_${Date.now()}.webm`, { type: mimeType });
        loadVideoFile(file);
      };
      streamRecorderRef.current = recorder;
      recorder.start(200);
      setIsRecordingClip(true);
    } catch {
      setIsRecordingClip(false);
    }
  };

  const handleCalibrateNeutral = () => {
    if (!latestFeaturesRef.current) return;
    baselineRef.current.update(latestFeaturesRef.current, true);
    setCalibratedFlash(true);
    setTimeout(() => setCalibratedFlash(false), 1200);
  };

  const copyOutput = (kind: 'letters' | 'phonetics') => {
    const text =
      kind === 'letters'
        ? letterSpacingMode === 'spaced'
          ? snapshot.tokens.map((t) => t.letter).join(' ')
          : snapshot.plainLettersText
        : snapshot.phoneticsText;
    if (!text) return;
    navigator.clipboard.writeText(text).then(() => {
      setCopiedType(kind);
      setTimeout(() => setCopiedType(null), 1600);
    });
  };

  const formattedPlainLetters =
    letterSpacingMode === 'spaced'
      ? snapshot.tokens
          .reduce<string[]>((acc, tok, idx) => {
            if (idx > 0 && tok.wordGroup !== snapshot.tokens[idx - 1].wordGroup) {
              acc.push('·');
            }
            acc.push(tok.letter);
            return acc;
          }, [])
          .join(' ')
      : snapshot.plainLettersText;

  return (
    <div className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6">
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[348px_minmax(0,1fr)]">
        {/* Left Control & Dual-Model Telemetry Column */}
        <aside className="flex flex-col gap-4">
          {/* Input Source Panel: Upload File, Film Clip, Live Stream */}
          <section className="rounded-md border border-slate-200 bg-white p-4">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Video Input
              </h2>
              <span className="font-mono text-[11px] text-slate-500">
                {sourceType === 'camera'
                  ? 'Live Stream'
                  : sourceType === 'upload'
                    ? 'Video Clip'
                    : 'Idle'}
              </span>
            </div>

            <div className="mt-3 grid grid-cols-3 gap-1.5">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="flex flex-col items-center justify-center gap-1 rounded border border-slate-300 bg-white px-2 py-2 text-[11px] font-medium text-slate-800 transition-colors hover:bg-slate-50"
              >
                <Upload className="h-3.5 w-3.5 text-slate-600" />
                <span>Upload File</span>
              </button>
              <button
                type="button"
                onClick={openFilmModal}
                className="flex flex-col items-center justify-center gap-1 rounded border border-slate-300 bg-white px-2 py-2 text-[11px] font-medium text-slate-800 transition-colors hover:bg-slate-50"
              >
                <CircleDot className="h-3.5 w-3.5 text-cyan-700" />
                <span>Film &amp; Send</span>
              </button>
              <button
                type="button"
                onClick={onToggleCamera}
                className={`flex flex-col items-center justify-center gap-1 rounded border px-2 py-2 text-[11px] font-medium transition-colors ${
                  cameraActive
                    ? 'border-rose-300 bg-rose-50 text-rose-800 hover:bg-rose-100'
                    : 'border-cyan-600 bg-cyan-600 text-white hover:bg-cyan-700'
                }`}
              >
                <Camera className="h-3.5 w-3.5" />
                <span>{cameraActive ? 'Stop Live' : 'Live Stream'}</span>
              </button>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept="video/*,.mp4,.webm,.mov,.m4v"
              onChange={handleFileChange}
              className="hidden"
            />

            {sourceType === 'camera' && (
              <div className="mt-3 flex items-center justify-between gap-2 border-t border-slate-100 pt-3">
                <button
                  type="button"
                  onClick={() => setMirrorCamera((m) => !m)}
                  className="flex items-center gap-1.5 rounded border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  <FlipHorizontal2 className="h-3.5 w-3.5" />
                  {mirrorCamera ? 'Mirrored' : 'Unmirrored'}
                </button>
                <button
                  type="button"
                  onClick={handleStartStopClipRecord}
                  className={`flex items-center gap-1.5 rounded border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                    isRecordingClip
                      ? 'border-rose-300 bg-rose-50 text-rose-700'
                      : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  {isRecordingClip ? (
                    <>
                      <Square className="h-3 w-3 fill-rose-600 text-rose-600" />
                      Stop &amp; Send
                    </>
                  ) : (
                    <>
                      <CircleDot className="h-3.5 w-3.5 text-rose-600" />
                      Record Clip
                    </>
                  )}
                </button>
              </div>
            )}

            {sourceType === 'upload' && videoName && (
              <div className="mt-3 truncate border-t border-slate-100 pt-2.5 font-mono text-[11px] text-slate-500">
                Clip: {videoName}
              </div>
            )}
          </section>

          {/* Dual Model Live Inspector: Viseme + Dynamic Phoneme */}
          <section className="rounded-md border border-slate-200 bg-white p-4">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Dual-Model Inspector
              </h2>
              <span
                className={`font-mono text-[11px] font-medium ${
                  faceDetected ? 'text-emerald-700' : 'text-slate-400'
                }`}
              >
                {faceDetected ? '● Lip Lock' : '○ No Face'}
              </span>
            </div>

            <div className="mt-3 flex items-center gap-3">
              <div className="overflow-hidden rounded border border-slate-200 bg-slate-900">
                <canvas
                  ref={roiCanvasRef}
                  width={128}
                  height={80}
                  className="block h-[80px] w-[128px]"
                />
              </div>

              <div className="min-w-0 flex-1 space-y-1.5">
                <div>
                  <div className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
                    Viseme Posture
                  </div>
                  <div className="truncate text-xs font-semibold text-slate-900">
                    {prediction ? `${prediction.viseme.id} · ${prediction.viseme.name}` : 'Waiting'}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
                    Phoneme Model
                  </div>
                  <div className="flex items-center gap-2 font-mono text-xs">
                    <span className="font-bold text-cyan-700">
                      {phonemePred?.phoneme.letter || '—'}
                    </span>
                    <span className="text-slate-600">{phonemePred?.phoneme.ipa || '—'}</span>
                    <span className="text-[11px] text-slate-400">
                      {phonemePred?.kinematics.gestureType || ''}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            <div className="mt-3 flex items-center justify-between gap-2 border-t border-slate-100 pt-2.5">
              <button
                type="button"
                disabled={!faceDetected}
                onClick={handleCalibrateNeutral}
                className="flex items-center gap-1.5 rounded border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-45"
              >
                <Crosshair className="h-3 w-3 text-cyan-700" />
                {calibratedFlash ? 'Rest Pose Calibrated' : 'Calibrate Rest Pose'}
              </button>
              <span className="font-mono text-[10px] tabular-nums text-slate-400">
                Hold: {phonemePred ? `${Math.round(phonemePred.kinematics.holdMs)}ms` : '0ms'}
              </span>
            </div>

            {/* Side-by-Side Model Top-4 Probabilities */}
            <div className="mt-3 grid grid-cols-2 gap-3 border-t border-slate-100 pt-3">
              <div>
                <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  Model 1 · Visemes
                </div>
                <div className="space-y-1.5">
                  {(prediction?.topCandidates ?? []).slice(0, 4).map((cand) => (
                    <div key={cand.viseme.id} className="flex items-center gap-1.5 text-[11px]">
                      <span className="w-10 shrink-0 truncate font-mono font-medium text-slate-700">
                        {cand.viseme.id}
                      </span>
                      <div className="h-1.5 flex-1 overflow-hidden rounded-xs bg-slate-100">
                        <div
                          className="h-full transition-all duration-75"
                          style={{
                            width: `${Math.round(cand.probability * 100)}%`,
                            backgroundColor: cand.viseme.color,
                          }}
                        />
                      </div>
                      <span className="w-7 shrink-0 text-right font-mono tabular-nums text-slate-500">
                        {Math.round(cand.probability * 100)}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div>
                <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  Model 2 · Phonemes
                </div>
                <div className="space-y-1.5">
                  {(phonemePred?.topPhonemes ?? []).slice(0, 4).map((cand) => (
                    <div key={cand.phoneme.id} className="flex items-center gap-1.5 text-[11px]">
                      <span className="w-8 shrink-0 truncate font-mono font-semibold text-cyan-800">
                        {cand.phoneme.letter || '·'}
                      </span>
                      <div className="h-1.5 flex-1 overflow-hidden rounded-xs bg-slate-100">
                        <div
                          className="h-full transition-all duration-75"
                          style={{
                            width: `${Math.round(cand.probability * 100)}%`,
                            backgroundColor: cand.phoneme.color,
                          }}
                        />
                      </div>
                      <span className="w-7 shrink-0 text-right font-mono tabular-nums text-slate-500">
                        {Math.round(cand.probability * 100)}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Kinematic & Lip Geometry Readout */}
            <div className="mt-3 grid grid-cols-3 gap-2 border-t border-slate-100 pt-3">
              {[
                { label: 'Aperture', val: telemetry?.aperture },
                { label: 'Jaw Open', val: telemetry?.jawOpenBlend },
                { label: 'Pucker', val: telemetry?.pucker },
                { label: 'Stretch', val: telemetry?.smileStretch },
                { label: 'Lip Press', val: telemetry?.lipPress },
                { label: 'Open Vel', val: phonemePred?.kinematics.velAperture },
              ].map((m) => (
                <div key={m.label} className="rounded bg-slate-50 px-2 py-1.5">
                  <div className="text-[10px] uppercase tracking-wider text-slate-400">
                    {m.label}
                  </div>
                  <div className="font-mono text-xs font-semibold tabular-nums text-slate-800">
                    {m.val !== undefined && Number.isFinite(m.val) ? m.val.toFixed(2) : '0.00'}
                  </div>
                </div>
              ))}
            </div>
          </section>

          {/* ML Mode & Decoder Settings */}
          <section className="rounded-md border border-slate-200 bg-white p-4">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Classifier Weights
              </h2>
              <button
                type="button"
                onClick={onGoToTrainer}
                className="text-xs font-medium text-cyan-700 hover:underline whitespace-nowrap"
              >
                Train Custom →
              </button>
            </div>

            <div className="mt-2.5 flex flex-col gap-1.5">
              {(
                [
                  {
                    id: 'hybrid',
                    label: 'Base + Custom Fusion',
                    desc: customModel
                      ? `Blends self-calibrating viseme+phoneme + ${customModel.classOrder.length}-sound MLP`
                      : 'Active articulatory viseme + phoneme models',
                  },
                  {
                    id: 'base',
                    label: 'Base Dual Model',
                    desc: 'Open-source MediaPipe + dynamic phoneme kinematics',
                  },
                  {
                    id: 'custom',
                    label: 'Custom Trained MLP Only',
                    desc: customModel
                      ? `Your neural model (${customModel.sampleCount} samples, ${(customModel.accuracy * 100).toFixed(0)}% fit)`
                      : 'Train at least 2 mouth shapes first',
                  },
                ] as const
              ).map((opt) => {
                const disabled = opt.id === 'custom' && !customModel;
                const active = modelMode === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    disabled={disabled}
                    onClick={() => onChangeModelMode(opt.id)}
                    className={`rounded border px-3 py-2 text-left transition-colors ${
                      active
                        ? 'border-cyan-600 bg-cyan-50/60'
                        : disabled
                          ? 'cursor-not-allowed border-slate-100 bg-slate-50 opacity-55'
                          : 'border-slate-200 bg-white hover:bg-slate-50'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-slate-900">{opt.label}</span>
                      {active && (
                        <span className="font-mono text-[10px] font-medium uppercase text-cyan-700">
                          Active
                        </span>
                      )}
                    </div>
                    <p className="mt-0.5 text-[11px] leading-snug text-slate-500">{opt.desc}</p>
                  </button>
                );
              })}
            </div>

            <div className="mt-3.5 border-t border-slate-100 pt-3">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="sensitivity-slider" className="font-medium text-slate-700">
                  Transition Sensitivity
                </label>
                <span className="font-mono tabular-nums text-slate-600">
                  {Math.round(sensitivity * 100)}%
                </span>
              </div>
              <input
                id="sensitivity-slider"
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                value={sensitivity}
                onChange={(e) => setSensitivity(Number(e.target.value))}
                className="mt-1.5 w-full accent-cyan-600"
              />
            </div>

            <div className="mt-3 flex flex-wrap gap-2 border-t border-slate-100 pt-3">
              <button
                type="button"
                onClick={() => setShowContours((v) => !v)}
                className={`rounded border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                  showContours
                    ? 'border-cyan-600 bg-cyan-50 text-cyan-800'
                    : 'border-slate-200 text-slate-600 hover:bg-slate-50'
                }`}
              >
                Lip Contours
              </button>
              <button
                type="button"
                onClick={() => setShowCalipers((v) => !v)}
                className={`rounded border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                  showCalipers
                    ? 'border-cyan-600 bg-cyan-50 text-cyan-800'
                    : 'border-slate-200 text-slate-600 hover:bg-slate-50'
                }`}
              >
                Calipers
              </button>
              <button
                type="button"
                onClick={() => setShowRoiBox((v) => !v)}
                className={`rounded border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                  showRoiBox
                    ? 'border-cyan-600 bg-cyan-50 text-cyan-800'
                    : 'border-slate-200 text-slate-600 hover:bg-slate-50'
                }`}
              >
                ROI Box
              </button>
            </div>
          </section>
        </aside>

        {/* Main Viewport & Transcript Stage */}
        <main className="flex min-w-0 flex-col gap-4">
          <section className="overflow-hidden rounded-md border border-slate-200 bg-white">
            <div
              className="relative flex aspect-video max-h-[480px] w-full items-center justify-center bg-slate-950"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const file = e.dataTransfer.files?.[0];
                if (file && (file.type.startsWith('video/') || /\.(mp4|webm|mov|m4v)$/i.test(file.name))) {
                  loadVideoFile(file);
                }
              }}
            >
              <video
                ref={videoRef}
                playsInline
                muted={sourceType === 'camera' || isMuted}
                onLoadedMetadata={(e) => {
                  const v = e.currentTarget;
                  setDuration(Number.isFinite(v.duration) ? v.duration : 0);
                  setVideoError(null);
                  processSingleFrame(false);
                }}
                onError={() => {
                  if (sourceType === 'upload') {
                    setVideoError('Could not decode this video format. Try MP4 (H.264) or WebM, or use Film & Send.');
                  }
                }}
                onSeeked={() => {
                  const v = videoRef.current;
                  if (v) setCurrentTime(v.currentTime);
                  processSingleFrame(false);
                }}
                onEnded={() => {
                  setIsPlaying(false);
                  const v = videoRef.current;
                  if (v) {
                    setSnapshot(decoderRef.current.flush(v.duration * 1000));
                  }
                }}
                className={`h-full w-full object-contain ${
                  sourceType === 'camera' && mirrorCamera ? '-scale-x-100' : ''
                } ${sourceType === 'none' ? 'hidden' : 'block'}`}
              />

              <canvas
                ref={overlayCanvasRef}
                className="pointer-events-none absolute inset-0 h-full w-full"
              />

              {sourceType === 'none' && (
                <div className="flex max-w-lg flex-col items-center px-6 text-center">
                  <Video className="h-9 w-9 text-slate-500" />
                  <h2 className="mt-3 text-base font-semibold text-white">
                    Upload a selfie video, film yourself, or start live stream
                  </h2>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                    Dual-stage Viseme + Dynamic Phoneme models decode mouth contours and movement
                    velocities into raw English letters and closest IPA phonetics.
                  </p>
                  <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="flex items-center gap-2 rounded bg-white px-4 py-2 text-xs font-semibold text-slate-900 hover:bg-slate-100"
                    >
                      <Upload className="h-3.5 w-3.5" />
                      Upload Video
                    </button>
                    <button
                      type="button"
                      onClick={openFilmModal}
                      className="flex items-center gap-2 rounded border border-slate-600 bg-slate-800 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-700"
                    >
                      <CircleDot className="h-3.5 w-3.5 text-cyan-400" />
                      Film &amp; Send
                    </button>
                    <button
                      type="button"
                      onClick={onToggleCamera}
                      className="flex items-center gap-2 rounded bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500"
                    >
                      <Camera className="h-3.5 w-3.5" />
                      Live Stream
                    </button>
                  </div>
                </div>
              )}

              {modelLoading && (
                <div className="absolute left-3 top-3 rounded bg-slate-900/85 px-2.5 py-1 font-mono text-[11px] text-cyan-300">
                  Loading FaceLandmarker ML weights…
                </div>
              )}
              {(modelError || videoError) && (
                <div className="absolute left-3 top-3 max-w-md rounded bg-rose-950/90 px-3 py-1.5 font-mono text-[11px] text-rose-200">
                  {videoError || `Model error: ${modelError}`}
                </div>
              )}

              {/* Live Dual-Model HUD */}
              {sourceType !== 'none' && prediction && faceDetected && (
                <div className="pointer-events-none absolute bottom-3 left-3 flex items-center gap-3 rounded bg-slate-950/85 px-3 py-1.5 text-white backdrop-blur-xs">
                  <span className="font-mono text-lg font-bold text-cyan-300">
                    {phonemePred?.phoneme.letter || prediction.viseme.primaryLetter || '·'}
                  </span>
                  <div className="h-4 w-px bg-slate-700" />
                  <div className="font-mono text-xs text-slate-200">
                    {phonemePred?.phoneme.ipa || prediction.viseme.ipa}
                  </div>
                  <div className="font-mono text-[11px] text-slate-400">
                    {prediction.viseme.id}
                  </div>
                  <div className="font-mono text-[11px] tabular-nums text-slate-400">
                    {Math.round(prediction.confidence * 100)}%
                  </div>
                </div>
              )}
            </div>

            {/* Playback & Scrub Toolbar */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 bg-slate-50 px-4 py-2.5">
              <div className="flex items-center gap-1.5">
                {sourceType === 'upload' && (
                  <>
                    <button
                      type="button"
                      onClick={togglePlayPause}
                      className="flex items-center gap-1.5 rounded border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-100"
                    >
                      {isPlaying ? (
                        <>
                          <Pause className="h-3.5 w-3.5" /> Pause
                        </>
                      ) : (
                        <>
                          <Play className="h-3.5 w-3.5" /> Play
                        </>
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => stepFrame(-1 / 30)}
                      title="Step back 1 frame"
                      className="rounded border border-slate-200 bg-white p-1.5 text-slate-700 hover:bg-slate-100"
                    >
                      <SkipBack className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => stepFrame(1 / 30)}
                      title="Step forward 1 frame"
                      className="rounded border border-slate-200 bg-white p-1.5 text-slate-700 hover:bg-slate-100"
                    >
                      <SkipForward className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        const next = !isMuted;
                        setIsMuted(next);
                        if (videoRef.current) videoRef.current.muted = next;
                      }}
                      title={isMuted ? 'Unmute video' : 'Mute video'}
                      className="rounded border border-slate-200 bg-white p-1.5 text-slate-700 hover:bg-slate-100"
                    >
                      {isMuted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
                    </button>
                    <div className="ml-1 flex items-center rounded border border-slate-200 bg-white p-0.5">
                      {[0.25, 0.5, 1].map((spd) => (
                        <button
                          key={spd}
                          type="button"
                          onClick={() => {
                            setPlaybackRate(spd);
                            if (videoRef.current) videoRef.current.playbackRate = spd;
                          }}
                          className={`rounded px-2 py-0.5 font-mono text-[11px] tabular-nums transition-colors ${
                            playbackRate === spd
                              ? 'bg-slate-900 text-white'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          {spd}x
                        </button>
                      ))}
                    </div>
                  </>
                )}

                <button
                  type="button"
                  onClick={handleRestartDecode}
                  disabled={sourceType === 'none'}
                  className="flex items-center gap-1.5 rounded border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-40"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  {sourceType === 'upload' ? 'Decode from Start' : 'Clear Transcript'}
                </button>
              </div>

              {sourceType === 'upload' && duration > 0 && (
                <div className="flex min-w-[200px] flex-1 items-center gap-2.5">
                  <span className="font-mono text-[11px] tabular-nums text-slate-500">
                    {currentTime.toFixed(2)}s
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={duration}
                    step={0.01}
                    value={currentTime}
                    onChange={(e) => handleSeek(Number(e.target.value))}
                    className="w-full accent-cyan-600"
                  />
                  <span className="font-mono text-[11px] tabular-nums text-slate-500">
                    {duration.toFixed(2)}s
                  </span>
                </div>
              )}
            </div>
          </section>

          {/* Dual-Line Uncorrected Transcript Panel Beneath Video */}
          <section className="rounded-md border border-slate-200 bg-white p-5">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  Raw Lip-Read Output (Uncorrected)
                </h2>
                <p className="text-xs text-slate-500">
                  Direct letter &amp; phonetic stream fused from Viseme + Dynamic Phoneme models —
                  incomplete or non-dictionary bursts preserved verbatim.
                </p>
              </div>

              <div className="flex items-center rounded border border-slate-200 bg-slate-100 p-0.5">
                <button
                  type="button"
                  onClick={() => setLetterSpacingMode('chunks')}
                  className={`rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
                    letterSpacingMode === 'chunks'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Word Bursts
                </button>
                <button
                  type="button"
                  onClick={() => setLetterSpacingMode('spaced')}
                  className={`rounded px-2.5 py-1 text-[11px] font-medium transition-colors ${
                    letterSpacingMode === 'spaced'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Spaced Letters
                </button>
              </div>
            </div>

            <div className="mt-4 space-y-4">
              <div>
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[11px] font-medium uppercase tracking-wider text-slate-400">
                    Plain English Letters
                  </span>
                  <button
                    type="button"
                    onClick={() => copyOutput('letters')}
                    disabled={!formattedPlainLetters}
                    className="flex items-center gap-1 text-[11px] font-medium text-slate-500 hover:text-slate-900 disabled:opacity-35"
                  >
                    {copiedType === 'letters' ? (
                      <>
                        <Check className="h-3 w-3 text-emerald-600" /> Copied
                      </>
                    ) : (
                      <>
                        <Copy className="h-3 w-3" /> Copy
                      </>
                    )}
                  </button>
                </div>
                <div className="mt-1.5 min-h-[56px] rounded border border-slate-200 bg-slate-50 px-4 py-3 font-sans text-xl font-semibold tracking-wide text-slate-900">
                  {formattedPlainLetters || (
                    <span className="text-sm font-normal text-slate-400">
                      Decoded raw letters will appear here as lips move…
                    </span>
                  )}
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[11px] font-medium uppercase tracking-wider text-slate-400">
                    Closest Phonetics (IPA)
                  </span>
                  <button
                    type="button"
                    onClick={() => copyOutput('phonetics')}
                    disabled={!snapshot.phoneticsText}
                    className="flex items-center gap-1 text-[11px] font-medium text-slate-500 hover:text-slate-900 disabled:opacity-35"
                  >
                    {copiedType === 'phonetics' ? (
                      <>
                        <Check className="h-3 w-3 text-emerald-600" /> Copied
                      </>
                    ) : (
                      <>
                        <Copy className="h-3 w-3" /> Copy
                      </>
                    )}
                  </button>
                </div>
                <div className="mt-1.5 min-h-[48px] rounded border border-slate-200 bg-slate-50 px-4 py-2.5 font-mono text-base font-medium text-cyan-800">
                  {snapshot.phoneticsText || (
                    <span className="text-xs font-normal text-slate-400">
                      /p h o n e t i c   t r a n s c r i p t/
                    </span>
                  )}
                </div>
              </div>
            </div>

            <div className="mt-5 border-t border-slate-100 pt-4">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] font-medium uppercase tracking-wider text-slate-400">
                  Phoneme &amp; Viseme Sequence Tape · {snapshot.tokens.length} events
                </span>
                {sourceType === 'upload' && snapshot.tokens.length > 0 && (
                  <span className="text-[11px] text-slate-400">
                    Click any token to jump video to that mouth frame
                  </span>
                )}
              </div>

              {snapshot.tokens.length === 0 ? (
                <div className="mt-2 rounded border border-dashed border-slate-200 py-4 text-center font-mono text-xs text-slate-400">
                  No articulated lip events decoded yet.
                </div>
              ) : (
                <div className="mt-2 flex gap-1.5 overflow-x-auto pb-2">
                  {snapshot.tokens.map((tok) => (
                    <button
                      key={tok.id}
                      type="button"
                      onClick={() => {
                        if (sourceType === 'upload' && videoRef.current) {
                          videoRef.current.pause();
                          setIsPlaying(false);
                          const targetSec = tok.startMs / 1000;
                          videoRef.current.currentTime = targetSec;
                          setCurrentTime(targetSec);
                        }
                      }}
                      className="flex min-w-[78px] shrink-0 flex-col items-start rounded border border-slate-200 bg-white px-2.5 py-2 text-left transition-colors hover:border-cyan-500 hover:bg-cyan-50/40"
                    >
                      <div className="flex w-full items-center justify-between gap-2">
                        <span className="text-sm font-bold text-slate-900">{tok.letter}</span>
                        <span className="font-mono text-[10px] tabular-nums text-slate-500">
                          {Math.round(tok.confidence * 100)}%
                        </span>
                      </div>
                      <span className="mt-0.5 font-mono text-[11px] text-cyan-700">
                        {tok.ipa.replace(/\//g, '')}
                      </span>
                      <span className="mt-0.5 font-mono text-[10px] text-slate-400">
                        {tok.visemeId} · {(tok.startMs / 1000).toFixed(2)}s
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </section>
        </main>
      </div>

      {/* Film & Send Selfie Camera Recorder Modal */}
      {showFilmModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-4">
          <div className="w-full max-w-lg overflow-hidden rounded-md border border-slate-200 bg-white">
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Film Yourself &amp; Send to Decoder
                </h3>
                <p className="text-xs text-slate-500">
                  Record a selfie clip directly and send it straight to the lip-reading player.
                </p>
              </div>
              <button
                type="button"
                onClick={closeFilmModal}
                className="rounded px-2 py-1 text-xs font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-900"
              >
                Cancel
              </button>
            </div>

            <div className="relative aspect-video bg-slate-950">
              <video
                ref={filmVideoRef}
                playsInline
                muted
                className="h-full w-full -scale-x-100 object-contain"
              />
              {filmRecording && (
                <div className="absolute left-3 top-3 rounded bg-rose-600 px-2.5 py-1 font-mono text-xs font-semibold tabular-nums text-white">
                  REC 00:{String(filmSeconds).padStart(2, '0')}
                </div>
              )}
              {filmError && (
                <div className="absolute inset-0 flex items-center justify-center bg-slate-950/90 p-6 text-center text-xs text-rose-300">
                  {filmError}
                </div>
              )}
            </div>

            <div className="flex items-center justify-between border-t border-slate-200 bg-slate-50 px-5 py-3">
              <span className="font-mono text-xs text-slate-500">
                {filmRecording
                  ? 'Speak clearly facing the camera…'
                  : 'Press Start Recording when ready'}
              </span>
              <button
                type="button"
                disabled={Boolean(filmError)}
                onClick={toggleFilmRecording}
                className={`flex items-center gap-2 rounded px-4 py-2 text-xs font-semibold text-white transition-colors disabled:opacity-40 ${
                  filmRecording
                    ? 'bg-rose-600 hover:bg-rose-700'
                    : 'bg-cyan-600 hover:bg-cyan-700'
                }`}
              >
                {filmRecording ? (
                  <>
                    <Square className="h-3.5 w-3.5 fill-white" />
                    Stop &amp; Send to Decoder
                  </>
                ) : (
                  <>
                    <CircleDot className="h-3.5 w-3.5" />
                    Start Recording
                  </>
                )}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
