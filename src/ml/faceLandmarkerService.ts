import {
  FaceLandmarker,
  FilesetResolver,
  type FaceLandmarkerResult,
} from '@mediapipe/tasks-vision';

let landmarkerInstance: FaceLandmarker | null = null;
let landmarkerPromise: Promise<FaceLandmarker> | null = null;
let currentDelegate: 'GPU' | 'CPU' = 'GPU';
let monotonicTimestamp = 0;

// Reusable offscreen canvas to normalize video/image frames (prevents 4K/codec/WebGL crashes)
let offscreenCanvas: HTMLCanvasElement | null = null;

function getOffscreenCanvas(w: number, h: number): HTMLCanvasElement {
  if (!offscreenCanvas) {
    offscreenCanvas = document.createElement('canvas');
  }
  if (offscreenCanvas.width !== w || offscreenCanvas.height !== h) {
    offscreenCanvas.width = w;
    offscreenCanvas.height = h;
  }
  return offscreenCanvas;
}

async function createVisionFileset() {
  try {
    return await FilesetResolver.forVisionTasks('/mediapipe/wasm');
  } catch {
    return await FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
    );
  }
}

async function buildLandmarker(delegate: 'GPU' | 'CPU'): Promise<FaceLandmarker> {
  const vision = await createVisionFileset();
  const localModelPath = '/mediapipe/face_landmarker.task';
  const remoteModelPath =
    'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task';

  const makeOptions = (modelAssetPath: string, del: 'GPU' | 'CPU') => ({
    baseOptions: {
      modelAssetPath,
      delegate: del,
    },
    runningMode: 'VIDEO' as const,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: false,
    numFaces: 1,
    minFaceDetectionConfidence: 0.4,
    minFacePresenceConfidence: 0.4,
    minTrackingConfidence: 0.4,
  });

  try {
    const lm = await FaceLandmarker.createFromOptions(vision, makeOptions(localModelPath, delegate));
    currentDelegate = delegate;
    return lm;
  } catch {
    if (delegate === 'GPU') {
      const lm = await FaceLandmarker.createFromOptions(vision, makeOptions(localModelPath, 'CPU'));
      currentDelegate = 'CPU';
      return lm;
    }
    const lm = await FaceLandmarker.createFromOptions(vision, makeOptions(remoteModelPath, 'CPU'));
    currentDelegate = 'CPU';
    return lm;
  }
}

export async function getFaceLandmarker(): Promise<FaceLandmarker> {
  if (landmarkerInstance) return landmarkerInstance;
  if (!landmarkerPromise) {
    landmarkerPromise = buildLandmarker('GPU')
      .then((lm) => {
        landmarkerInstance = lm;
        return lm;
      })
      .catch((err) => {
        landmarkerPromise = null;
        throw err;
      });
  }
  return landmarkerPromise;
}

export async function getVideoFaceLandmarker(): Promise<FaceLandmarker> {
  return getFaceLandmarker();
}

/**
 * Safely runs FaceLandmarker on any HTMLVideoElement, HTMLImageElement, or HTMLCanvasElement.
 * Draws the input onto a bounded offscreen 2D canvas (max 640px) so 4K phone videos,
 * rotated MP4/MOV clips, or huge 12MP selfies never crash WASM/WebGL memory.
 */
export async function detectFaceSafe(
  source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement
): Promise<FaceLandmarkerResult | null> {
  let srcW = 0;
  let srcH = 0;

  if (source instanceof HTMLVideoElement) {
    if (source.readyState < 2 || source.videoWidth <= 0 || source.videoHeight <= 0) {
      return null;
    }
    srcW = source.videoWidth;
    srcH = source.videoHeight;
  } else if (source instanceof HTMLImageElement) {
    if (!source.complete || source.naturalWidth <= 0 || source.naturalHeight <= 0) {
      return null;
    }
    srcW = source.naturalWidth;
    srcH = source.naturalHeight;
  } else {
    if (source.width <= 0 || source.height <= 0) return null;
    srcW = source.width;
    srcH = source.height;
  }

  const maxDim = 640;
  const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
  const targetW = Math.max(64, Math.round(srcW * scale));
  const targetH = Math.max(64, Math.round(srcH * scale));

  const canvas = getOffscreenCanvas(targetW, targetH);
  const ctx = canvas.getContext('2d', { willReadFrequently: false });
  if (!ctx) return null;

  try {
    ctx.clearRect(0, 0, targetW, targetH);
    ctx.drawImage(source, 0, 0, targetW, targetH);
  } catch {
    return null;
  }

  const runDetect = (lm: FaceLandmarker) => {
    const now = Math.round(performance.now());
    monotonicTimestamp = Math.max(monotonicTimestamp + 1, now);
    return lm.detectForVideo(canvas, monotonicTimestamp);
  };

  try {
    const lm = await getFaceLandmarker();
    return runDetect(lm);
  } catch {
    // If GPU delegate failed at runtime on a specific video frame, switch permanently to CPU
    if (currentDelegate === 'GPU') {
      try {
        landmarkerInstance?.close();
      } catch {
        // ignore
      }
      landmarkerInstance = null;
      landmarkerPromise = buildLandmarker('CPU').then((lm) => {
        landmarkerInstance = lm;
        return lm;
      });
      try {
        const cpuLm = await landmarkerPromise;
        return runDetect(cpuLm);
      } catch {
        return null;
      }
    }
    return null;
  }
}
