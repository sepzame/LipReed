import type { NormalizedLandmark, Classifications } from '@mediapipe/tasks-vision';

// MediaPipe FaceMesh 478-point Lip & Reference Landmark Indices
export const OUTER_LIP_INDICES = [
  61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
];

export const INNER_LIP_INDICES = [
  78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
];

export interface MouthTelemetry {
  aperture: number; // innerHeight normalized
  width: number; // outerWidth normalized
  aspectRatio: number;
  roundness: number;
  jawDrop: number;
  protrusion: number;
  pucker: number;
  funnel: number;
  smileStretch: number;
  lipPress: number;
  rollLower: number;
  jawOpenBlend: number;
  mouthCloseBlend: number;
}

export interface ExtractedMouthFrame {
  features: number[];
  telemetry: MouthTelemetry;
  lipBounds: { minX: number; minY: number; maxX: number; maxY: number };
}

function dist2D(a: NormalizedLandmark, b: NormalizedLandmark): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

function polygonAreaAndPerimeter(points: NormalizedLandmark[]): { area: number; perimeter: number } {
  let area = 0;
  let perimeter = 0;
  const n = points.length;
  for (let i = 0; i < n; i++) {
    const p1 = points[i];
    const p2 = points[(i + 1) % n];
    area += p1.x * p2.y - p2.x * p1.y;
    perimeter += Math.hypot(p2.x - p1.x, p2.y - p1.y);
  }
  return { area: Math.abs(area) * 0.5, perimeter };
}

function getBlendshapeScore(blendshapes: Classifications | undefined, name: string): number {
  if (!blendshapes?.categories) return 0;
  const cat = blendshapes.categories.find((c) => c.categoryName === name);
  return cat ? cat.score : 0;
}

export function extractMouthFeatures(
  landmarks: NormalizedLandmark[],
  blendshapes?: Classifications
): ExtractedMouthFrame | null {
  if (!landmarks || landmarks.length < 468) return null;

  // Inter-ocular distance for scale invariance (outer eye corners: 33 & 263)
  const leftEye = landmarks[33];
  const rightEye = landmarks[263];
  const iod = Math.max(dist2D(leftEye, rightEye), 1e-4);

  // Key lip landmarks
  const leftCorner = landmarks[61];
  const rightCorner = landmarks[291];
  const innerLeft = landmarks[78];
  const innerRight = landmarks[308];

  const outerTop = landmarks[0];
  const outerBottom = landmarks[17];
  const innerTop = landmarks[13];
  const innerBottom = landmarks[14];

  // Additional vertical aperture points for robustness
  const innerTopLeft = landmarks[81];
  const innerBottomLeft = landmarks[178];
  const innerTopRight = landmarks[311];
  const innerBottomRight = landmarks[402];

  const avgInnerVert =
    (dist2D(innerTop, innerBottom) +
      dist2D(innerTopLeft, innerBottomLeft) +
      dist2D(innerTopRight, innerBottomRight)) /
    3;

  const innerHeight = avgInnerVert / iod;
  const innerWidth = dist2D(innerLeft, innerRight) / iod;
  const outerHeight = dist2D(outerTop, outerBottom) / iod;
  const outerWidth = dist2D(leftCorner, rightCorner) / iod;

  const aspectRatio = innerHeight / Math.max(innerWidth, 0.08);
  const outerAspect = outerHeight / Math.max(outerWidth, 0.08);

  const innerPts = INNER_LIP_INDICES.map((idx) => landmarks[idx]);
  const { area, perimeter } = polygonAreaAndPerimeter(innerPts);
  const mouthArea = area / (iod * iod);
  const lipRoundness = perimeter > 1e-5 ? Math.min(1, (4 * Math.PI * area) / (perimeter * perimeter)) : 0;

  const upperLipThickness = dist2D(outerTop, innerTop) / iod;
  const lowerLipThickness = dist2D(innerBottom, outerBottom) / iod;

  // Corner height relative to mid-lip line (positive = corners lifted / smiling)
  const midLipY = (innerTop.y + innerBottom.y) * 0.5;
  const avgCornerY = (leftCorner.y + rightCorner.y) * 0.5;
  const cornerLift = (midLipY - avgCornerY) / iod;

  // Chin (152) to Nose Tip (1) normalized by IOD
  const jawDrop = dist2D(landmarks[1], landmarks[152]) / iod;

  // Lip Z-protrusion relative to mouth corners (forward pucker pushes lips toward camera = smaller Z)
  const cornerZ = (leftCorner.z + rightCorner.z) * 0.5;
  const centerLipZ = (outerTop.z + outerBottom.z) * 0.5;
  const protrusionZ = (cornerZ - centerLipZ) / iod;

  // MediaPipe 52 ARKit blendshape neural outputs
  const jawOpen = getBlendshapeScore(blendshapes, 'jawOpen');
  const mouthClose = getBlendshapeScore(blendshapes, 'mouthClose');
  const mouthFunnel = getBlendshapeScore(blendshapes, 'mouthFunnel');
  const mouthPucker = getBlendshapeScore(blendshapes, 'mouthPucker');
  const mouthStretch =
    (getBlendshapeScore(blendshapes, 'mouthStretchLeft') +
      getBlendshapeScore(blendshapes, 'mouthStretchRight')) *
    0.5;
  const mouthSmile =
    (getBlendshapeScore(blendshapes, 'mouthSmileLeft') +
      getBlendshapeScore(blendshapes, 'mouthSmileRight')) *
    0.5;
  const mouthPress =
    (getBlendshapeScore(blendshapes, 'mouthPressLeft') +
      getBlendshapeScore(blendshapes, 'mouthPressRight')) *
    0.5;
  const mouthRollLower = getBlendshapeScore(blendshapes, 'mouthRollLower');
  const mouthRollUpper = getBlendshapeScore(blendshapes, 'mouthRollUpper');
  const mouthUpperUp =
    (getBlendshapeScore(blendshapes, 'mouthUpperUpLeft') +
      getBlendshapeScore(blendshapes, 'mouthUpperUpRight')) *
    0.5;
  const mouthLowerDown =
    (getBlendshapeScore(blendshapes, 'mouthLowerDownLeft') +
      getBlendshapeScore(blendshapes, 'mouthLowerDownRight')) *
    0.5;

  const features = [
    innerHeight,
    innerWidth,
    outerHeight,
    outerWidth,
    aspectRatio,
    outerAspect,
    mouthArea,
    lipRoundness,
    upperLipThickness,
    lowerLipThickness,
    cornerLift,
    jawDrop,
    protrusionZ,
    jawOpen,
    mouthClose,
    mouthFunnel,
    mouthPucker,
    mouthStretch,
    mouthSmile,
    mouthPress,
    mouthRollLower,
    mouthRollUpper,
    mouthUpperUp,
    mouthLowerDown,
  ];

  // Compute bounding box around outer lips
  let minX = 1,
    minY = 1,
    maxX = 0,
    maxY = 0;
  for (const idx of OUTER_LIP_INDICES) {
    const p = landmarks[idx];
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }

  return {
    features,
    telemetry: {
      aperture: innerHeight,
      width: outerWidth,
      aspectRatio,
      roundness: lipRoundness,
      jawDrop,
      protrusion: protrusionZ,
      pucker: mouthPucker,
      funnel: mouthFunnel,
      smileStretch: Math.max(mouthStretch, mouthSmile),
      lipPress: mouthPress,
      rollLower: mouthRollLower,
      jawOpenBlend: jawOpen,
      mouthCloseBlend: mouthClose,
    },
    lipBounds: { minX, minY, maxX, maxY },
  };
}

export function drawLipOverlay(
  ctx: CanvasRenderingContext2D,
  landmarks: NormalizedLandmark[],
  width: number,
  height: number,
  options: {
    mirror?: boolean;
    showCalipers?: boolean;
    showRoiBox?: boolean;
    activeColor?: string;
  } = {}
): void {
  const { mirror = false, showCalipers = true, showRoiBox = true, activeColor = '#06B6D4' } = options;

  const mapX = (x: number) => (mirror ? (1 - x) * width : x * width);
  const mapY = (y: number) => y * height;

  ctx.save();

  // Optional ROI box around mouth
  if (showRoiBox) {
    let minX = Infinity,
      minY = Infinity,
      maxX = -Infinity,
      maxY = -Infinity;
    for (const idx of OUTER_LIP_INDICES) {
      const px = mapX(landmarks[idx].x);
      const py = mapY(landmarks[idx].y);
      if (px < minX) minX = px;
      if (py < minY) minY = py;
      if (px > maxX) maxX = px;
      if (py > maxY) maxY = py;
    }
    const padX = (maxX - minX) * 0.28;
    const padY = (maxY - minY) * 0.45 + 6;
    const rx = minX - padX;
    const ry = minY - padY;
    const rw = maxX - minX + padX * 2;
    const rh = maxY - minY + padY * 2;

    ctx.strokeStyle = 'rgba(6, 182, 212, 0.55)';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([4, 4]);
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.setLineDash([]);

    // Corner ticks
    const tick = 8;
    ctx.strokeStyle = activeColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    // Top-left
    ctx.moveTo(rx, ry + tick);
    ctx.lineTo(rx, ry);
    ctx.lineTo(rx + tick, ry);
    // Top-right
    ctx.moveTo(rx + rw - tick, ry);
    ctx.lineTo(rx + rw, ry);
    ctx.lineTo(rx + rw, ry + tick);
    // Bottom-left
    ctx.moveTo(rx, ry + rh - tick);
    ctx.lineTo(rx, ry + rh);
    ctx.lineTo(rx + tick, ry + rh);
    // Bottom-right
    ctx.moveTo(rx + rw - tick, ry + rh);
    ctx.lineTo(rx + rw, ry + rh);
    ctx.lineTo(rx + rw, ry + rh - tick);
    ctx.stroke();
  }

  // Outer lip contour
  ctx.beginPath();
  OUTER_LIP_INDICES.forEach((idx, i) => {
    const px = mapX(landmarks[idx].x);
    const py = mapY(landmarks[idx].y);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.closePath();
  ctx.strokeStyle = activeColor;
  ctx.lineWidth = 2;
  ctx.stroke();

  // Inner lip cavity contour
  ctx.beginPath();
  INNER_LIP_INDICES.forEach((idx, i) => {
    const px = mapX(landmarks[idx].x);
    const py = mapY(landmarks[idx].y);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.closePath();
  ctx.fillStyle = 'rgba(6, 182, 212, 0.14)';
  ctx.fill();
  ctx.strokeStyle = '#FFFFFF';
  ctx.lineWidth = 1.4;
  ctx.stroke();

  // Caliper measurement lines (vertical inner aperture + horizontal width)
  if (showCalipers) {
    const top = landmarks[13];
    const bottom = landmarks[14];
    const left = landmarks[61];
    const right = landmarks[291];

    ctx.strokeStyle = 'rgba(245, 158, 11, 0.85)';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(mapX(top.x), mapY(top.y));
    ctx.lineTo(mapX(bottom.x), mapY(bottom.y));
    ctx.stroke();

    ctx.strokeStyle = 'rgba(14, 165, 233, 0.65)';
    ctx.beginPath();
    ctx.moveTo(mapX(left.x), mapY(left.y));
    ctx.lineTo(mapX(right.x), mapY(right.y));
    ctx.stroke();

    // Key landmark nodes
    const nodes = [61, 291, 13, 14, 0, 17];
    ctx.fillStyle = '#F59E0B';
    for (const idx of nodes) {
      ctx.beginPath();
      ctx.arc(mapX(landmarks[idx].x), mapY(landmarks[idx].y), 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  ctx.restore();
}

export function captureMouthThumbnail(
  source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
  lipBounds: { minX: number; minY: number; maxX: number; maxY: number },
  mirror = false
): string | undefined {
  try {
    const srcW =
      source instanceof HTMLVideoElement
        ? source.videoWidth
        : source instanceof HTMLImageElement
        ? source.naturalWidth
        : source.width;
    const srcH =
      source instanceof HTMLVideoElement
        ? source.videoHeight
        : source instanceof HTMLImageElement
        ? source.naturalHeight
        : source.height;
    if (!srcW || !srcH) return undefined;

    const boxW = (lipBounds.maxX - lipBounds.minX) * srcW;
    const boxH = (lipBounds.maxY - lipBounds.minY) * srcH;
    const cx = ((lipBounds.minX + lipBounds.maxX) * 0.5) * srcW;
    const cy = ((lipBounds.minY + lipBounds.maxY) * 0.5) * srcH;

    const cropW = Math.min(srcW, Math.max(boxW * 1.65, 48));
    const cropH = Math.min(srcH, Math.max(cropW * 0.66, boxH * 2.1));
    const sx = Math.max(0, Math.min(srcW - cropW, cx - cropW / 2));
    const sy = Math.max(0, Math.min(srcH - cropH, cy - cropH / 2));

    const canvas = document.createElement('canvas');
    canvas.width = 120;
    canvas.height = 80;
    const ctx = canvas.getContext('2d');
    if (!ctx) return undefined;

    if (mirror) {
      ctx.translate(canvas.width, 0);
      ctx.scale(-1, 1);
    }

    ctx.drawImage(source, sx, sy, cropW, cropH, 0, 0, canvas.width, canvas.height);

    return canvas.toDataURL('image/jpeg', 0.78);
  } catch {
    return undefined;
  }
}
