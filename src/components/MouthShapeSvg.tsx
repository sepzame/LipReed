import type { VisemeClassDef } from '../ml/visemeDefinitions';

interface MouthShapeSvgProps {
  guide: VisemeClassDef['shapeGuide'];
  accentColor?: string;
  size?: number;
}

export function MouthShapeSvg({ guide, accentColor = '#0284C7', size = 64 }: MouthShapeSvgProps) {
  const cx = 50;
  const cy = 32;
  const rx = 28 * guide.rx;
  const ry = Math.max(1.5, 22 * guide.ry);
  const outerRx = Math.min(42, rx + 7);
  const outerRy = ry + 6.5;

  return (
    <svg
      width={size}
      height={Math.round(size * 0.64)}
      viewBox="0 0 100 64"
      className="shrink-0"
      aria-hidden="true"
    >
      {/* Subtle coordinate crosshair */}
      <line x1="6" y1={cy} x2="94" y2={cy} stroke="#E2E8F0" strokeWidth="1" />
      <line x1={cx} y1="4" x2={cx} y2="60" stroke="#E2E8F0" strokeWidth="1" />

      {/* Outer lip boundary */}
      <path
        d={`
          M ${cx - outerRx} ${cy}
          Q ${cx - outerRx * 0.45} ${cy - outerRy * 1.05}, ${cx - 4} ${cy - outerRy * 0.92}
          Q ${cx} ${cy - outerRy * 0.72}, ${cx + 4} ${cy - outerRy * 0.92}
          Q ${cx + outerRx * 0.45} ${cy - outerRy * 1.05}, ${cx + outerRx} ${cy}
          Q ${cx + outerRx * 0.5} ${cy + outerRy * 1.1}, ${cx} ${cy + outerRy * 1.08}
          Q ${cx - outerRx * 0.5} ${cy + outerRy * 1.1}, ${cx - outerRx} ${cy}
          Z
        `}
        fill="#F1F5F9"
        stroke={accentColor}
        strokeWidth="1.75"
      />

      {/* Inner oral cavity */}
      {guide.lipPress ? (
        <line
          x1={cx - rx}
          y1={cy}
          x2={cx + rx}
          y2={cy}
          stroke="#0F172A"
          strokeWidth="2.4"
          strokeLinecap="round"
        />
      ) : (
        <ellipse
          cx={cx}
          cy={cy}
          rx={rx}
          ry={ry}
          fill="#0F172A"
          stroke="#334155"
          strokeWidth="1"
        />
      )}

      {/* Upper teeth hint for labiodentals / sibilants / spread vowels */}
      {guide.teethTop && !guide.lipPress && (
        <path
          d={`M ${cx - rx * 0.78} ${cy - ry * 0.45} Q ${cx} ${cy - ry * 0.1}, ${cx + rx * 0.78} ${cy - ry * 0.45}`}
          fill="none"
          stroke="#FFFFFF"
          strokeWidth="2.2"
          strokeLinecap="round"
        />
      )}
    </svg>
  );
}
