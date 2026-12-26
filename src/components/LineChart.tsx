import React, { useMemo, useState } from 'react';

export interface ChartSeries {
  id: string;
  label: string;
  color: string;
  dashed?: boolean;
  data: Array<{ x: number; y: number | null; xLabel?: string }>;
  formatValue?: (v: number) => string;
}

interface LineChartProps {
  title: string;
  subtitle?: string;
  series: ChartSeries[];
  height?: number;
  emptyText?: string;
  yMin?: number;
  yMax?: number;
  xLabelPrefix?: string;
}

export const LineChart: React.FC<LineChartProps> = ({
  title,
  subtitle,
  series,
  height = 188,
  emptyText = '等待数据采集…',
  yMin: forcedYMin,
  yMax: forcedYMax,
  xLabelPrefix = '',
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 560;
  const pad = { top: 14, right: 16, bottom: 26, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const { allX, yMin, yMax, hasPoints } = useMemo(() => {
    const xSet = new Set<number>();
    let minY = Infinity;
    let maxY = -Infinity;
    let count = 0;

    for (const s of series) {
      for (const p of s.data) {
        if (p.y != null && Number.isFinite(p.y)) {
          xSet.add(p.x);
          minY = Math.min(minY, p.y);
          maxY = Math.max(maxY, p.y);
          count += 1;
        }
      }
    }

    const sortedX = [...xSet].sort((a, b) => a - b);
    if (count === 0) {
      return { allX: sortedX, yMin: 0, yMax: 1, hasPoints: false };
    }

    let lo = forcedYMin !== undefined ? forcedYMin : minY;
    let hi = forcedYMax !== undefined ? forcedYMax : maxY;
    if (Math.abs(hi - lo) < 1e-9) {
      lo = lo === 0 ? 0 : lo * 0.9;
      hi = hi === 0 ? 1 : hi * 1.1;
    } else if (forcedYMin === undefined && forcedYMax === undefined) {
      const span = hi - lo;
      lo = Math.max(0, lo - span * 0.08);
      hi = hi + span * 0.08;
    }

    return { allX: sortedX, yMin: lo, yMax: hi, hasPoints: true };
  }, [series, forcedYMin, forcedYMax]);

  const xMin = allX.length > 0 ? allX[0] : 0;
  const xMax = allX.length > 1 ? allX[allX.length - 1] : xMin + 1;

  const toX = (x: number) =>
    allX.length <= 1 ? pad.left + plotW / 2 : pad.left + ((x - xMin) / (xMax - xMin)) * plotW;
  const toY = (y: number) => pad.top + (1 - (y - yMin) / Math.max(1e-9, yMax - yMin)) * plotH;

  const yTicks = [yMin, (yMin + yMax) / 2, yMax];

  const formatTick = (v: number) => {
    if (Math.abs(v) > 0 && Math.abs(v) < 0.001) return v.toExponential(1);
    if (Math.abs(v) < 1) return v.toFixed(3);
    if (Math.abs(v) < 100) return v.toFixed(2).replace(/\.00$/, '');
    return Math.round(v).toString();
  };

  const activeX = hoverIdx !== null && allX[hoverIdx] !== undefined ? allX[hoverIdx] : null;

  return (
    <div className="chart-panel">
      <div className="chart-head">
        <div>
          <h3 className="chart-title">{title}</h3>
          {subtitle && <span className="chart-sub">{subtitle}</span>}
        </div>
        <div className="chart-legend">
          {series.map((s) => {
            const latest = [...s.data].reverse().find((p) => p.y != null);
            const activePt =
              activeX !== null ? s.data.find((p) => p.x === activeX && p.y != null) : latest;
            const valText =
              activePt && activePt.y != null
                ? s.formatValue
                  ? s.formatValue(activePt.y)
                  : formatTick(activePt.y)
                : '—';
            return (
              <span key={s.id} className="chart-legend-item">
                <span
                  className={`chart-swatch ${s.dashed ? 'is-dashed' : ''}`}
                  style={{ borderColor: s.color, backgroundColor: s.dashed ? 'transparent' : s.color }}
                />
                <span>{s.label}</span>
                <strong className="mono">{valText}</strong>
              </span>
            );
          })}
        </div>
      </div>

      {!hasPoints ? (
        <div className="chart-empty" style={{ height }}>
          {emptyText}
        </div>
      ) : (
        <div
          className="chart-svg-wrap"
          onMouseLeave={() => setHoverIdx(null)}
          onMouseMove={(e) => {
            if (allX.length === 0) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * width;
            let best = 0;
            let bestDist = Infinity;
            for (let i = 0; i < allX.length; i++) {
              const d = Math.abs(toX(allX[i]) - relX);
              if (d < bestDist) {
                bestDist = d;
                best = i;
              }
            }
            setHoverIdx(best);
          }}
        >
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="chart-svg"
            role="img"
            aria-label={title}
            preserveAspectRatio="none"
          >
            {/* Horizontal grid lines */}
            {yTicks.map((t, idx) => {
              const y = toY(t);
              return (
                <g key={idx}>
                  <line
                    x1={pad.left}
                    y1={y}
                    x2={width - pad.right}
                    y2={y}
                    stroke="var(--border-subtle)"
                    strokeWidth="1"
                  />
                  <text
                    x={pad.left - 8}
                    y={y + 3.5}
                    textAnchor="end"
                    fill="var(--text-muted)"
                    fontSize="10.5"
                    fontFamily="var(--font-mono)"
                  >
                    {formatTick(t)}
                  </text>
                </g>
              );
            })}

            {/* X axis start / end labels */}
            {allX.length > 0 && (
              <>
                <text
                  x={pad.left}
                  y={height - 6}
                  textAnchor="start"
                  fill="var(--text-muted)"
                  fontSize="10.5"
                  fontFamily="var(--font-mono)"
                >
                  {xLabelPrefix}
                  {allX[0]}
                </text>
                {allX.length > 1 && (
                  <text
                    x={width - pad.right}
                    y={height - 6}
                    textAnchor="end"
                    fill="var(--text-muted)"
                    fontSize="10.5"
                    fontFamily="var(--font-mono)"
                  >
                    {xLabelPrefix}
                    {allX[allX.length - 1]}
                  </text>
                )}
              </>
            )}

            {/* Hover crosshair */}
            {activeX !== null && (
              <line
                x1={toX(activeX)}
                y1={pad.top}
                x2={toX(activeX)}
                y2={height - pad.bottom}
                stroke="var(--border-strong)"
                strokeDasharray="3 3"
                strokeWidth="1"
              />
            )}

            {/* Series paths & dots */}
            {series.map((s) => {
              const pts = s.data.filter((p) => p.y != null && Number.isFinite(p.y));
              if (pts.length === 0) return null;
              const d = pts
                .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(p.x).toFixed(1)} ${toY(p.y!).toFixed(1)}`)
                .join(' ');
              return (
                <g key={s.id}>
                  {pts.length > 1 && (
                    <path
                      d={d}
                      fill="none"
                      stroke={s.color}
                      strokeWidth="1.9"
                      strokeDasharray={s.dashed ? '5 4' : undefined}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  )}
                  {(pts.length <= 24 || activeX !== null) &&
                    pts.map((p, idx) => {
                      const isActive = activeX === p.x;
                      if (pts.length > 24 && !isActive) return null;
                      return (
                        <circle
                          key={idx}
                          cx={toX(p.x)}
                          cy={toY(p.y!)}
                          r={isActive ? 4 : 2.5}
                          fill={s.color}
                        />
                      );
                    })}
                </g>
              );
            })}
          </svg>
          {activeX !== null && (
            <div className="chart-hover-step mono">
              {xLabelPrefix}
              {activeX}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
