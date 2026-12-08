// Small dependency-free SVG charts.
export const B1 = '#3d5fc4';
export const B2 = '#5fd0e0';

const Grid = ({ w, m, ticks, y, label }) => ticks.map((v) => (
  <g key={v}>
    <line x1={m.l} x2={w - m.r} y1={y(v)} y2={y(v)} stroke="#eef0f3" />
    <text x={m.l - 6} y={y(v) + 3} textAnchor="end">{label(v)}</text>
  </g>
));

export function LineChart({ weeks, series, refs = [], mark, selected, w = 640, h = 230 }) {
  const m = { l: 44, r: 14, t: 10, b: 26 };
  const all = series.flatMap((s) => s.values).concat(refs.map((r) => r.value));
  const lo = Math.floor(Math.min(...all) * 20 - 1) / 20;
  const hi = Math.ceil(Math.max(...all) * 20) / 20;
  const x = (i) => m.l + (i / (weeks.length - 1)) * (w - m.l - m.r);
  const y = (v) => m.t + ((hi - v) / (hi - lo)) * (h - m.t - m.b);
  const ticks = Array.from({ length: Math.round((hi - lo) / 0.05) + 1 }, (_, i) => +(lo + i * 0.05).toFixed(2));
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%">
      <Grid w={w} m={m} ticks={ticks} y={y} label={(v) => v.toFixed(2)} />
      {weeks.map((wk, i) => <text key={wk} x={x(i)} y={h - 8} textAnchor="middle">{wk}</text>)}
      {refs.map((r) => <line key={r.value} x1={m.l} x2={w - m.r} y1={y(r.value)} y2={y(r.value)} stroke={r.color} strokeDasharray={r.dash} />)}
      {mark && (
        <g>
          <line x1={x(mark.index)} x2={x(mark.index)} y1={m.t} y2={h - m.b} stroke="#1f2937" strokeDasharray="4 3" opacity=".7" />
          <text x={x(mark.index) + 5} y={m.t + 11} style={{ fill: '#1f2937', fontWeight: 600 }}>{mark.text}</text>
        </g>
      )}
      <rect x={x(selected) - 14} y={m.t} width="28" height={h - m.t - m.b} fill={B1} opacity=".08" />
      {series.map((s) => (
        <g key={s.color}>
          <polyline fill="none" stroke={s.color} strokeWidth="2.4" points={s.values.map((v, i) => `${x(i)},${y(v)}`).join(' ')} />
          {s.values.map((v, i) => <circle key={i} cx={x(i)} cy={y(v)} r={i === selected ? 5 : 3} fill={s.color} />)}
        </g>
      ))}
    </svg>
  );
}

export function GroupedBars({ series, labels, w = 360, h = 230 }) {
  const m = { l: 36, r: 8, t: 8, b: 24 };
  const max = Math.max(0.01, ...series.flat()) * 1.1;
  const bw = (w - m.l - m.r) / labels.length;
  const y = (v) => m.t + (h - m.t - m.b) * (1 - v / max);
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%">
      <Grid w={w} m={m} ticks={[0, 1, 2, 3, 4].map((i) => (max * i) / 4)} y={y} label={(v) => `${Math.round(v * 100)}%`} />
      {series.map((values, j) => values.map((v, i) => (
        <rect key={`${j}-${i}`} x={m.l + i * bw + bw * 0.12 + j * ((bw * 0.76) / series.length)} y={y(v)}
          width={(bw * 0.76) / series.length} height={h - m.b - y(v)} fill={[B1, B2][j]} />
      )))}
      {labels.map((l, i) => <text key={l} x={m.l + i * bw + bw / 2} y={h - 8} textAnchor="middle">{l}</text>)}
    </svg>
  );
}

export function WeekBars({ weeks, values, selected, refs = [], w = 420, h = 200 }) {
  const m = { l: 40, r: 10, t: 10, b: 26 };
  const max = Math.max(...values, ...refs.map((r) => r.value)) * 1.15 || 1;
  const bw = (w - m.l - m.r) / values.length;
  const y = (v) => m.t + (h - m.t - m.b) * (1 - v / max);
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%">
      <Grid w={w} m={m} ticks={[0, 1, 2, 3, 4].map((i) => (max * i) / 4)} y={y} label={(v) => `${Math.round(v * 100)}%`} />
      {values.map((v, i) => (
        <g key={weeks[i]}>
          <rect x={m.l + i * bw + bw * 0.15} y={y(v)} width={bw * 0.7} height={h - m.b - y(v)} fill={i === selected ? B1 : '#b9c6ee'} />
          <text x={m.l + i * bw + bw / 2} y={h - 8} textAnchor="middle">{weeks[i]}</text>
        </g>
      ))}
      {refs.map((r) => <line key={r.value} x1={m.l} x2={w - m.r} y1={y(r.value)} y2={y(r.value)} stroke={r.color} strokeDasharray="5 4" />)}
    </svg>
  );
}

export function MiniBars({ values, color, w = 170, h = 44 }) {
  const max = Math.max(0.01, ...values);
  const bw = w / values.length;
  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', maxWidth: 150, height: h }}>
      {values.map((v, i) => <rect key={i} x={i * bw + 1} y={h - ((h - 4) * v) / max} width={bw - 2} height={((h - 4) * v) / max} fill={color} />)}
    </svg>
  );
}
