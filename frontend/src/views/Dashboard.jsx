import { useEffect, useState } from 'react';
import { fmt } from '../api.js';
import { B1, B2, GroupedBars, LineChart, MiniBars, WeekBars } from '../charts.jsx';

const TILES = [['ROC-AUC', 'auc'], ['Precision', 'precision'], ['Recall', 'recall'], ['F1 score', 'f1']];
const Dot = ({ color }) => <span className="dot" style={{ background: color, marginLeft: 8 }} />;

export default function Dashboard({ data }) {
  const sim = data.simulation;
  const [week, setWeek] = useState(1);
  const [mode, setMode] = useState('static');
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing) return undefined;
    if (week >= sim.length) { setPlaying(false); return undefined; }
    const timer = setTimeout(() => setWeek((w) => w + 1), 900);
    return () => clearTimeout(timer);
  }, [playing, week, sim]);

  if (!sim) return <div className="card">No drift simulation found.</div>;

  const i = week - 1;
  const row = sim[i];
  const previous = sim[Math.max(0, i - 1)];
  const { policy } = data;
  const baseline = data.model.baseline_roc_auc;
  const detail = data.details?.[i];
  const status = row[`${mode}_status`];
  const drop = baseline - row[`${mode}_auc`];
  const first = sim.findIndex((r) => r.static_status === 'RETRAIN');
  const weeks = sim.map((r) => r.week);

  return (
    <>
      <div className="bar" style={{ padding: '0 0 16px' }}>
        <div className="ctl">📅 Production week
          <input type="range" min="1" max={sim.length} value={week} aria-label="Production week" onChange={(e) => { setPlaying(false); setWeek(+e.target.value); }} />
          <b>{week}</b>
        </div>
        <button className="btn ghost" onClick={() => { if (!playing) setWeek(1); setPlaying(!playing); }}>
          {playing ? '❚❚ Pause' : '▶ Replay drift'}
        </button>
        <div className="spacer" />
        <span className="tag">Serving model</span>
        <div className="seg">
          <button className={mode === 'static' ? 'on' : ''} onClick={() => setMode('static')}>Original (v1)</button>
          <button className={mode === 'managed' ? 'on' : ''} onClick={() => setMode('managed')}>Policy-managed</button>
        </div>
      </div>

      <div className="grid g4">
        {TILES.map(([title, key]) => {
          const value = row[`${mode}_${key}`];
          const delta = value - previous[`${mode}_${key}`];
          return (
            <div className="card tile" key={key}>
              <h3 style={{ textAlign: 'left' }}>{title}</h3>
              <div className="tag" style={{ textAlign: 'left' }}>Week {week} · {mode === 'static' ? 'original model' : 'policy-managed'}</div>
              <div className="v">{fmt(value)}</div>
              <div className="d">
                {week === 1 ? <span className="tag">first week</span>
                  : <span className={delta >= 0 ? 'up' : 'down'}>{delta >= 0 ? '▲' : '▼'} {Math.abs(delta).toFixed(3)} vs last week</span>}
              </div>
            </div>
          );
        })}
      </div>

      <div className="grid g32" style={{ marginTop: 16 }}>
        <div className="card">
          <h3>ROC-AUC over time</h3>
          <div className="tag"><Dot color={B1} />Original model, never retrained<Dot color={B2} />Policy-managed model<Dot color="#9ca3af" />Training baseline</div>
          <LineChart weeks={weeks} selected={i}
            series={[{ values: sim.map((r) => r.static_auc), color: B1 }, { values: sim.map((r) => r.managed_auc), color: B2 }]}
            refs={[{ value: baseline, color: '#9ca3af', dash: '5 4' }, { value: baseline - policy.auc_retrain, color: '#e0433a', dash: '2 3' }]}
            mark={first >= 0 ? { index: first, text: `retrain triggered · week ${sim[first].week}` } : null} />
        </div>
        <div className="card">
          <h3>Policy decision · week {week}</h3>
          <div style={{ margin: '10px 0' }}><span className={`pill ${status}`} style={{ fontSize: 15, padding: '4px 16px' }}>{status}</span></div>
          <div className="tag">Features drifted</div>
          <div className="gauge">
            <i style={{ width: `${row.drift_share * 100}%`, background: row.drift_share >= policy.share_retrain ? 'var(--red)' : row.drift_share >= policy.share_warn ? 'var(--amb)' : 'var(--grn)' }} />
          </div>
          <b>{Math.round(row.drift_share * 100)}%</b> <span className="tag">(warn ≥{policy.share_warn * 100}%, severe ≥{policy.share_retrain * 100}%)</span>
          <div className="tag" style={{ marginTop: 12 }}>ROC-AUC vs baseline {fmt(baseline)}</div>
          <b className={drop >= policy.auc_warn ? 'down' : 'up'}>{drop > 0 ? '−' : '+'}{Math.abs(drop).toFixed(3)}</b> <span className="tag">(retrain at −{policy.auc_retrain})</span>
          {mode === 'static' && row.reasons && <ul className="r">{row.reasons.split('; ').map((r) => <li key={r}>{r}</li>)}</ul>}
          {mode === 'managed' && row.managed_note && <p className="note">⟳ Model retrained after this week.</p>}
        </div>
      </div>

      {detail && (
        <div className="grid g23" style={{ marginTop: 16 }}>
          <div className="card">
            <h3>Prediction Distribution</h3>
            <div className="tag"><Dot color={B1} />Training<Dot color={B2} />Selected week</div>
            <GroupedBars series={[detail.pred_hist.reference, detail.pred_hist[mode]]} labels={detail.pred_hist.reference.map((_, k) => (k / 10).toFixed(1))} />
          </div>
          <div className="card">
            <h3>Top Drifted Features</h3>
            <div className="tag"><Dot color={B1} />Training<Dot color={B2} />Production (selected week)</div>
            <table>
              <thead><tr><th>Name</th><th>PSI</th><th>Training</th><th>Production</th></tr></thead>
              <tbody>
                {detail.features.slice(0, 6).map((f) => (
                  <tr key={f.name} className={f.drifted ? 'hi' : ''}>
                    <td><b>{f.name}</b></td>
                    <td><b className={f.psi >= policy.psi ? 'down' : ''}>{fmt(f.psi)}</b></td>
                    <td><MiniBars values={f.ref} color={B1} /></td>
                    <td><MiniBars values={f.cur} color={B2} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="grid g2" style={{ marginTop: 16 }}>
        <div className="card">
          <h3>Share of drifted features</h3><div className="tag">PSI ≥ {policy.psi} counts as drifted</div>
          <WeekBars weeks={weeks} selected={i} values={sim.map((r) => r.drift_share)}
            refs={[{ value: policy.share_warn, color: '#e59a0e' }, { value: policy.share_retrain, color: '#e0433a' }]} />
        </div>
        <div className="card">
          <h3>Churn rate in production</h3><div className="tag">Share of simulated customers who cancelled</div>
          <WeekBars weeks={weeks} selected={i} values={sim.map((r) => r.churn_rate)} />
        </div>
      </div>
    </>
  );
}
