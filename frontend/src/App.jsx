import { useCallback, useEffect, useState } from 'react';
import { API_URL, getJson, when } from './api.js';
import Dashboard from './views/Dashboard.jsx';
import Predict from './views/Predict.jsx';
import Models from './views/Models.jsx';
import Policy from './views/Policy.jsx';

const VIEWS = [
  ['dash', '▦', 'Dashboard'],
  ['predict', '◎', 'Predict'],
  ['models', '☰', 'Models & Versions'],
  ['policy', '⚠', 'Retraining Policy'],
];

export default function App() {
  const [view, setView] = useState('dash');
  const [data, setData] = useState(null);
  const [api, setApi] = useState('waking'); // waking | live | offline

  const loadLive = useCallback(
    () => getJson(`${API_URL}/dashboard/data`)
      .then((d) => { setData(d); setApi('live'); })
      .catch(() => setApi('offline')),
    [],
  );

  useEffect(() => {
    // Show the bundled snapshot at once, then swap in live data when the free API wakes up.
    getJson('snapshot.json').then((snap) => setData((current) => current || snap)).catch(() => {});
    loadLive();
  }, [loadLive]);

  const nav = VIEWS.map(([id, icon, label]) => (
    <a key={id} className={view === id ? 'on' : ''} onClick={() => setView(id)}>
      <span className="i">{icon}</span> {label}
    </a>
  ));

  return (
    <>
      <aside>
        <div className="logo"><div className="mark">⟳</div><b>Churn Monitor</b><small>Subscription Churn Prediction</small></div>
        <nav>{nav}</nav>
        <div className="side-foot">
          <a href={`${API_URL}/docs`} target="_blank" rel="noreferrer">API documentation ↗</a>
          <a href="https://github.com/Dinesh-0707/Mlops" target="_blank" rel="noreferrer">Source code ↗</a>
        </div>
      </aside>
      <div className="main">
        <div className="mobile-nav">{nav}</div>
        <div className="head">
          <h1>Churn Prediction</h1>
          <div className="sub">
            {api === 'live' && '● Connected to the live API'}
            {api === 'waking' && '○ Showing a saved snapshot while the API wakes up (free hosting, up to a minute)'}
            {api === 'offline' && '○ API unreachable: showing a saved snapshot'}
          </div>
          {data && (
            <div className="meta">
              <div style={{ maxWidth: 300 }}><small>Description</small><span>Predict which subscribers are likely to cancel (demo on synthetic data)</span></div>
              <div><small>Last Version</small><span>v1_{data.selected}</span></div>
              <div><small>Version First Seen</small><span>{when(data.model.trained_at)}</span></div>
              <div><small>Last Predict</small><span>{data.live.last_prediction ? when(data.live.last_prediction) : '–'}</span></div>
              <div><small>Total Predictions</small><span>{api === 'live' ? data.live.total_predictions.toLocaleString() : '–'}</span></div>
            </div>
          )}
        </div>
        {!data && <section className="view on">Loading…</section>}
        {data && (
          <>
            {/* views stay mounted so the form and slider keep their state between tabs */}
            <section className={`view ${view === 'dash' ? 'on' : ''}`}><Dashboard data={data} /></section>
            <section className={`view ${view === 'predict' ? 'on' : ''}`}><Predict onScored={loadLive} /></section>
            <section className={`view ${view === 'models' ? 'on' : ''}`}><Models data={data} /></section>
            <section className={`view ${view === 'policy' ? 'on' : ''}`}><Policy policy={data.policy} /></section>
          </>
        )}
      </div>
    </>
  );
}
