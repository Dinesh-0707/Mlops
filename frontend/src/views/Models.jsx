import { fmt } from '../api.js';

const COLUMNS = [['Val AUC', 'val_roc_auc'], ['Test AUC', 'test_roc_auc'], ['Test PR-AUC', 'test_pr_auc'], ['Test F1', 'test_f1'], ['Test precision', 'test_precision'], ['Test recall', 'test_recall']];

export default function Models({ data }) {
  const { model, selected } = data;
  const retrains = (data.simulation || []).filter((r) => r.managed_note);
  const facts = [
    ['Version', model.model_version], ['Algorithm', selected], ['Decision threshold', fmt(model.threshold, 2)],
    ['Training rows', model.n_train_rows.toLocaleString()], ['Churn rate (train)', `${(model.churn_rate * 100).toFixed(1)}%`],
    ['Data hash', model.data_hash], ['Baseline ROC-AUC (test)', fmt(model.baseline_roc_auc)],
  ];
  return (
    <>
      <div className="card">
        <h3>Model comparison</h3>
        <div className="tag" style={{ marginBottom: 8 }}>Stratified 5-fold CV on train, then validation and held-out test. Winner picked on validation ROC-AUC.</div>
        <table>
          <thead><tr><th>Model</th><th>CV AUC</th>{COLUMNS.map(([t]) => <th key={t}>{t}</th>)}</tr></thead>
          <tbody>
            {Object.entries(data.models).map(([name, m]) => (
              <tr key={name} className={name === selected ? 'hi' : ''}>
                <td><b>{name.replaceAll('_', ' ')}</b> {name === selected && <span className="pill OK">deployed</span>}</td>
                <td>{fmt(m.cv_roc_auc_mean)} ± {fmt(m.cv_roc_auc_std)}</td>
                {COLUMNS.map(([t, key]) => <td key={t}>{fmt(m[key])}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="grid g2" style={{ marginTop: 16 }}>
        <div className="card">
          <h3>Deployed version</h3>
          <table><tbody>{facts.map(([k, v]) => <tr key={k}><td className="tag">{k}</td><td><b>{v}</b></td></tr>)}</tbody></table>
        </div>
        <div className="card">
          <h3>Retrained versions (drift simulation)</h3>
          <table>
            <thead><tr><th>Retrained after</th><th>Original model at that week</th></tr></thead>
            <tbody>{retrains.map((r) => <tr key={r.week}><td>week {r.week}</td><td>{r.reasons}</td></tr>)}</tbody>
          </table>
        </div>
      </div>
    </>
  );
}
