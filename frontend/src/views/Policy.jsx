export default function Policy({ policy: p }) {
  return (
    <div className="card">
      <h3>When should we retrain?</h3>
      <p>Drift on its own is a <b>warning</b>, not a trigger. Retraining costs compute, review time and risk, so the policy asks for evidence that the model is actually getting worse, unless drift is severe and labels have not arrived yet.</p>
      <table>
        <thead><tr><th style={{ width: 110 }}>Status</th><th>Rule</th></tr></thead>
        <tbody>
          <tr>
            <td><span className="pill RETRAIN">RETRAIN</span></td>
            <td>ROC-AUC ≥ {p.auc_retrain} below baseline<br />or ≥ {p.share_warn * 100}% of features drifted <b>and</b> ROC-AUC ≥ {p.auc_warn} down<br />or ≥ {p.share_retrain * 100}% of features drifted while labels have not arrived yet</td>
          </tr>
          <tr><td><span className="pill WARN">WARN</span></td><td>≥ {p.share_warn * 100}% of features drifted (PSI ≥ {p.psi}), or ROC-AUC ≥ {p.auc_warn} below baseline</td></tr>
          <tr><td><span className="pill OK">OK</span></td><td>Everything else</td></tr>
        </tbody>
      </table>
      <p className="note">Drift is measured per feature with the Population Stability Index (PSI). Thresholds live in <code>churn/config.py</code>.</p>
    </div>
  );
}
