import { useState } from 'react';
import { API_URL, getJson } from '../api.js';

const EXAMPLES = {
  risky: { tenure_months: 5, monthly_charges: 89.5, support_tickets_90d: 3, logins_30d: 4, num_products: 1, autopay: 0, contract_type: 'month-to-month', payment_method: 'electronic_check' },
  loyal: { tenure_months: 60, monthly_charges: 55, support_tickets_90d: 0, logins_30d: 25, num_products: 4, autopay: 1, contract_type: 'two-year', payment_method: 'credit_card' },
};
const NUMBERS = [
  ['tenure_months', 'Tenure (months)', { min: 0, max: 120 }],
  ['monthly_charges', 'Monthly charges ($)', { min: 0, step: '0.01' }],
  ['support_tickets_90d', 'Support tickets (90 days)', { min: 0 }],
  ['logins_30d', 'Logins (30 days)', { min: 0 }],
  ['num_products', 'Number of products', { min: 1, max: 20 }],
];
const SELECTS = [
  ['autopay', 'Autopay', [['1', 'Yes'], ['0', 'No']]],
  ['contract_type', 'Contract', [['month-to-month', 'Month-to-month'], ['one-year', 'One year'], ['two-year', 'Two years']]],
  ['payment_method', 'Payment method', [['credit_card', 'Credit card'], ['bank_transfer', 'Bank transfer'], ['electronic_check', 'Electronic check'], ['mailed_check', 'Mailed check']]],
];
const COLOURS = { high: 'var(--red)', medium: 'var(--amb)', low: 'var(--grn)' };

export default function Predict({ onScored }) {
  const [form, setForm] = useState(EXAMPLES.risky);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const set = (name) => (e) => setForm({ ...form, [name]: e.target.value });

  async function submit(e) {
    e.preventDefault();
    setBusy(true); setError(''); setResult(null);
    const body = { ...form };
    [...NUMBERS.map(([n]) => n), 'autopay'].forEach((n) => { body[n] = Number(body[n]); });
    try {
      setResult(await getJson(`${API_URL}/predict`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }));
      onScored();
    } catch (err) {
      setError(err instanceof TypeError ? 'Could not reach the API. It may still be waking up: try again in a minute.' : err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid g2">
      <div className="card">
        <h3>Score a customer</h3>
        <div className="tag" style={{ marginBottom: 12 }}>Calls <code>POST /predict</code> on the live API</div>
        <form onSubmit={submit}>
          <div className="form">
            {NUMBERS.map(([name, label, props]) => (
              <div key={name}><label htmlFor={name}>{label}</label><input id={name} type="number" required value={form[name]} onChange={set(name)} {...props} /></div>
            ))}
            {SELECTS.map(([name, label, options]) => (
              <div key={name}>
                <label htmlFor={name}>{label}</label>
                <select id={name} value={form[name]} onChange={set(name)}>{options.map(([v, text]) => <option key={v} value={v}>{text}</option>)}</select>
              </div>
            ))}
          </div>
          <div style={{ display: 'flex', gap: 8, marginTop: 14, flexWrap: 'wrap' }}>
            <button className="btn" disabled={busy}>{busy ? 'Scoring…' : 'Predict'}</button>
            <button type="button" className="btn ghost" onClick={() => setForm(EXAMPLES.risky)}>Example: at-risk</button>
            <button type="button" className="btn ghost" onClick={() => setForm(EXAMPLES.loyal)}>Example: loyal</button>
          </div>
        </form>
        {error && <div className="err">{error}</div>}
      </div>
      <div className="card">
        <h3>Result</h3>
        {!result && <div className="tag">{busy ? 'Waiting for the API (the first call can take up to a minute)…' : 'Submit the form to see a prediction.'}</div>}
        {result && (
          <>
            <div className="big">{(result.churn_probability * 100).toFixed(1)}%</div>
            <div className="tag">probability of cancelling</div>
            <div className="prog"><i style={{ width: `${result.churn_probability * 100}%`, background: COLOURS[result.risk_band] }} /></div>
            <span className={`pill ${result.risk_band}`}>{result.risk_band} risk</span> &nbsp; <b>{result.churn_prediction ? 'Likely to cancel' : 'Likely to stay'}</b>
            <p className="note">Model version {result.model_version}.</p>
          </>
        )}
      </div>
    </div>
  );
}
