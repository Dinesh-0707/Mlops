// The Python API stays on Render; GitHub Pages only serves this static app.
export const API_URL = (import.meta.env.VITE_API_URL || 'https://churn-mlops-znk6.onrender.com').replace(/\/$/, '');

export async function getJson(url, options) {
  const res = await fetch(url, options);
  const body = await res.json();
  if (!res.ok) {
    const d = body.detail;
    throw new Error(Array.isArray(d) ? `${d[0].loc.at(-1)}: ${d[0].msg}` : d || 'Request failed');
  }
  return body;
}

export const fmt = (x, n = 3) => (x == null ? '–' : Number(x).toFixed(n));
export const when = (ts) => new Date(ts).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
