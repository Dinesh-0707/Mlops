# Churn Monitor frontend (React + Vite)

Static dashboard deployed to GitHub Pages. The Python API stays on Render, because Pages cannot run a server.

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # static files in dist/
```

* `VITE_API_URL` overrides the API address (default: the Render service).
* `public/snapshot.json` is a saved copy of `GET /dashboard/data`, shown instantly while the free API wakes up.
  Refresh it after retraining or re-running the drift simulation:

```bash
curl https://churn-mlops-znk6.onrender.com/dashboard/data -o public/snapshot.json
```

Deployment: `.github/workflows/pages.yml` runs on pushes to `main`. In the repository settings,
**Pages → Build and deployment → Source** must be **GitHub Actions**.

Once the Pages site is live, set `FRONTEND_URL` on the API service so its `/` redirects there.
