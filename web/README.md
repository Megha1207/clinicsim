# ClinicSim dashboard

React + TypeScript (Vite) dashboard over the ClinicSim API: runs with filters and charts,
a step-by-step trace viewer, model comparison and regressions.

```bash
nvm use                      # Node 22 (see .nvmrc)
npm install
uv run clinicsim serve       # in the repo root: the API on :8000 (seed demo data first if empty)
npm run dev                  # http://localhost:5173, /api proxied to :8000
npm test                     # vitest
npm run lint && npm run typecheck
npm run gen:api              # after changing an API response: refresh openapi.json and types
npm run build:demo           # the static GitHub Pages demo: reads public/demo-data/, no API
```

The static demo (`VITE_DATA_MODE=static`, see `src/api/static.ts`) reads the JSON that
`uv run clinicsim export-static` writes to `public/demo-data/`. To try it locally, run
`VITE_DATA_MODE=static npm run dev`. Details are in docs/reference.md under "Static demo".

Types in `src/api/schema.d.ts` are generated from `openapi.json`, which a Python test keeps
identical to the live API schema.

The experiment page must show exactly what the Markdown report shows. `src/lib/report.ts`
formats numbers the way Python does (ties round to even: 0.125 is "12%", not "13%"), and
`ExperimentPage.test.tsx` renders the page from `src/test/experiment-summary.json` (the API's
response for the fixture experiment, pinned by `tests/api/test_report_parity.py`) and
compares every cell with `tests/golden/report.md`. After an intended change to the summary,
regenerate the JSON with `CLINICSIM_UPDATE_GOLDEN=1 uv run pytest tests/api/test_report_parity.py`.
