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
```

Types in `src/api/schema.d.ts` are generated from `openapi.json`, which a Python test keeps
identical to the live API schema.
