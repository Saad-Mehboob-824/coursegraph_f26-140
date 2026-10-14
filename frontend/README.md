# Web app

React + Vite + TypeScript. The screens follow the prototype (`../design/screens/`,
`../Prototype/`); its stylesheets are reused unchanged in `src/styles/` and
`src/styles/tokens.css` is the theme.

```bash
npm install
npm run dev          # http://localhost:5173, /api is proxied to the API on :8000
npm run build        # type-check and build into dist/
```

The API and the compile worker must be running (from `backend/`):

```bash
python -m uvicorn modules.platform.api.main:app --port 8000 --reload
python -u -m modules.platform.worker.run
```

Built so far: Add a course (05) and the compile job with live progress (06 to 11).
