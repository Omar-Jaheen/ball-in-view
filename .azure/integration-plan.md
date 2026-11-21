# Integration hand-off

## Backend
- Project: `app/`
- Run: `python -m app.server --host 127.0.0.1 --port 8000` (workspace root)
- Port: `8000`
- Build/check: `python -m py_compile app/data_source.py app/server.py`
- Health: `GET /api/health`

## Frontend
- Project: `services/web/`
- Dev: from `services/web/`, `npm run dev` (Vite defaults to `localhost:5173`)
- Build: from `services/web/`, `npm run build`
- API seam: `services/web/src/api.ts`; routes are same-origin `/api/...` through the Vite proxy in `vite.config.ts`
- Mock files / mock datasets / mock-state switcher: none
- Shared typed contracts: `services/web/src/types.ts`

## API route inventory
- `GET /api/health`
- `GET /api/matches`
- `GET /api/matches/{matchId}`
- `GET /api/matches/{matchId}/events`
- `GET /api/matches/{matchId}/frames?atMs={videoTimeMs}&limit={1..1200}` (seek)
- `GET /api/matches/{matchId}/frames?atMs={videoTimeMs}&atIndex={nextFrameIndex}&limit={1..1200}` (continue)

## Data / persistence
- Source: supplied extracted dataset or split ZIP archives under `World Cup 2022 Data/`; configurable via `SOCCER_DATA_DIR`
- Database: none; application reads source metadata and tracking files directly
- Migrations: not applicable
- Seed data: none; do not generate or insert seed data

## Services
- Essential: local Python data service; TypeScript/Vite browser client
- Enhancement: aligned event markers from the selected match's event file
- Azure/cloud services: none; this is a local-only application
