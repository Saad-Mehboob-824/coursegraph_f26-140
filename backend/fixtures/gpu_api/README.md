# Lab GPU API replies for tests

Recorded on 2026-10-14 from https://api-coursegraph.vortyx.co (the "Local LLM + Whisper
API" 1.0.0 on the lab PC), one call per endpoint, key sent as `X-API-Key`.

| File | Call |
|---|---|
| `openapi.json` | `GET /openapi.json` |
| `api_config.json` | `GET /api/config` (no key needed) |
| `unauthorized.json` | any other endpoint without a key: 401 |
| `api_models.json` | `GET /api/models` |
| `api_status.json` | `GET /api/status` with qwen2.5-7b loaded |
| `api_unload.json` | `POST /api/unload {"model": "qwen2.5-7b"}` (0.7 s) |
| `api_load.json`, `api_status_qwen3.json` | `POST /api/load {"model": "qwen3-8b"}` (22 s), then status |
| `api_chat.json` | `POST /api/chat` with `stream: false` and `/no_think` (2.6 s) |
| `api_transcribe.json` | `POST /api/transcribe` with `timestamps=true`, a 9 s synthesised clip (2.3 s) |
| `api_tunnel.json` | `GET /api/tunnel`, trimmed; the Cloudflare tunnel token it returned is REDACTED |
