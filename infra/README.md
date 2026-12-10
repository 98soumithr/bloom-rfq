# infra/ — deployment files

| File | Source | Trust |
|---|---|---|
| `Caddyfile` | Copied from the live caddy container (`/etc/caddy/Caddyfile`) | ✅ Exact |
| `Dockerfile.ocr-service` | Copied from inside the OCR container | ✅ Exact |
| `Dockerfile.rfq-console` | **Reconstructed** (no Dockerfile existed in the container; original in `/home/ubuntu/bloom-rfq`) | ⚠️ Verify |
| `docker-compose.yml` | **Reconstructed** from `docker inspect` of all four live containers | ⚠️ Verify |
| `.env.example` | Env var **names** from `docker inspect` (values blanked) | ✅ Names exact |

## The two reconstructed files

They were rebuilt because `/home/ubuntu/bloom-rfq/` (which holds the real
compose file and top-level Dockerfiles) was not readable by the export login.
Everything observable from the running containers is reflected faithfully:

- **images**: `rfq-console:pre-recipients-20261203`,
  `bloom-rfq-ocr-service:autostart-20261027`, `n8nio/n8n:latest` (2.27.4),
  `caddy:2`
- **ports**: console 8090; caddy 80/443 (redactor 8000 and extraction 8085 are
  internal, reached via Caddy)
- **volumes**: `rfq_console_data:/data`, `n8n_data:/home/node/.n8n`,
  caddy data/config; Caddyfile bind-mounted
- **restart**: `unless-stopped` on all four
- **CMDs**: taken verbatim from the live containers

**To finish this:** get read access to `/home/ubuntu/bloom-rfq`, diff the real
`docker-compose.yml` and Dockerfiles against these, and replace these with the
originals (or confirm they match). Until then, treat a rebuild as needing a
verification run.

## The extraction service (open task)

The extractor on **port 8085** runs inside the OCR container, started by hand:

```
REV2_API_KEY=... PYTHONPATH=/opt/extraction_rev2/src \
  uvicorn rev2_api:app --host 0.0.0.0 --port 8085
```

It has **no auto-restart** and dies silently if it crashes. Options to make it
managed: add it as its own compose service, or add a supervisor/entrypoint in
the OCR image that launches both the redactor (8000) and extraction (8085).
Either way needs the real Dockerfile first.
