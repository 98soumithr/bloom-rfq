# Bloom RFQ

The automation pipeline that turns a client's lighting RFQ (spec book + drawings)
into a redacted, factory-ready package in Dropbox. See the `docs/` folder (the
exported "Bloom RFQ Final" notes) for the full system history.

## Repository layout

```
bloom-rfq/
├── rfq-console/          # Pipeline brain (FastAPI). Stages, rules, config,
│   ├── rfq_console/      #   templates. Runs on port 8090.
│   └── requirements.txt
├── ocr-service/          # One container, two services:
│   ├── redactor2/        #   • redactor  (uvicorn main:app  :8000)
│   │   └── redactor2/    #     live redactor package
│   └── extraction_rev2/  #   • extraction (uvicorn rev2_api:app :8085)
│       ├── rev2_api.py   #     HTTP wrapper over the extractor
│       └── src/bloom_rfq/
├── infra/                # docker-compose, Dockerfiles, Caddyfile, .env.example
├── n8n/
│   └── workflows.json    # All 57 n8n workflows (n8n 2.27.4)
├── docs/                 # Exported project notes, handoff set, this repo's
│                         #   provenance — see docs/README.md
├── _archive/             # Inline .bak files & one-off scratch scripts pulled
│                         #   out of the live containers (kept, not in the way)
└── .env.example          # Env var NAMES only — real values live in the vault
```

## ⚠️ Important: how this repo was created

This repo was assembled from the **live running containers** on
`rfq.bloomlightinggroup.com`, because there was no prior git repository and the
code had been hand-edited inside the containers for ~2 months.

The git history has **two commits on purpose**:
1. `Oct 11 source snapshot` — the last saved copy of the code before this repo.
2. `Live container state (Dec 2026)` — everything running now.

So `git diff <commit1> <commit2>` shows **exactly what was hand-changed in the
containers since Oct 11**. That diff is the authoritative "what drifted" record.

## Known gaps (read before rebuilding)

- **`infra/docker-compose.yml` and `infra/Dockerfile.rfq-console` are
  RECONSTRUCTED** from `docker inspect`, not copied from the originals in
  `/home/ubuntu/bloom-rfq` (not readable at export time). They match the live
  containers' images, ports, volumes, mounts and CMDs, but confirm them against
  the real files once someone with `ubuntu`/sudo access can read that folder.
- **The extraction service (port 8085) is started by hand** and has no
  auto-restart. The exact live command is documented in `docker-compose.yml`.
  Turning it into a managed service is an open handover task.
- **No secrets are in this repo.** `.env.example` lists the variable names;
  real values are in the team vault.

## Rebuilding (once the gaps above are confirmed)

```
cd infra
cp .env.example .env     # fill in real values from the vault
docker compose up -d --build
```

Before trusting a rebuild, re-run a known RFQ (e.g. Sacramento, Ocean Club) and
confirm the output matches the live containers'. Snapshot the server first.
