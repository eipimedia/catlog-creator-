# EiPi Virtual Trial Room

Full app in one FastAPI service: it serves the web UI, the API, the generated
images, and persists everything to a database. Matches the Emergent stack
(FastAPI + MongoDB + React-style frontend).

The flow: choose model -> body type -> upload/snap your photo -> upload/snap the
garment -> Create my looks -> five generated frames. The frontend talks to the
API on the same origin, so there is nothing else to configure.

## Run it

    bash run.sh

or manually:

    pip install -r requirements.txt --break-system-packages
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Then open the app in a browser:

    http://localhost:8000        the full Virtual Trial Room UI
    http://localhost:8000/docs   interactive API docs

To exercise the whole flow headless (creates sample images, runs every step,
verifies the DB and output files):

    python3 test_flow.py     # quick end-to-end run
    python3 verify.py        # 22 checks: errors, image authenticity, CORS, DB

## Database

`db.py` picks the driver automatically and exposes the same async Mongo API
either way:

- `MONGO_URL` set -> real MongoDB via Motor (your Emergent / Atlas instance).
- not set -> **montydb**, a real on-disk MongoDB-compatible database. Data is
  written to `./data/` and **persists across restarts** (verified). No server
  to install for local dev.

Set `MONGO_URL` in `.env` (copy from `.env.example`) for production.

### Verified

`python3 verify.py` runs 22 checks: health, every error path (404/400),
optional garment, the full happy path, that the 5 generated images are real and
genuinely distinct (unique hashes), correct content-types, CORS, and DB
read-back. A separate restart test confirms sessions survive a full server
stop/start from disk.

## Try-on engine (pick one, no code changes)

`providers.py` selects by priority. Set the relevant env var and restart.

1. **OpenAI image edit (recommended, easiest real try-on)** -- set `OPENAI_API_KEY`.
   Sends the person + garment + a try-on prompt to OpenAI's image model
   (`gpt-image-1.5`, or `gpt-image-2` via `OPENAI_IMAGE_MODEL`) and returns the
   edited photo. No GPU. Paid per image. Keeps the face/pose, swaps the clothing.
2. **Your own GPU model** -- set `TRYON_URL` to the bundled `tryon-server/`
   (CatVTON/IDM-VTON on your GPU box). No per-image fee. See its README.
3. **FASHN hosted API** -- set `FASHN_API_KEY`. Purpose-built try-on, paid.
4. **Built-in compositor (default, all empty)** -- CPU garment overlay. No API,
   no GPU. MVP-grade; good for flow/demo, not photoreal.

If the chosen engine errors, the request falls back safely so the app never
breaks. The response `provider` field reports which ran
(`openai`, `self-hosted`, `fashn`, `local-composite`, or `...-fallback-mock`).

### Verify

    python3 verify.py        # 22 checks on the running app
    python3 test_openai.py   # OpenAI image-edit path (simulated, no key needed)
    python3 test_fashn.py    # FASHN path (simulated)
    python3 test_flow.py     # full end-to-end run

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET  | / | the web UI (frontend/index.html) |
| GET  | /api/health | status, active provider, DB backend |
| GET  | /api/catalog | models + body types |
| POST | /api/session | create session `{model, build}` -> `session_id` |
| POST | /api/session/{id}/photo | upload person photo (multipart `file`) |
| POST | /api/session/{id}/garment | upload garment photo (multipart `file`) |
| POST | /api/session/{id}/generate | run try-on -> 5 look frames |
| GET  | /api/session/{id}/results | fetch the looks again |
| GET  | /api/sessions | admin list (proves persistence) |
| GET  | /uploads/... | serves stored + generated images |

## Frontend

`frontend/index.html` is the full single-file UI (served at `/`). Its "Create my
looks" button runs `POST /api/session` -> `/photo` -> `/garment` -> `/generate`
on the same origin and renders `frames[].url`. If the API is unreachable it
falls back to a local preview so the UI still demos standalone.

## Layout

    main.py            API + routes + serves the UI + static images
    db.py              DB driver selection (Mongo / on-disk montydb)
    providers.py       engine selection: local compositor / self-hosted / FASHN
    tryon-server/      optional self-hosted GPU model server (CatVTON/IDM-VTON)
    frontend/index.html  the full single-file web UI
    test_flow.py       end-to-end run
    verify.py          22-check verification
    storage/           uploaded + generated images (per session)
    data/              local database files (when no MONGO_URL)
    requirements.txt / .env.example / run.sh
