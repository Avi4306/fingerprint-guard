# Fingerprint Guard

Fingerprint Guard gives each recipient of an image a unique, invisible fingerprint. If a copy leaks, the system helps an investigator work out which copy it came from, and how confident that conclusion is.

The system has three parts:

- **Fingerprinting.** Each copy carries a hidden payload, embedded either with a classical spread-spectrum watermark or with a trained neural encoder and decoder (HiDDeN-style).
- **Robustness testing.** Common edits (JPEG, WebP, resize, crop, blur, noise, screenshot-style re-capture) can be applied to a copy to measure whether its fingerprint survives. Each attack level can preview its deterministic first trial and send that exact image into leak detection for a full investigation report.
- **Leak investigation.** A suspected leaked image is checked against exact hashes, the watermark decoder, and a recipient code book. The verdict is evidence for human review.
- **AI visual retrieval.** A locally stored pretrained ImageNet ResNet-18 ranks up to five registered source images. Sources at or above the configured similarity threshold proceed to watermark and recipient-copy analysis; the AI score itself never identifies a recipient. The weights are stored at `backend/models/resnet18-f37072fd.pth` and included in the backend image.
- **Legacy copies.** Copies marked `rs` use a retired fingerprint format and cannot be attributed by the current DCT-QIM detector. Select those recipients on the source distribution page and use **Create / upgrade** to replace the stored copy; download and redistribute the replacement. The previous file is archived, but copies already downloaded by recipients are not changed.

## Important limits

Read these before relying on the system.

- **Verdicts are probabilistic.** A recipient is named only when one match is confident and clearly separated from the rest. Colluding recipients produce a `collusion_suspected` verdict that names nobody.
- **The spread-spectrum engine does not survive geometry changes.** Cropping, rotation, perspective warp and resizing can defeat it. The robustness report marks these attacks.
- **The neural engine needs a trained model.** Without a usable checkpoint it refuses to embed. Checkpoints trained locally are recorded as `local`. A checkpoint is recorded as `pretrained` only if its SHA-256 matches the sidecar file.
- **Tardos codes are underpowered at 64 bits.** They are included for comparison. Reed–Solomon indexes are the default because they are exact.
- **Thresholds need calibration.** The defaults in `backend/.env.example` are starting points. Calibrate them on your own images before acting on a verdict.
- **Rate limits are per process.** The limiter is in memory, so run one backend worker. Move the limiter to shared storage before scaling out.
- **The frontend has no user-management screen.** Accounts are managed through the API and the command-line tool.
- **Frontend dependencies are pinned in `package-lock.json`.** Keep the lockfile committed. Both the Dockerfile and CI use `npm ci`, which fails if it is out of step with `package.json`.

## Repository layout

```
backend/     FastAPI service, watermark engines, leak detection, ML training code, tests
frontend/    React + TypeScript + Tailwind single-page app, served by nginx in Docker
docker-compose.yml   PostgreSQL + backend + frontend
.github/workflows/   CI: backend tests, frontend build, Docker builds
```

## Quick start (local development)

Requirements: Python 3.12, Node 20.

**Backend**

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the default index for CUDA
pip install -r requirements.txt
cp .env.example .env            # development defaults use SQLite and an auto-created key file
python -m app.cli create-user --username admin --role admin
uvicorn app.main:app --reload --port 8000
```

The API is at `http://localhost:8000/api`. In development the interactive docs are at `/api/docs`. In production they are disabled.

**Frontend**

```bash
cd frontend
npm ci
npm run dev                     # http://localhost:5173, proxies /api to port 8000
```

## Quick start (Docker)

```bash
cp .env.example .env            # set POSTGRES_PASSWORD and WATERMARK_SECRET (openssl rand -hex 32)
docker compose up --build
docker compose exec backend python -m app.cli create-user --username admin --role admin
```

Open `http://localhost:8080`. Requires Docker Compose v2.24 or newer.

Production refuses to start unless `WATERMARK_SECRET` is 64 hex characters, `DATABASE_URL` is PostgreSQL, `CORS_ORIGINS` lists explicit origins, and session lifetime is 24 hours or less. These checks are in `app/core/config.py`.

## Roles

| Role           | Can do                                                                                   |
| -------------- | ---------------------------------------------------------------------------------------- |
| `viewer`       | See the dashboard, attack catalogue and model status                                     |
| `investigator` | Upload images, manage recipients, create copies, download originals and copies, run robustness tests and leak investigations |
| `admin`        | Everything above, plus payload extraction, collusion simulation and user management      |

Permissions are enforced by the backend. The frontend only hides what a role cannot use.

## Security notes

- Passwords are hashed with scrypt. Session tokens are random, and only their SHA-256 hashes are stored.
- Accounts lock for 15 minutes after five failed sign-ins. Failed sign-ins are audited.
- Responses carry `Cache-Control: no-store`, `X-Frame-Options: DENY` and `nosniff`. The nginx config adds a Content-Security-Policy.
- Uploads are checked for size and pixel count before decoding, which limits decompression-bomb risk.
- The frontend keeps the bearer token in `sessionStorage`, so it is cleared when the tab closes. Images are fetched with the token and shown as object URLs.
- Investigation records store who ran each investigation and the file hash. They do not store the uploaded file.

## Training the neural engine

```bash
cd backend
python -m ml.train --synthetic 500 --steps 20000        # quick start with generated textures
python -m ml.train --data /path/to/images --steps 50000  # real training data (recursive folder)
python -m ml.evaluate --checkpoint ./data/models/hidden_active.pt --data /path/to/held-out-images
```

The checkpoint is written to `./data/models/hidden_active.pt`, with a JSON sidecar that records provenance, step count and SHA-256. Select the engine with `WATERMARK_ENGINE=neural`. Before relying on a model, evaluate it under the same distortions your recipients' copies will face.

## Testing

```bash
cd backend
pytest -q
```

The suite covers authentication and roles, rate limits, the watermark and fingerprint code paths, the robustness harness, leak-policy decisions, and the neural training loop. The frontend is checked by `npm run build`, which typechecks and bundles it.

## API overview

All routes are under `/api`.

| Area            | Routes                                                                              |
| --------------- | ----------------------------------------------------------------------------------- |
| Auth            | `POST /auth/login`, `POST /auth/logout`, `GET /auth/me`, `GET/POST /auth/users`, `PATCH /auth/users/{id}` |
| Images          | `POST /images/upload`, `GET /images`, `GET /images/{id}`, `GET /images/{id}/file`    |
| Recipients      | `POST /recipients/create`, `GET /recipients`, `GET /recipients/{id}`                 |
| Fingerprints    | `POST /fingerprints/embed`, `GET /fingerprints`, `GET /fingerprints/{id}`, `GET /fingerprints/{id}/file`, `POST /fingerprints/extract` |
| Robustness      | `GET /robustness/attacks`, `POST /robustness/test`, `POST /robustness/collusion`    |
| Leak detection  | `POST /leaks/detect`, `GET /investigations`, `GET /investigations/{id}`             |
| Models          | `GET /models/status`                                                                |
| Dashboard       | `GET /dashboard`                                                                    |
| System          | `GET /health`                                                                       |

## Licence and use

Use this system only on images you own or are authorised to distribute, and only for investigating unauthorised copies. Do not use it to track people who have not agreed to it. Confirm verdicts independently before taking any action against anyone.
