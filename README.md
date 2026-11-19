# Fingerprint Guard

Fingerprint Guard gives each recipient of an image a unique, invisible fingerprint. If a copy leaks, the system helps an investigator work out which copy it came from, and how confident that conclusion is.

The system has three parts:

- **Fingerprinting.** Each issued copy carries a unique 64-bit recipient fingerprint, invisibly embedded with DCT-QIM watermarking.
- **Robustness testing.** Common edits (JPEG, WebP, resize, crop, blur, noise, screenshot-style re-capture) can be applied to a copy to measure whether its fingerprint survives. Each attack level can preview its deterministic first trial and send that exact image into leak detection for a full investigation report.
- **Leak investigation.** A suspected leaked image is checked against exact hashes, DCT-QIM watermark evidence, issued-copy correlation, and image-forensics findings. The verdict is evidence for human review.
- **AI visual retrieval.** A locally stored pretrained ImageNet ResNet-18 ranks likely registered source images. The whole image and overlapping regions are searched, which helps with cropped images and composites. The AI score itself never identifies a recipient.
- **Legacy copies.** Copies marked `rs` use a retired fingerprint format and cannot be attributed by the current DCT-QIM detector. Select those recipients on the source distribution page and use **Create / upgrade** to replace the stored copy; download and redistribute the replacement. The previous file is archived, but copies already downloaded by recipients are not changed.

## Architecture

```mermaid
flowchart LR
    Admin[Administrator] --> UI[React + TypeScript frontend]
    Investigator[Investigator] --> UI
    UI --> API[FastAPI backend]
    API --> DB[(PostgreSQL)]
    API --> Storage[Protected image storage]
    API --> Issuance[Fingerprint issuance]
    Issuance --> DCT[DCT-QIM watermark embedder]
    DCT --> Copies[Employee-specific copies]
    Copies --> Storage
    API --> Investigation[Leak investigation]
    Investigation --> Hash[SHA-256 exact-copy check]
    Investigation --> AI[Local ResNet-18 source retrieval]
    Investigation --> Align[SIFT + RANSAC alignment]
    Align --> Extract[Blind DCT-QIM extraction]
    Align --> Correlation[Issued-copy pattern correlation]
    Align --> Forensics[Modification analysis]
```

## Project flow

### 1. Issue protected copies

1. An administrator uploads a confidential source image.
2. The system creates a different HMAC-based 64-bit fingerprint for every selected recipient.
3. The fingerprint is embedded invisibly with DCT-QIM in low-frequency DCT coefficients of repeated 8×8 image blocks.
4. The system saves the source, protected copy, SHA-256 hashes, watermark settings, and signed Ed25519 issuance record.
5. Each recipient receives their own protected copy.

### 2. Investigate a suspected leak

1. The investigator uploads the suspected image.
2. The system checks whether its SHA-256 hash exactly matches an issued copy.
3. If it is not an exact match, ResNet-18 ranks likely source images from the whole upload and overlapping regions.
4. SIFT features and RANSAC estimate a homography to align the matching leaked region with the stored source. Alignment handles crop, resize, rotation, and moderate perspective distortion.
5. Blind extraction reads DCT-QIM votes only from the valid aligned overlap, then ranks employee fingerprints.
6. Correlation compares the aligned leaked image with each issued copy's expected watermark pattern: `issued copy − original source`.
7. Modification analysis reports measurable crop, rotation, resize, blur, compression, tone changes, local edits, and capture indicators.

### 3. Interpret the verdict

| Verdict | Meaning |
| --- | --- |
| Exact copy match | The upload is byte-identical to one issued copy. |
| Probable candidate | Blind fingerprint extraction strongly identifies one recipient. |
| Confirmed candidate | Blind extraction and issued-copy correlation identify the same recipient. |
| Collusion suspected | Multiple recipients have statistically supported watermark evidence. |
| Inconclusive | Evidence is weak, conflicting, or insufficient. |
| No match | No registered fingerprint was detected. |

The result must be independently reviewed before any action is taken against a person.

## Important limits

Read these before relying on the system.

- **Verdicts are probabilistic.** A probable candidate has strong blind watermark evidence. A confirmed candidate also has matching issued-copy correlation. Collusion can support multiple recipients without identifying one person.
- **Watermark robustness has limits.** Heavy blur, severe compression, very small crops, and transformations that prevent alignment can make attribution impossible.
- **Source retrieval is not attribution.** ResNet-18 finds likely source images; it never identifies a recipient by itself.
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

## Resetting local data

Use these commands only for a local development or demonstration environment. They remove data and cannot be undone.

### Empty the database but keep its tables

This removes users, recipients, source-image records, issued-copy records, audit entries, and investigations from PostgreSQL. It keeps the PostgreSQL database, schema, and Docker volumes. Stored image files in the `appdata` volume are not removed.

```powershell
docker compose exec db psql -U fingerprint -d fingerprint
```

At the `psql` prompt, run:

```sql
DO $$
DECLARE
    item RECORD;
BEGIN
    FOR item IN
        SELECT tablename
        FROM pg_tables
        WHERE schemaname = 'public'
    LOOP
        EXECUTE format('TRUNCATE TABLE %I.%I RESTART IDENTITY CASCADE', 'public', item.tablename);
    END LOOP;
END $$;
```

Exit PostgreSQL with:

```sql
\q
```

Create a new administrator afterwards:

```powershell
docker compose exec backend python -m app.cli create-user --username admin --role admin
```

### Completely reset the local application

This removes both PostgreSQL data and stored originals, issued copies, investigation uploads, visual evidence, and local watermark keys. The next startup creates empty volumes; create a new administrator and upload images again.

```powershell
docker compose down -v
docker compose up --build -d
docker compose exec backend python -m app.cli create-user --username admin --role admin
```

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
