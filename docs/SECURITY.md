# Security audit report: RF Signal Intelligence

**Scope:**
- the whole repository: `backend/` (FastAPI, SQLAlchemy/SQLite, TensorFlow/Keras, NumPy/SciPy) and `frontend/` (React, Vite, TypeScript)
- configuration files and git history

**Method:**
- manual review of every route, schema and file-handling path
- pattern searches for secrets and unsafe calls
- `npm audit`, `pip-audit` and automated tests
- live HTTP checks

Everything marked *verified* below was actually executed. Nothing is assumed.

**Threat model.** The application is designed as a **single-user tool on localhost**: there are no user accounts, and both servers bind to `localhost`. Severity is rated for that context, with a note wherever exposure on a network would raise it.

## 1. Findings and fixes

Legend: ✅ secure / verified, ⚠️ issue found → **Fixed** or **Open** (manual action).

### 1.1 Secrets

| # | Result | Severity | Location | Detail / fix |
|---|--------|----------|----------|--------------|
| S1 | ✅ | n/a | whole repo | Searched for `api_key/secret/password/token/bearer/private_key` assignments in `.py/.ts/.tsx/.json/.env*/.md`: **no hard-coded credentials**. The DB "path" is a relative SQLite file, not a credential. |
| S2 | ✅ | n/a | `.gitignore` | `backend/.env`, `frontend/.env`, `.venv/`, `node_modules/`, `backend/storage/*.db`, datasets, models and the processed cache are ignored. No `.env` file exists; only `.env.example` templates. |
| S3 | ✅ | n/a | git history | `git log --all` shows **no commits**, so no secret can have been committed. **Nothing needs rotating.** |
| S4 | ⚠️ **Fixed** | Low | `backend/app/core/config.py:37` | Added an optional `API_KEY` as a `SecretStr` (never printed in reprs or logs). In production it is mandatory and must be ≥ 24 characters (`config.py:61`). |
| S5 | ⚠️ Open (by design) | Info | `frontend/src/lib/api.ts:44` | `VITE_API_KEY` is embedded in the browser bundle. It keeps *other network clients* out but is **not a secret from anyone who can load the page**. Documented in the code and in `.env.example`. |

### 1.2 Backend APIs: authentication, authorisation, exposure

| # | Result | Severity | Location | Detail / fix |
|---|--------|----------|----------|--------------|
| A1 | ⚠️ **Fixed** | Medium (local) / **High** if network-exposed | `backend/app/core/security.py:163`; applied in `api/routes/*.py` | No endpoint required any credential. Added `require_api_key` (constant-time `hmac.compare_digest`), enforced when `API_KEY` is set, on **every state-changing endpoint**: register/delete dataset, ingest, create/delete split, train, cancel, delete model, calibrate, settings PUT/reset, delete/clear history. Reads stay open. *Verified:* 401 without or with a wrong key, 200 with the correct key (`test_security.py`), and 401 in a live production-mode start. |
| A2 | ✅ | n/a | `backend/app/main.py:32` | No admin or debug routes exist. `/docs`, `/redoc` and `/openapi.json` are **disabled when `APP_ENV=production`**. *Verified:* 404 in production mode. |
| A3 | ⚠️ **Fixed** | Low | `backend/app/schemas/model_record.py:40` | `ModelRead.file_path` returned the absolute server path of `model.keras`. It now returns the file name only. `DatasetRead` and `SplitRead` never exposed paths. |
| A4 | ⚠️ **Fixed** | Low | `backend/app/data/store.py:33,35` | Path-validation errors echoed the absolute storage directory. Messages now say `storage/datasets`. *Verified* by `test_dataset_path_traversal_rejected`. |
| A5 | ⚠️ **Fixed** | Low | `backend/app/core/security.py:173`; `routes/models.py`, `datasets.py`, `reliability.py`, `predictions.py` | Destructive and heavy actions were not logged. They now write an audit line to logger `rfsi.audit` with action, client IP and ids (no payloads); CR/LF are stripped to prevent log injection. |
| A6 | ✅ | n/a | `routes/*.py` | Responses expose only the fields declared in Pydantic response models. There are no user objects or password hashes, because there are no users. |
| A7 | ✅ | n/a | n/a | There are no third-party API calls (no OpenAI, Stripe, etc.), and no external requests from the browser except to the configured API. |

### 1.3 CORS and HTTP security

| # | Result | Severity | Location | Detail / fix |
|---|--------|----------|----------|--------------|
| C1 | ⚠️ **Fixed** | Low | `backend/app/main.py:54` | CORS had `allow_credentials=True` plus wildcard methods and headers. Now credentials are off (no cookies are used), the methods are `GET/POST/PUT/DELETE/OPTIONS`, and the headers are `Content-Type, X-API-Key`. Origins come from `CORS_ORIGINS`; `*` is **refused in production** (`config.py:61`). *Verified:* an allowed origin gets ACAO, `https://evil.example` gets none. |
| C2 | ⚠️ **Fixed** | Low | `backend/app/core/security.py:33`, `main.py:59` | There were no security headers. API responses now carry:<br>• `X-Content-Type-Options: nosniff`<br>• `X-Frame-Options: DENY`<br>• `Referrer-Policy: no-referrer`<br>• `Cross-Origin-Resource-Policy`, `Permissions-Policy`<br>• `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'` (relaxed for Swagger UI only)<br>• `Cache-Control: no-store`<br>*Verified* by tests and curl. |
| C3 | ⚠️ **Fixed** | Low | `frontend/vite.config.ts:10,23-24` | The dev and preview servers now bind to `localhost` and send `nosniff`, `X-Frame-Options`, `Referrer-Policy` and `Permissions-Policy`. *Verified* with `curl -I`. |
| C4 | ⚠️ Open | Medium (production) | deployment | There is no TLS: plain HTTP on localhost is acceptable, but a deployment needs a TLS-terminating reverse proxy with HSTS and a CSP for the built frontend. See §6. |

### 1.4 Input validation

| # | Result | Severity | Location | Detail / fix |
|---|--------|----------|----------|--------------|
| V1 | ✅ | n/a | `backend/app/data/uploads.py`, `app/ml/preprocessing.py` | I/Q uploads are validated as follows:<br>• extension allow-list<br>• 5 MB file limit; length 16–8192<br>• layout `(2,N)`, `(N,2)` or complex `(N,)`; numeric dtype<br>• finite values, not all zero<br>Model input must be exactly 128 samples, unless segmentation is requested. |
| V2 | ⚠️ **Fixed** | Medium | `backend/app/data/uploads.py:63-69, 95-96` | Type checks relied on the extension. `.npy` must now start with the NumPy magic header, and CSV must not contain NUL bytes or the NumPy header. *Verified* (`test_npy_content_is_checked_not_just_extension`, `test_csv_rejects_binary_content`). |
| V3 | ✅ | n/a | `backend/app/data/store.py:27-36` | Path traversal: dataset paths are resolved (following symlinks) and must stay inside `DATASET_DIR`. *Verified* for `../../etc/passwd`, `..\..\windows\win.ini`, `/etc/passwd` and `C:/Windows/win.ini`. |
| V4 | ⚠️ **Fixed** | Low | `backend/app/schemas/settings.py:9,17-18`, `schemas/reliability.py` | Some lists were unbounded. `modulation_classes` now allows ≤ 64 items of ≤ 32 characters, and assess probabilities ≤ 1000. *Verified.* All other numeric parameters already had bounds (`ge`/`le`). |
| V5 | ✅ | n/a | all `api/routes` | Every query uses the SQLAlchemy ORM with bound parameters. The single f-string SQL statement (`backend/app/db/migrate.py:37`) builds `ALTER TABLE` from the application's **own** model metadata, never from user input. No SQL injection vector exists. |
| V6 | ✅ | n/a | `frontend/src` | No `dangerouslySetInnerHTML`, `eval` or `console.log` of data. React escapes all rendered text. The one `console.error` is in the error boundary, development builds only. |
| V7 | ⚠️ **Fixed** | Low | `backend/app/core/security.py:185`, `routes/models.py:200` | Upload file names are reduced to a safe basename (`../evil<>.npy` → `evil__.npy`) before being stored or echoed. *Verified.* |
| V8 | ⚠️ **Fixed** | Low | `backend/app/services/history.py:61` | CSV export: free-text cells starting with `= + - @` are prefixed with `'` to prevent spreadsheet formula injection. *Verified.* |

### 1.5 File uploads

| # | Result | Severity | Location | Detail / fix |
|---|--------|----------|----------|--------------|
| U1 | ⚠️ **Fixed** | Medium | `backend/app/core/security.py:64`, `main.py:47` | The 5 MB check ran *after* Starlette had parsed and spooled the whole multipart body, so any size was accepted onto disk or into memory first. `BodySizeLimitMiddleware` now rejects with **413** before parsing: on `Content-Length`, and by counting streamed chunks. Limits are 6 MB multipart and 1 MB JSON. *Verified.* |
| U2 | ✅ | n/a | `routes/signals.py`, `routes/models.py` | Uploads are processed in memory and **never written to the application's directories, never executed, never served back**. Only a sanitised name, the length and the results are stored. |
| U3 | ✅ | n/a | n/a | No public bucket or file serving exists, so signed URLs are not applicable. |

### 1.6 Database

| # | Result | Severity | Location | Detail |
|---|--------|----------|----------|--------|
| D1 | ✅ | n/a | `backend/app/db/session.py` | ORM only; foreign keys enforced (`PRAGMA foreign_keys=ON`); cascades are explicit. |
| D2 | ✅ | n/a | `models/prediction.py` | The history stores no signal arrays and no personal data. |
| D3 | ⚠️ Open | Low | `backend/storage/rf_signal.db` | SQLite relies on file-system permissions. On a shared machine, restrict `backend/storage/` to the service account. |

### 1.7 ML security

| # | Result | Severity | Location | Detail / fix |
|---|--------|----------|----------|--------------|
| M1 | ✅ | n/a | `backend/app/data/radioml.py:40-63` | The RadioML **pickle** is loaded with `SafeUnpickler`, which allow-lists only NumPy array-reconstruction globals. *Verified:* a pickle calling `os.system` is rejected and the marker file is never created. |
| M2 | ✅ | n/a | `uploads.py:71`, `store.py` | Every `np.load` uses `allow_pickle=False` (the NumPy default) for uploads and for the cache. |
| M3 | ✅ | n/a | `app/ml/predictor.py:44`, `training.py:189` | Keras `load_model` runs with `safe_mode=True` (*verified* as the default in Keras 3.15.1), and loads only the app's own artefacts from `storage/models/`. There is no endpoint for uploading models. |
| M4 | ⚠️ **Fixed** | Medium | `backend/app/core/security.py:144`; `HEAVY`/`INFERENCE` dependencies | Inference and analysis endpoints had no rate limit. Added per-IP sliding-window limits:<br>• *inference* (120/min): `/predict`, `/models/*/predict/*`, `/analyze-signal`, `/signals/analyze`, sample analysis, assess<br>• *heavy* (10/min): train, ingest, calibrate, create split<br>*Verified:* 429 with `Retry-After`. |
| M5 | ⚠️ **Fixed** | Medium | `backend/app/schemas/reliability.py:26`, `routes/datasets.py:119` | Resource exhaustion: calibration MC work is capped at `mc_passes × mc_samples ≤ 1e6`, and only one ingestion may run at a time (each needs ~1 GB). Training was already limited to one job; per-request MC is limited to ≤ 200 passes over ≤ 64 windows. |
| M6 | ⚠️ Open | Low | n/a | Training on a maliciously crafted dataset (data poisoning) is out of scope: datasets are placed locally by the operator. |

### 1.8 Rate limiting

This is covered by M4. **Open limitation (Low):** the limiter is in-memory and per process. Behind a reverse proxy every client shares the proxy's IP, so use a shared limiter (e.g. Redis) and trusted `X-Forwarded-For` handling for multi-user deployments.

### 1.9 Dependencies

| Tool | Before | Action | After (*verified*) |
|------|--------|--------|--------------------|
| `npm audit` | **4 vulnerabilities (3 moderate, 1 high)**: `esbuild ≤ 0.24.2` via `vite ≤ 6.4.3` (dev server lets any site read responses, GHSA-67mh-4wv8-2f99); `react-router 6.0–7.17` (open redirect GHSA-wrjc-x8rr-h8h6, SSR constructor injection GHSA-337j-9hxr-rhxg) | Upgraded `vite` → 6.4.6 and `react-router-dom` → 7.18.7 (major versions); rebuilt and type-checked | **0 vulnerabilities**; build passes |
| `pip-audit` (project venv, Py 3.14) | `pip 26.0.1`: PYSEC-2026-196, -2875, -2876, -3721 | `pip install --upgrade pip` → 26.3 | **No known vulnerabilities** |
| `pip-audit` (Py 3.12 + TensorFlow 2.20) | none | n/a | **No known vulnerabilities** |

**Outdated but not vulnerable** (major upgrades deferred to avoid breaking working code):
- React 18 → 19
- Tailwind 3 → 4
- TypeScript 5.6 → 7
- plotly.js-dist-min 2 → 4
- lucide-react 0.460 → 1.x
- tailwind-merge 2 → 3

**Unused packages:**
- `pandas` was removed from the runtime status list; it is not imported anywhere.
- No unused npm packages were found: every dependency is imported.

**⚠️ Open, needs your decision:**
- `backend/requirements-ml.txt` now contains only comments, and `backend/requirements.txt` now lists `pytest` and `httpx`. Neither change was made by me. Recommended:
  - restore `-r requirements.txt` and `tensorflow>=2.17,<2.21` in `requirements-ml.txt`
  - move `pytest`/`httpx` back to `requirements-dev.txt` only, which already lists them
- I did not revert these.

### 1.10 Error handling and logging

| # | Result | Severity | Location | Detail / fix |
|---|--------|----------|----------|--------------|
| E1 | ⚠️ **Fixed** | Low | `backend/app/main.py:38` | Added a catch-all handler. Unexpected exceptions return `{"detail": "Internal server error"}`, and the stack trace goes to the server log only. *Verified* with a route that raises an exception containing a fake "secret". |
| E2 | ✅ | n/a | n/a | Validation errors (422) describe the field, not internals. No `print` or `console.log` of request data. Audit logs hold no payloads or secrets. |
| E3 | ⚠️ Open | Info | `app/data/ingest.py`, `app/ml/training.py` | Ingestion and training failure messages (stored on the record and shown in the UI) contain the exception text. That is useful for a local operator, but trim it if the API is exposed. |

## 2. Security tests added

`backend/tests/test_security.py` has 16 test functions, 23 cases after parametrisation:
- headers and CORS
- 413 on declared and streamed bodies
- 429 rate limit
- 401 API key
- production config guards
- path traversal (4 variants)
- `.npy` magic check, binary CSV, pickled `.npy`
- malicious pickle never executes
- filename sanitising (5 cases)
- generic 500
- CSV formula injection
- settings bounds

Also `test_stage5_api.py`, which checks that responses contain no signal arrays and that reports of untrained models are honest. **Last run:** 98 passed (Python 3.12 + TensorFlow) and 86 passed + 1 skipped (Python 3.14).

## 3. Remaining risks requiring manual action

1. **Before any network exposure:**
   - set `APP_ENV=production` and a strong `API_KEY` (the app refuses to start otherwise)
   - put the API behind a TLS reverse proxy with HSTS
2. **Fix the two requirements files** noted in §1.9.
3. **Restrict `backend/storage/`** permissions on shared machines.
4. **Multi-user use** needs real per-user authentication (e.g. OIDC) and a shared rate limiter. Neither is in scope for this local tool.
5. **Plan the deferred major upgrades** (React 19, Tailwind 4, …) separately, with full regression testing.

## 4. Secrets to rotate

**None.** No secret exists in the code or in git history (the repository has no commits).

## 5. Severity summary

| Severity | Found | Fixed | Open |
|----------|-------|-------|------|
| Critical | 0 | 0 | 0 |
| High | 1 (npm `react-router`/`vite` advisory) + A1 if network-exposed | 1 (+ A1 mitigated) | 0 |
| Medium | A1 (local), V2, U1, M4, M5, C4, 3 moderate npm advisories | A1, V2, U1, M4, M5, npm | C4 (TLS for deployment) |
| Low | S4, A3, A4, A5, C1, C2, C3, V4, V7, V8, E1, D3, M6, rate-limiter scope, pip 26.0.1 | S4, A3, A4, A5, C1, C2, C3, V4, V7, V8, E1, pip | D3, M6, shared limiter |
| Info | S5, E3, requirements-file drift | n/a | S5, E3, requirements files |

## 6. Production deployment security checklist

- [ ] `APP_ENV=production` (hides `/docs`, enforces the guards below)
- [ ] `API_KEY` set to ≥ 32 random characters (`python -c "import secrets; print(secrets.token_urlsafe(32))"`), stored only in `backend/.env` or a secret manager, never committed
- [ ] `CORS_ORIGINS` lists only the real frontend origin(s); no `*`
- [ ] Uvicorn bound to `127.0.0.1`, behind a reverse proxy (nginx/Caddy) terminating **TLS**, with `Strict-Transport-Security`
- [ ] Frontend `dist/` served with a CSP (e.g. `default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-eval'` — Plotly requires `unsafe-eval`; test before tightening), plus `X-Frame-Options: DENY` and `nosniff`
- [ ] Proxy request-size limit ≤ 6 MB, and proxy-level rate limiting
- [ ] `RATE_LIMIT_*` tuned; use a shared limiter if running more than one worker
- [ ] `backend/storage/` owned by the service user, mode `700`; regular backups of `rf_signal.db`
- [ ] Run as a non-administrator account; no `--reload` in production
- [ ] `npm audit` and `pip-audit` clean before each release
- [ ] Logs (`rfsi.audit`) collected and reviewed; failure messages trimmed (E3)
