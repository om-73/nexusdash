# NexusDash: Enterprise Data Intelligence, Autonomous AutoML & Observability Platform
## Complete Master Project Documentation & Engineering Reference Manual

> **Single Source of Truth**: This document consolidates everything about **NexusDash**—what it is, every feature implemented, the real-world and engineering problems solved, how the multi-tier system works end-to-end, database & API specifications, deployment setup, ATS resume bullets, and interview preparation—strictly verified against the active codebase.

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Problem Statement & Problems Solved](#2-problem-statement--problems-solved)
3. [Main Objectives](#3-main-objectives)
4. [Technology Stack & 100% Free Open-Source (FOSS) Audit](#4-technology-stack--100-free-open-source-foss-audit)
5. [System Architecture & How the Project Works](#5-system-architecture--how-the-project-works)
6. [Architecture Diagram](#6-architecture-diagram)
7. [Feature-by-Feature Technical Breakdown (Core + P0–P10)](#7-feature-by-feature-technical-breakdown-core--p0p10)
8. [Backend Engineering & Microservices Orchestration](#8-backend-engineering--microservices-orchestration)
9. [Frontend Engineering & Visual Resilience](#9-frontend-engineering--visual-resilience)
10. [Database Design & Metadata Schema](#10-database-design--metadata-schema)
11. [Algorithms and Data Structures](#11-algorithms-and-data-structures)
12. [Complete API Documentation](#12-complete-api-documentation)
13. [Engineering Challenges and Solutions](#13-engineering-challenges-and-solutions)
14. [Performance & Metrics Analysis](#14-performance--metrics-analysis)
15. [Security and Reliability Engineering](#15-security-and-reliability-engineering)
16. [Deployment & Infrastructure Guide](#16-deployment--infrastructure-guide)
17. [Resume-Ready Project Descriptions](#17-resume-ready-project-descriptions)
18. [ATS Keyword Taxonomy](#18-ats-keyword-taxonomy)
19. [Technical Interview Questions & Answers](#19-technical-interview-questions--answers)
20. [Project Improvement Roadmap](#20-project-improvement-roadmap)
21. [Source Code Traceability Matrix](#21-source-code-traceability-matrix)

---

## 1. Project Overview

- **Project Name**: NexusDash
- **Project Category**: Full-Stack Distributed Data Intelligence, Autonomous Machine Learning (AutoML) & Data Observability Platform
- **Current Version**: v3.0 (Production Monorepo / 100% Free & Open-Source Multi-Tier Architecture)
- **Primary Repository**: [github.com/om-73/nexusdash](https://github.com/om-73/nexusdash)
- **Deployment Links**: Vercel SPA (`vercel.json`) + Render Docker Container (`Dockerfile`, `render.yaml`) + Local Docker Compose (`docker-compose.yml`)
- **Author & Lead Architect**: Omprakash Singh (Full Stack Engineer & Distributed Systems Developer)

### Concise Resume Summary
> Architected and built **NexusDash**, an enterprise data intelligence and autonomous AutoML platform using a polyglot microservices stack (React 19, Node.js Express 5, Python FastAPI, Scikit-Learn, SHAP, Optuna, DuckDB, and SQLite). Automated the end-to-end analytics lifecycle—multi-file schema fusion, self-healing data hygiene, 6-stage AI Agent tournament benchmarking with Bayesian hyperparameter optimization, real-time SHAP explainability, chunked batch CSV/Excel scoring, statistical drift detection (PSI/KS-test), visual SQL schema introspection, and multi-page executive PDF generation—all engineered on a zero-cost, 100% open-source stack.

### Target Users
1. **Data Scientists & ML Engineers**: Run 1-click AutoML model tournaments with Optuna Bayesian tuning, inspect local SHAP prediction attributions, tune classification decision thresholds, score batch datasets (up to 50,000+ rows), and export `.pkl` models.
2. **Business Analysts & Growth Leads**: Connect CSV/Excel/ZIP files or live SQL/NoSQL databases via the Visual Schema Explorer, query datasets with DuckDB vectorized SQL, build adaptive 12-column KPI dashboards, simulate predictions, and export executive PDF reports without writing code.
3. **Data Platform & Governance Engineers**: Track schema contracts and statistical data drift (PSI / Kolmogorov-Smirnov), scan and mask PII fields (emails, SSNs, credit cards), roll back data transformations using Parquet snapshots, and audit API operations.

---

## 2. Problem Statement & Problems Solved

Organizations and individual analysts face major friction turning raw, siloed data into reliable predictive models and executive dashboards. NexusDash directly solves **both foundational workflow bottlenecks and deep production engineering failures**:

### A. Real-World Business & Analytics Problems Solved
1. **Fragmented Manual ML Pipelines**: Traditional ML requires jumping between notebooks, SQL clients, BI tools, and deployment scripts. NexusDash unifies ingestion, cleaning, feature engineering, EDA, training, tuning, explainability, batch inference, and dashboarding into one seamless interface.
2. **Opaque "Black-Box" Predictions**: Business teams distrust model scores without knowing *why* an outcome was predicted or how sensitive thresholds affect risk. NexusDash adds **local SHAP attribution ("Why This Prediction?")** and an interactive **Classification Decision Threshold Slider (`0.10`–`0.90`)**.
3. **Lack of End-to-End Batch Scoring**: Trained models often remain trapped in single-row demos. NexusDash provides a **Batch Prediction Pipeline** accepting CSV/Excel uploads with interactive column mapping, chunked scoring, confidence intervals, and downloadable scored CSVs.
4. **Prohibitive SaaS Tooling Costs**: Proprietary AutoML, drift monitoring, and BI platforms cost thousands per month. NexusDash replaces them using 100% free open-source tooling (Scikit-Learn, SHAP, Optuna, DuckDB, Polars, SciPy, SQLite/PostgreSQL, jsPDF) that can run locally for **\$0.00**.

### B. Deep Engineering Problems Solved in the Codebase
1. **Disjoint Multi-File Merge Destruction (Null Propagation)**: Naive concatenation (`axis=0`) on datasets with disjoint columns caused half of the merged table to fill with `null` values. Solved by building a 3-mode schema fusion engine supporting relational outer key joins (`merge`), modulo-padded horizontal feature merging (`columns`), and vertical row unions (`concat`).
2. **AI Agent Model Disconnection During Live Inference**: Previously, models trained by the Autonomous AI Agent lived only transiently in variables or expected engineered `_div_` / `_log1p` columns missing from user single-row inputs, causing inference failures. Solved by persisting `models/model.pkl`, `models/encoders.pkl`, and standardized `models/metadata.json` to disk and synthesizing ratio/log features dynamically on-the-fly during prediction.
3. **Recharts SVG Zero-Height Collapse**: Dynamic widgets inside `react-grid-layout` rendered invisible (`0px` height) or threw child validation errors from conditional booleans inside `<ResponsiveContainer>`. Solved via `min-h-[170px]` containers, flexbox KPI decoupling, and single-element `renderWidgetChart(widget)` factory wrapping.
4. **Render Free-Tier Cold-Start Timeouts & Upload Field Mismatches**: Cold starts exceeded Axios's old 15s default timeout (`ECONNABORTED`), and single-file uploads failed on field name mismatches (`file` vs `files`). Solved by scaling Axios cold-start timeouts to `120,000ms` (and `600,000ms` for AutoML), adding automatic exponential backoff retries on `/data/state`, and normalizing single/multi-file upload handling.
5. **Global Mutable State Cross-User Overwrites**: A single module-level `active_df` allowed one session's upload to overwrite another user's work. Solved with `contextvars.ContextVar` + thread-safe `SessionState` registry keyed by `X-Session-ID` with 2-hour TTL eviction.
6. **Ephemeral JSON User File Fragility**: `server/models/users.json` risked corruption and loss across restarts. Solved by migrating authentication storage to persistent indexed SQLite (`node:sqlite` in `server/models/users.db`) with automatic migration of existing accounts.

---

## 3. Main Objectives

| Objective | Specification | Implementation Status |
| :--- | :--- | :--- |
| **1-Click Autonomous AutoML + Tuning** | Profile, clean, synthesize features, benchmark 4 models, tune champion via Optuna, & generate dashboard | **Implemented & Verified** (with 5k tournament subsampling + 10-trial Optuna TPE) |
| **Industrial Batch & Explainable Inference** | Single-row + chunked CSV/Excel batch scoring, column mapping, SHAP explainability, & probability threshold control | **Implemented & Verified** (`ml.py` + `ModelPrediction.jsx`) |
| **Resilient Multi-File Schema Fusion** | Merge disjoint/shared datasets cleanly with zero dropped columns or null-row pollution | **Implemented & Verified** (`merge`, modulo-padded `columns`, `concat`) |
| **Visual DB Explorer & Out-of-Core SQL** | Introspect tables/columns visually and run vectorized SQL analytics on large data | **Implemented & Verified** (`db.py`, `DatabaseModal.jsx`, `analytics_engine.py`) |
| **Data Observability, Drift & Privacy** | PSI + KS-test statistical drift checks, Parquet time-travel snapshots, & 1-click PII masking | **Implemented & Verified** (`analytics_engine.py`, `utils.py`, `data.py`) |
| **Zero-Cost Self-Hosted Architecture** | Full operation using free FOSS libraries and local Docker Compose with optional free-tier LLMs | **Implemented & Verified** (`docker-compose.yml`, `FREE_RESOURCES.md`) |

---

## 4. Technology Stack & 100% Free Open-Source (FOSS) Audit

Every dependency in NexusDash is verified in `client/package.json`, `server/package.json`, `package.json`, and `data_engine/requirements.txt`. All run locally at **\$0.00 cost**.

### 4.1 Frontend Layer (`client/`)
- **React 19 (`react`, `react-dom` v19.2.0)**: Modular SPA with lazy route splitting (`client/src/App.jsx`), React Context (`AuthContext`, `DataContext`, `ToastContext`), and `GlobalErrorBoundary`.
- **Vite 7 (`vite` v7.2.4)**: Sub-second HMR bundler and tree-shaken production builds (`client/vite.config.js`).
- **Tailwind CSS v4 (`tailwindcss` v4.1.18)**: Responsive utility-first styling across studio, mission control, and dashboard views.
- **Recharts (`recharts` v3.6.0) & React Grid Layout (`react-grid-layout` v2.2.2)**: Interactive 12-column draggable/resizable SVG chart widgets.
- **jsPDF (`jspdf` v4.0.0) & html-to-image (`html-to-image` v1.11.11)**: Client-side high-DPI multi-page Executive PDF generation (`ReportGenerator.jsx`, `AutonomousAgent.jsx`).
- **Lucide React (`lucide-react` v0.562.0) & Axios (`axios` v1.13.2)**: Iconography and resilient HTTP client with JWT interceptors.

### 4.2 API Gateway Layer (`server/`)
- **Node.js 18+/22+ & Express 5 (`express` v5.2.1)**: Reverse-proxy orchestrator, CORS, Gzip (`compression` v1.8.1), 50MB JSON body parsing, request/audit logging (`server/index.js`).
- **Persistent Authentication (`node:sqlite`, `bcryptjs` v2.4.3, `jsonwebtoken` v9.0.2)**: Zero-dependency persistent SQLite user store (`server/utils/authDb.js`) backed by adaptive bcrypt password hashing and 24h HMAC-SHA256 JWT tokens.
- **Multer (`multer` v2.0.2) & `form-data`**: Streaming multipart file ingestion up to 100MB and multi-part forwarding to FastAPI (`uploadController.js`, `dataController.js`).
- **Automated Hygiene Daemon (`server/utils/fileCleanup.js`)**: Runs every 10 minutes to evict temporary upload files older than `FILE_RETENTION_HOURS` (default 30 min in scheduler / 24h configurable in manual endpoint).

### 4.3 Python Data & ML Engine (`data_engine/`)
- **Python 3.11+ / FastAPI / Uvicorn**: High-speed asynchronous REST + SSE API on port `8000` (`data_engine/app/main.py`).
- **Pandas & NumPy**: DataFrame manipulation, multi-encoding CSV delimiter sniffing, median/mode imputation, IQR outlier capping, and vectorized transformations.
- **Scikit-Learn & SciPy (`scipy>=1.11.0`)**: Supervised/unsupervised models (Random Forest, Gradient Boosting, Logistic Regression, Ridge, Lasso, Decision Tree, SVM, KNN, Naive Bayes, KMeans), preprocessing (`LabelEncoder`, `StandardScaler`), and two-sample Kolmogorov-Smirnov drift testing.
- **SHAP (`shap>=0.44.0`)**: Local individual prediction explainability via `TreeExplainer`, `LinearExplainer`, or `Explainer` with analytical fallback (`ml.py`).
- **Optuna (`optuna>=3.5.0`)**: Bayesian TPE hyperparameter optimization (`agent_service.py` Stage 4b) with `RandomizedSearchCV` fallback.
- **DuckDB (`duckdb>=0.10.0`) & Polars (`polars>=0.20.0`)**: Out-of-core vectorized SQL query execution (`analytics_engine.py`) with in-memory SQLite fallback.
- **SQLAlchemy, PyMongo, OpenPyXL, PyArrow**: Live relational/NoSQL DB inspection & ingestion (PostgreSQL, MySQL, SQLite, MongoDB), Excel `.xlsx`/`.xls` parsing, and compressed `.parquet` micro-snapshots.

### 4.4 AI / LLM Integrations (Optional with Deterministic Fallbacks)
- **Groq Cloud API (`server/utils/groq.js`)** & **Google Gemini (`@google/genai`, `server/utils/gemini.js`)**: Used optionally for AI chat and a 6-second non-blocking race (`Promise.race`) to enrich the Autonomous Agent's executive summary (`agentController.js`). If API keys are absent or quotas fail, the platform gracefully uses deterministic statistical narrative synthesis and mock fallbacks (`getMockResponse`), so core ML and analytics never break.

---

## 5. System Architecture & How the Project Works

NexusDash operates as a **Decoupled Three-Tier Polyglot Architecture**:

1. **Presentation Layer (React 19 SPA — Port 5173)**:
   - Manages user auth tokens (`localStorage` + auto-demo admin login in `AuthContext.jsx`), dataset session metadata (`sessionStorage` in `DataContext.jsx`), and interactive pages (Data Load, Data Clean, Feature Engineering, EDA, Model Studio, Model Prediction, Autonomous Agent, Workflow, Custom Dashboard).
2. **Gateway & Orchestration Layer (Node.js / Express 5 — Port 5001)**:
   - Acts as the single external entry point for API calls (`/api/*`), verifies JWT tokens (`authMiddleware.js`), appends audit records to `server/audit.log` (`auditLogger.js`), validates uploaded files against directory traversal (`path.resolve()`), and forwards analytics requests to FastAPI (`http://127.0.0.1:8000`).
   - When `SPAWN_PYTHON=true` (used inside unified Render/Docker builds), `server/index.js` spawns `uvicorn app.main:app` as a managed child process and monitors its stdout/stderr logs in a 5,000-character buffer exposed at `/api/health` and `/api/debug/logs`.
3. **Compute & Storage Layer (Python FastAPI Data Engine — Port 8000)**:
   - Middleware in `data_engine/app/main.py` binds each request's `X-Session-ID` header into `state.current_session_id`, isolating active DataFrames, history/redo stacks, trained models, and label encoders per session.
   - Persists operational metadata, run hashes, data contracts, feature definitions, and dashboard blueprints in SQLite (`metadata.db`), compressed dataset snapshots in `data_engine/snapshots/*.parquet`, and trained model artifacts in `data_engine/models/` (`model.pkl`, `encoders.pkl`, `metadata.json`).

### End-to-End Request Lifecycle (How Data Flows Through NexusDash)
1. **Ingestion**: User drags one or multiple CSV/Excel/ZIP files into `DataLoad.jsx` (or connects PostgreSQL/MySQL/SQLite/MongoDB via `DatabaseModal.jsx`). Express Multer saves uploads to `server/uploads/` and calls `POST /load`. Python sniffs delimiters/encodings, applies schema fusion if multiple files are present, stores the DataFrame in session state, saves an initial `.parquet` snapshot, and logs the run in `metadata.db`.
2. **Profiling, Cleaning & Governance**: User inspects EDA distributions, correlations, data quality scores, PII scan results (`scan-pii`), or PSI/KS data drift (`GET /drift`). Every clean/mask/feature action pushes a snapshot onto the undo stack and writes a new Parquet file.
3. **Autonomous AI Agent Execution**: User clicks launch in `AutonomousAgent.jsx` (`POST /api/agent/run` or async `POST /api/data/jobs/submit`). Python executes Stages 1–6 (Profiling $\rightarrow$ Cleaning $\rightarrow$ Feature Synthesis $\rightarrow$ 4-Model Tournament + Optuna Tuning $\rightarrow$ Model Persistence & Drivers $\rightarrow$ 8-Widget Dashboard Synthesis), saves `model.pkl` + `encoders.pkl` + `metadata.json`, updates active state, and returns the payload. Node optionally enriches the brief via Groq/Gemini within 6s.
4. **Live Prediction & Explainability**: Navigating to `ModelPrediction.jsx` fetches `GET /model/metadata` and pre-fills inputs.
   - *Single Row*: Submits features to `/model/predict` (synthesizing missing ratio/log features automatically) and `/model/explain_prediction` (computing SHAP values), while letting the user adjust the classification probability threshold slider client-side.
   - *Batch File*: Uploads a CSV/Excel file to `/model/predict_batch`, maps any mismatched column names, runs chunked scoring (`20,000` rows/chunk), views distribution summaries & 25-row preview, and downloads the scored CSV via `/model/download_batch/{batch_id}`.
5. **Custom Dashboards & PDF Reporting**: Users customize widgets on the 12-column responsive grid (`CustomDashboard.jsx`), switch datasets dynamically via `DatasetScopeBar.jsx`, run DuckDB SQL queries, and export paginated Executive PDFs via `ReportGenerator.jsx`.

---

## 6. Architecture Diagram

```mermaid
flowchart TD
    subgraph Client["Frontend Layer (React 19 + Vite 7 + Tailwind CSS v4)"]
        App["App.jsx (Lazy Routes + ProtectedRoute)"]
        Ctx["AuthContext & DataContext"]
        LoadUI["DataLoad.jsx + DatabaseModal.jsx (Schema Explorer)"]
        AgentUI["AutonomousAgent.jsx (6-Stage Mission Control)"]
        PredUI["ModelPrediction.jsx (Single, Batch CSV/XLSX, SHAP, Threshold)"]
        DashUI["CustomDashboard.jsx (12-Col Grid + ReportGenerator PDF)"]
        Api["services/api.js (Axios 120s-600s Timeout + Backoff Retry)"]

        App --> Ctx
        Ctx --> LoadUI & AgentUI & PredUI & DashUI
        LoadUI & AgentUI & PredUI & DashUI --> Api
    end

    subgraph Gateway["API Gateway Layer (Node.js + Express 5 :5001)"]
        ServerIdx["server/index.js (Orchestrator + SPAWN_PYTHON)"]
        AuthMid["authMiddleware.js (JWT) & authDb.js (SQLite users.db)"]
        Audit["auditLogger.js (server/audit.log)"]
        UploadCtrl["uploadController.js (Multer 100MB)"]
        DataCtrl["dataController.js (Proxy + Traversal Check)"]
        AgentCtrl["agentController.js (6s LLM Race)"]
        Cleanup["fileCleanup.js (Auto Eviction Daemon)"]

        Api --> ServerIdx
        ServerIdx --> AuthMid --> Audit
        Audit --> UploadCtrl & DataCtrl & AgentCtrl
        Cleanup -.->|Prunes Expired Files| UploadCtrl
    end

    subgraph Engine["Data & ML Engine (Python FastAPI :8000)"]
        MainPy["app/main.py (Session Middleware: X-Session-ID)"]
        SessionState["core/state.py (Thread-Safe Session Registry + ContextVar)"]
        DataRouter["routers/data.py (Sniffer, 3-Mode Fusion, Clean, PII, Drift)"]
        MLRouter["routers/ml.py (Train, Predict, Chunked Batch, SHAP Explain)"]
        AgentSvc["services/agent_service.py (6-Stage AutoML + Optuna TPE)"]
        AnalyticsSvc["services/analytics_engine.py (DuckDB SQL + PSI/KS Drift)"]
        JobsRouter["routers/jobs.py (BackgroundTasks + SSE Stream)"]
        DBRouter["routers/db.py (SQLAlchemy Introspect, Preview & Query)"]
        EDARouter["routers/eda.py (Stats, Quality, KPI, Recommended Charts)"]

        DataCtrl & AgentCtrl --> MainPy
        MainPy --> SessionState
        MainPy --> DataRouter & MLRouter & JobsRouter & DBRouter & EDARouter
        MLRouter & AgentSvc --> SessionState
        DataRouter --> AnalyticsSvc
    end

    subgraph Storage["Local Persistence & Optional External Services (Zero Mandatory Cost)"]
        MetaDB[("data_engine/metadata.db (SQLite: Runs, Contracts, Features, Dashboards)")]
        UsersDB[("server/models/users.db (SQLite Accounts)")]
        Parquet[("snapshots/*.parquet & temp/scored/*.csv")]
        Models[("data_engine/models/ (model.pkl, encoders.pkl, metadata.json)")]
        ExtDB[("PostgreSQL / MySQL / SQLite / MongoDB")]
        LLM["Optional Groq / Gemini API (6s Timeout Fallback)"]

        AuthMid --> UsersDB
        DataRouter & AgentSvc --> MetaDB & Parquet
        MLRouter & AgentSvc --> Models
        DBRouter --> ExtDB
        AgentCtrl -.-> LLM
    end
```

---

## 7. Feature-by-Feature Technical Breakdown (Core + P0–P10)

> **Verification Note**: Every feature below distinguishes **Implemented** functionality from **Optional / Environment-Dependent** capabilities.

| Feature | Status | Source Files | How It Works |
| :--- | :--- | :--- | :--- |
| **Autonomous AI Agent (v2.5 + Optuna)** | **Implemented** | `agent_service.py`, `agent.py`, `AutonomousAgent.jsx` | Runs 6 automated stages: (1) Profiling & target/task inference, (2) Self-healing imputation, leakage drop, deduplication & 1.5x IQR outlier capping, (3) Temporal split, `log1p` skew compression, bivariate ratio synthesis & `LabelEncoder`, (4) 5,000-row subsampled 4-model tournament + **Optuna 10-trial TPE Bayesian tuning** (with `RandomizedSearchCV` fallback), (5) Driver attribution & `.pkl`/`.json` persistence, (6) 8-widget dashboard blueprint saved to SQLite. |
| **Batch CSV/Excel Prediction (P0)** | **Implemented** | `ml.py`, `dataRoutes.js`, `dataController.js`, `ModelPrediction.jsx` | Drag-and-drop `.csv`/`.xlsx`/`.xls` upload, client-side column schema inspection, interactive mapping for missing features, synthetic `_div_`/`_log1p` column synthesis, chunked inference (`20,000` rows/chunk), `predict_proba` confidence scoring, class distribution / regression summary cards, 25-row preview table, and scored CSV download. |
| **Persistent SQLite Auth DB (P1)** | **Implemented** | `server/utils/authDb.js`, `server/utils/authUtils.js`, `authRoutes.js` | Built on Node 22's native `node:sqlite` (`server/models/users.db`) with unique email indexing, adaptive bcrypt hashing (with in-memory verification cache), automatic migration from `server/models/users.json` on startup, and default admin seeding. |
| **SHAP Local Explainability (P2)** | **Implemented** | `ml.py` (`explain_prediction`), `ModelPrediction.jsx` | Computes per-prediction feature attributions using `shap.TreeExplainer` (tree ensembles), `shap.LinearExplainer` (linear/logistic), or `shap.Explainer`, gracefully falling back to standardized z-score $\times$ weight/coef attribution if SHAP fails for an algorithm. Displays base value and top positive/negative drivers. |
| **Optuna Hyperparameter Tuning (P3)** | **Implemented** | `agent_service.py` (Stage 4b) | Automatically optimizes the crowned tournament champion for 10 Bayesian TPE trials (12s budget, 3-fold CV on training benchmark slice only to avoid test leakage), comparing baseline vs. tuned metrics and retaining whichever performs best. |
| **Multi-Tenant Session State (P4)** | **Implemented** | `data_engine/app/core/state.py`, `data_engine/app/main.py` | Isolates DataFrames, undo/redo stacks, trained models, encoders, and action history per `X-Session-ID` header via thread-safe `SessionState` dict + `ContextVar`, pruning sessions idle > 2 hours. *Note*: Uses in-process memory registry (`state.py`); Redis session serialization is configured in `docker-compose.yml` env vars for future multi-worker scaling rather than active Redis DataFrame caching. |
| **Async Jobs & SSE Streaming (P5)** | **Implemented** | `data_engine/app/api/routers/jobs.py`, `dataController.js`, `api.js` | `POST /jobs/submit` dispatches agent/training tasks to FastAPI `BackgroundTasks` bound to the caller's session ID and returns HTTP 200 with a `job_id`. `GET /jobs/{job_id}/stream` streams Server-Sent Events (`text/event-stream`) every 0.5s with live logs & progress percentages. *Note*: Uses FastAPI `BackgroundTasks` rather than Celery worker daemons for zero-setup lightweight execution. |
| **DuckDB / Polars SQL Analytics (P6)** | **Implemented** | `data_engine/app/services/analytics_engine.py`, `data.py` | `POST /query/sql` executes SQL directly against the active DataFrame (`dataset` or `df` view) or file path via DuckDB vectorized zero-copy execution, with automatic fallback to in-memory SQLite. |
| **Data Drift Detection (P7)** | **Implemented** | `analytics_engine.py`, `data.py` (`GET /drift`) | Computes **Population Stability Index (PSI)** across 10 quantile bins and **Kolmogorov-Smirnov 2-sample test (`scipy.stats.ks_2samp`)** comparing active numeric distributions against baseline history/Parquet snapshots, classifying drift as `none`, `moderate` ($PSI \ge 0.10$), or `significant` ($PSI \ge 0.25$). |
| **Visual Database Schema Explorer (P8)** | **Implemented** | `db.py`, `DatabaseModal.jsx`, `DataLoad.jsx` | Supports SQLite, PostgreSQL, MySQL schema introspection (`POST /db/introspect` via SQLAlchemy `inspect`) and MongoDB queries. Displays expandable table trees, column data types, primary key badges, row counts, 15-row table preview (`POST /db/preview_table`), SQL editor, and 1-click built-in local SQLite demo. |
| **Executive PDF Reports (P9)** | **Implemented** | `ReportGenerator.jsx`, `AutonomousAgent.jsx`, `CustomDashboard.jsx` | Dynamically lazy-loads `jspdf` + `html-to-image`, captures high-DPI PNG (`pixelRatio: 2`), paginates cleanly across multi-page A4 PDFs, and stamps headers, timestamps, and `Page X of Y` footers. |
| **Classification Threshold Slider (P10)** | **Implemented** | `ModelPrediction.jsx` | Interactive slider (`0.10` to `0.90`, step `0.01`) on classification result cards that recalculates effective prediction from posterior `probability` without retraining and explains sensitivity vs. specificity trade-offs. |
| **Multi-File Schema Fusion** | **Implemented** | `data.py` (`load_data`), `DataLoad.jsx`, `DatasetScopeBar.jsx` | Combines multiple uploaded files via Relational Outer Join (`merge`), Horizontal Modulo-Padded Merge (`columns`), or Vertical Row Union (`concat`), with automatic column deduplication suffixes. |
| **Parquet Time-Travel & Data Clean** | **Implemented** | `data.py`, `utils.py`, `metadata_store.py`, `DataClean.jsx` | Supports `dropna`, `fillna`, deduplication, renaming, outlier handling, undo/redo stacks (up to 10 snapshots), CSV export, and PyArrow `.parquet` disk snapshots logged with schema hashes. |
| **Manual ML Studio & Driver Analysis** | **Implemented** | `ml.py` (`/train`, `/analyze/drivers`), `Model.jsx` | Lets users manually choose features, target, problem type (`regression`, `classification`, `clustering` via KMeans), and compare 12+ Scikit-Learn models with confusion/classification reports and feature weights. |
| **EDA, Auto-KPI & Feature Engineering** | **Implemented** | `eda.py`, `data.py`, `kpi_engine.py`, `EDA.jsx`, `FeatureEngineering.jsx` | Descriptive stats, Pearson correlation matrix, 10-bin histograms, top categorical counts, box plot quartiles, smart KPI auto-detection, formula evaluation (`df.eval`), quantile/threshold flags, binning, interactions, PCA, variance/correlation feature selection, and Feature Store versioning. |
| **PII Scanner & Masking** | **Implemented** | `data.py`, `dataController.js` | Regex scanning for emails, SSNs, and credit cards with 1-click irreversible masking (`scan-pii`, `mask-data`). |
| **No-Code Workflow & Notebooks** | **Implemented** | `Workflow.jsx`, `data.py`, `dataController.js` | Visual workflow builder and pipeline execution history inspection (`/pipeline`, `/notebook`, `/query/builder`). |

---

## 8. Backend Engineering & Microservices Orchestration

### 8.1 Unified Process Supervision (`SPAWN_PYTHON`)
In production (`Dockerfile` / Render), Node.js (`server/index.js`, lines 50–95) acts as PID 1 supervisor:
- Checks for `data_engine/venv/bin/python`, falling back to `PYTHON_PATH` or `python`.
- Spawns `uvicorn app.main:app --host 0.0.0.0 --port 8000` with `PYTHONUNBUFFERED=1`.
- Captures stdout/stderr into a 5,000-character rolling buffer surfaced via `GET /api/health` (transitioning status to `degraded` if Python disconnects) and `GET /api/debug/logs`.

### 8.2 Timeout Scaling & Resilient Proxying
Long-running ML/AutoML requests routinely exceed standard 30s web timeouts:
- **Client Axios (`client/src/services/api.js`)**: `120s` default for Render cold starts, `180s` for file uploads, `300s` for batch prediction & `/data/load`, `600s` for Autonomous Agent runs. Includes automatic exponential-backoff retry in `DataContext.jsx` on initial `getState` load.
- **Node Gateway (`server/controllers/dataController.js`, `agentController.js`)**: Mirrors `300s`/`600s` timeouts and uses `express.json({ limit: '50mb' })`.

### 8.3 Model Persistence & On-the-Fly Synthetic Feature Inference
When `agent_service.py` (lines 890–925) or `ml.py` (`/train`, lines 317–331) completes training:
- It saves `models/model.pkl`, `models/encoders.pkl` (`LabelEncoder` map for features & target), and unified `models/metadata.json` (`features`, `target`, `type`, `is_classifier`, `feature_types`).
- During `/model/predict`, `/model/predict_batch`, and `/model/explain_prediction`, if an incoming record lacks synthetic columns created during AutoML (e.g., `colA_div_colB` or `colA_log1p`), `ml.py` computes them dynamically from raw inputs before encoding categories safely with fallback `0` for unseen labels and inverse-transforming target predictions back to readable class strings.

### 8.4 Upload Flexibility & Security Guards
- **Dual Field Upload (`uploadController.js`, `api.js`)**: Uses Multer `.any()` up to 100MB, accepting CSV, XLSX, XLS, and ZIP. The frontend sends `'file'` for single-file uploads (backwards compatible with `single('file')` backends) and `'files'` for multi-file uploads with sequential upload fallback if needed.
- **Directory Traversal Guard (`dataController.js`)**: Validates all `file_path` / `file_paths` inputs with `path.resolve(fp).startsWith(uploadDir)` before forwarding to Python, returning `403 Forbidden` on traversal attempts.
- **Batch ID Sanitization (`ml.py`)**: Enforces `^[a-zA-Z0-9\-]+$` regex validation on `batch_id` before serving CSV downloads from `temp/scored/`.

---

## 9. Frontend Engineering & Visual Resilience

1. **Zero-Height Collapse Prevention (`CustomDashboard.jsx`)**: Dynamic grid items in `react-grid-layout` initially mount at `0px` height, causing Recharts `ResponsiveContainer` to skip SVG rendering. Resolved by enforcing `min-h-[170px]` + `h-full` wrappers and extracting KPI cards out of `ResponsiveContainer` into CSS flex cards.
2. **Single-Child Chart Contract (`renderWidgetChart`)**: Encapsulates chart type switching inside a dedicated helper so `<ResponsiveContainer>` always receives exactly one React element rather than an array containing boolean expressions.
3. **Type-Safe Client Aggregator (`processData`)**: Strips non-numeric currency symbols/units (e.g. `"$1,200.50"`, `"4.5 mins"`) via regex before summing/averaging dashboard chart series so dirty real-world datasets render cleanly without `NaN`.
4. **Static Asset Caching & Cold-Start Auto-Login**: `server/index.js` serves `client/dist/` with immutable 1-year `Cache-Control` headers for hashed Vite assets and `must-revalidate` for `index.html`. `AuthContext.jsx` synchronously decodes stored JWTs on mount and deduplicates concurrent auto-login calls for the demo workspace account.
5. **Interactive Inference Suite (`ModelPrediction.jsx`)**: Features a unified tabbed interface:
   - *Single Record Tab*: Dynamic text/numeric inputs pre-populated from Agent runs, prediction result card with posterior confidence badge, P10 Decision Threshold slider, and P2 "Why This Prediction?" SHAP contribution breakdown.
   - *Batch Pipeline Tab*: Drag-and-drop CSV/Excel dropzone, instant header schema compatibility audit (matched vs. missing vs. extra chips), interactive column remapping dropdowns, live progress indicator, distribution stats, 25-row scored preview table, and CSV download.

---

## 10. Database Design & Metadata Schema

NexusDash uses **two embedded ACID SQLite 3 databases** locally (requiring zero external DB setup), **PyArrow Parquet** files for columnar dataset snapshots, and optional **PostgreSQL** via `docker-compose.yml` or external connectors.

1. **`server/models/users.db` (`node:sqlite` — Authentication Store)**:
   - Stores registered user accounts (`id`, normalized unique `email`, bcrypt `password`, `role`, `created_at`) indexed by `email`. Automatically imports and preserves existing records from `server/models/users.json`.
2. **`data_engine/metadata.db` (`sqlite3` — Observability & Metadata Store)**:
   - Tracks datasets, transformation runs, Parquet snapshot paths, data contracts, versioned features, and custom dashboard JSON layouts.

### Entity-Relationship Diagram

```mermaid
erDiagram
    USERS {
        TEXT id PK "Timestamp/UUID identifier"
        TEXT email UK "Unique lowercase email (indexed)"
        TEXT password "Bcrypt hash (10 salt rounds)"
        TEXT role "admin | viewer | data_scientist"
        TEXT created_at "ISO timestamp"
    }

    DATASETS ||--o{ RUNS : "tracks"
    DATASETS ||--o| CONTRACTS : "governs"
    FEATURES ||--o{ FEATURE_VERSIONS : "versions"

    DATASETS {
        TEXT id PK "MD5 hash of source file path"
        TEXT name "Filename or DB label"
        TEXT source_type "upload | database | sample"
        TIMESTAMP created_at "Registration timestamp"
    }

    RUNS {
        INTEGER id PK "Auto-increment run ID"
        TEXT dataset_id FK "References DATASETS(id)"
        INTEGER row_count "Total rows at snapshot"
        INTEGER col_count "Total columns at snapshot"
        TEXT schema_hash "MD5 of sorted (column, dtype) pairs"
        TEXT columns_json "Serialized column list"
        TEXT snapshot_path "Path to snapshots/*.parquet"
        TIMESTAMP timestamp "Run execution time"
    }

    CONTRACTS {
        TEXT dataset_id PK "References DATASETS(id)"
        TEXT contract_json "Expected schema bounds & rules"
        TIMESTAMP updated_at "Last update timestamp"
    }

    FEATURES {
        INTEGER id PK "Feature ID"
        TEXT name UK "Unique engineered feature name"
        TEXT description "Feature rationale"
        TIMESTAMP created_at "Creation timestamp"
    }

    FEATURE_VERSIONS {
        INTEGER id PK "Version ID"
        INTEGER feature_id FK "References FEATURES(id)"
        TEXT version "Semantic version tag"
        TEXT logic_code "Formula or Python transformation logic"
        TIMESTAMP created_at "Creation timestamp"
    }

    DASHBOARDS {
        TEXT id PK "Dashboard UUID / Agent run ID"
        TEXT name "Dashboard title"
        TEXT layout_json "Serialized 12-col widgets & grid coordinates"
        TIMESTAMP updated_at "Last modification timestamp"
    }
```

---

## 11. Algorithms and Data Structures

1. **Subsampled Tournament Arena & Full-Data Refitting (`agent_service.py`)**:
   - *Problem*: Training 4 ensemble algorithms on $>50,000$ rows blocks web workers and exhausts RAM/CPU.
   - *Implementation*: Subsamples training split to $S = \min(N_{\text{train}}, 5000)$ for rapid multi-model benchmarking ($\mathcal{O}(S \cdot M \log S)$ for trees), selects the top-performing champion, and refits on full training partition (capped at 15,000 rows for memory safety).
2. **Optuna Bayesian TPE Hyperparameter Search (`agent_service.py`)**:
   - *Implementation*: Runs 10 Tree-structured Parzen Estimator (TPE) trials over 3-fold CV strictly on `X_train_bench` with a 12-second wall-clock budget, tuning algorithm-specific bounds (`n_estimators`, `max_depth`, `min_samples_split`, `learning_rate`, `alpha`, `C`). Falls back to `RandomizedSearchCV` if `optuna` is absent.
3. **Modulo-Padded Horizontal Schema Fusion (`data.py`)**:
   - *Implementation*: Computes pairwise schema overlap ratio (`len(intersection) / min(len(cols))`). When overlap $< 0.4$ in `auto` or `columns` mode, disambiguates duplicate column names (`col_2`) and cyclically repeats shorter DataFrames by $R = \lfloor N_{\max} / N_i \rfloor + 1$, slicing to $N_{\max}$ (`axis=1`), preserving all features with zero null gaps.
4. **Multi-Encoding CSV Delimiter Sniffing (`data.py`)**:
   - *Implementation*: Probes a 2048-byte prefix across `['utf-8', 'latin1', 'cp1252', 'ISO-8859-1']` with `csv.Sniffer().sniff()`, falling back to tab/whitespace auto-detection if a single column is parsed.
5. **Statistical Data Drift Quantification (`analytics_engine.py`)**:
   - *Population Stability Index (PSI)*: Computes 10 empirical quantile bins from baseline series, adds $10^{-4}$ smoothing to avoid $\log(0)$, and sums $\sum (p_{\text{curr}} - p_{\text{base}}) \cdot \ln(p_{\text{curr}} / p_{\text{base}})$. Time complexity: $\mathcal{O}(N \log N)$ due to percentile sorting on numeric series.
   - *Kolmogorov-Smirnov Test*: Computes empirical CDF max distance $D$ and two-sided $p$-value via `scipy.stats.ks_2samp`.
6. **Chunked Vectorized Batch Inference (`ml.py`)**:
   - *Implementation*: Processes batch DataFrames in fixed `20,000`-row chunks (`iloc[start:end]`), keeping peak prediction array memory bounded regardless of total batch size while running vectorized `predict()` and `predict_proba()`.
7. **Model-Adaptive SHAP & Analytical Attribution (`ml.py`)**:
   - *Implementation*: Routes tree ensembles to `shap.TreeExplainer`, generalized linear/logistic models to `shap.LinearExplainer`, and other estimators to `shap.Explainer`, falling back to standardized deviation $\times$ tree importance / linear coefficient attribution when needed.

---

## 12. Complete API Documentation

*(All `/api/data/*` and `/api/agent/*` routes require `Authorization: Bearer <token>` via Express `authMiddleware.js`.)*

### A. Authentication & System Health (Node.js Gateway)
| Method | Route | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/auth/register` | Create user account in persistent SQLite DB (`users.db`) |
| `POST` | `/api/auth/login` | Validate credentials against SQLite & return 24h JWT |
| `GET` | `/api/health` | Check Gateway + FastAPI connectivity & retrieve last 5k chars of Python logs |
| `GET` | `/api/debug/logs` | Inspect buffered child-process stdout/stderr and active runtime env flags |
| `POST` | `/api/cleanup` | Manually trigger retention cleanup on `server/uploads/` |

### B. Upload, Loading, Cleaning & Governance (`dataRoutes.js` $\rightarrow$ FastAPI `data.py`)
| Method | Route | Upstream Python Route | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/upload` | Local Multer | Upload 1 (`file`) or many (`files`) CSV/Excel/ZIP files up to 100MB |
| `POST` | `/api/upload/cleanup` | Local FS | Delete temporary session file (also called via `navigator.sendBeacon`) |
| `POST` | `/api/data/load` | `POST /load` | Load single file or fuse multiple files (`merge`, `columns`, `concat`) |
| `POST` | `/api/data/combine` | `POST /load` | Combine existing uploaded files with chosen fusion mode & join key |
| `GET` | `/api/data/state` | `GET /state` | Get active session DataFrame summary, dtypes, missing counts & 50-row preview |
| `POST` | `/api/data/clean` | `POST /clean` | Execute `dropna`, `fillna`, deduplication, drop/rename columns + save Parquet snapshot |
| `POST` | `/api/data/undo` / `redo` | `POST /undo`, `/redo` | Time-travel rollback / redo across session DataFrame history stack |
| `GET` | `/api/data/export` | `GET /export` | Stream active cleaned DataFrame as `cleaned_data.csv` |
| `GET` | `/api/data/scan-pii` | `GET /scan_pii` | Regex scan for Emails, SSNs, and Credit Card patterns |
| `POST` | `/api/data/mask-data` | `POST /mask_data` | Irreversibly mask identified PII columns |
| `POST` | `/api/data/register` | `POST /register_dataset` | Register dataset in SQLite `metadata.db` |
| `GET` | `/api/data/health/:id` | `GET /check_health` | Retrieve schema health history for registered dataset |
| `POST` | `/api/data/contracts` & `validate-contract` | `POST /contracts`, `/validate_contract` | Save & validate dataset schema contracts |
| `GET` | `/api/data/drift` | `GET /drift` | Calculate PSI & Kolmogorov-Smirnov drift metrics against baseline snapshot |

### C. EDA, Features, SQL & Dashboards (`eda.py`, `data.py`)
| Method | Route | Upstream Python Route | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/data/eda` | `GET /eda` | Descriptive stats, Pearson correlations, 10-bin histograms, categories, scatter sample, boxplots |
| `GET` | `/api/data/eda-summary` | `GET /eda/summary` | Deterministic & AI-powered dataset textual summary insights |
| `GET` | `/api/data/quality` | `GET /quality` | Weighted quality score (missingness, uniqueness, completeness) |
| `GET` | `/api/data/recommend` | `GET /recommend_charts` | Auto-recommended charts tailored to numeric/categorical columns |
| `GET` | `/api/data/kpi` & `POST /api/data/kpi/calculate` | `GET /kpi`, `POST /kpi/calculate` | Auto KPI discovery & live aggregations (`sum`, `mean`, `count`, `min`, `max`, `unique`) |
| `POST` | `/api/data/feature/add` / `engineer` | `POST /feature/add`, `/feature/engineer` | Custom formula (`df.eval`), threshold, quantile, binning, interaction, encoding, PCA, selection |
| `POST` | `/api/data/features/register` & `GET /features` | `/features/register`, `/features` | Persistent feature store versioning in SQLite |
| `POST` | `/api/data/query/sql` | `POST /query/sql` | DuckDB zero-copy SQL execution against active DataFrame or file |
| `POST` | `/api/data/dashboards/save` & `GET /dashboards` | `/dashboards/save`, `/dashboards` | Persist & load 12-column custom dashboard grid JSON layouts |

### D. Machine Learning, Explainability, Batch Scoring, Jobs & DB (`ml.py`, `agent.py`, `jobs.py`, `db.py`)
| Method | Route | Upstream Python Route | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/data/train` | `POST /train` | Train & compare Scikit-Learn regression, classification, or KMeans clustering models |
| `GET` | `/api/data/model/metadata` & `download` | `GET /model/metadata`, `/model/download` | Fetch standardized active model schema & download serialized `model.pkl` |
| `POST` | `/api/data/predict` | `POST /model/predict` | Live single-record prediction with auto feature synthesis & confidence probability |
| `POST` | `/api/data/model/explain` | `POST /model/explain_prediction` | Compute per-feature SHAP / analytical local attributions ("Why This Prediction?") |
| `POST` | `/api/data/model/predict_batch` | `POST /model/predict_batch` | Chunked batch scoring for CSV/Excel with column mapping & summary stats |
| `GET` | `/api/data/model/download_batch/:id` | `GET /model/download_batch/{id}` | Download scored batch CSV with `Prediction` & `Confidence_Score` columns |
| `POST` | `/api/agent/run` & `/api/agent/sample` | `POST /agent/run`, `/agent/sample` | Execute 6-stage AutoML agent (dual-mounted at `/api/data/agent/*` too) |
| `POST` | `/api/data/jobs/submit` | `POST /jobs/submit` | Submit async background job (`agent_run` or `train`) returning `job_id` |
| `GET` | `/api/data/jobs/:id/status` & `stream` | `GET /jobs/{id}/status`, `/stream` | Poll job status or subscribe to real-time SSE (`text/event-stream`) progress logs |
| `POST` | `/api/data/connect` | `POST /connect_db` | Import dataset from PostgreSQL, MySQL, SQLite, or MongoDB into active session |
| `POST` | `/api/data/db/introspect` & `preview_table` | `POST /db/introspect`, `/db/preview_table` | Visual schema tree introspection (tables, columns, types, row counts) & preview |
| `POST` | `/api/data/ai/chat` & `analyze-drivers` | Node LLM / `POST /analyze/drivers` | Natural language chat assistant (Groq/Gemini fallback) & RF driver importance ranking |

---

## 13. Engineering Challenges and Solutions

1. **Disjoint Dataset Schema Fusion (Null Propagation)**:
   - *Root Cause*: Concatenating mismatched schemas along `axis=0` generated sparse matrices where opposite file columns became entirely null.
   - *Fix*: Built schema-overlap detection in `data.py` (`load_data`) selecting outer key `merge` when keys match, or modulo-padded horizontal merge (`axis=1`) with unique column suffixes when overlap $< 40\%$.
2. **AI Agent Model Inference Breakage**:
   - *Root Cause*: `agent_service.py` previously left `model.pkl` and `encoders.pkl` unpersisted, used inconsistent metadata keys (`feature_columns` vs `features`), and lacked raw-to-engineered transforms (`_div_`, `_log1p`) at inference time.
   - *Fix*: Persisted `model.pkl`, `encoders.pkl`, and normalized `metadata.json` at Stage 5 (`agent_service.py` lines 885–925) and added dynamic feature synthesis & label decoding in `ml.py`.
3. **Render Free-Tier Cold Starts & Multipart Field Name Errors**:
   - *Root Cause*: Cloud cold starts triggered 15s Axios `ECONNABORTED` timeouts, while single-file uploads failed with `400 Unexpected file field` on `files` vs `file`.
   - *Fix*: Increased default Axios timeout to `120,000ms`, added `getState` exponential backoff retry in `DataContext.jsx`, and normalized Multer `.any()` + client `uploadFile` single (`file`) / multi (`files`) handling.
4. **Recharts Dynamic Container Collapse**:
   - *Root Cause*: `react-grid-layout` mounted cells at `0px` height initially and conditional JSX expressions produced boolean child arrays inside `<ResponsiveContainer>`.
   - *Fix*: Enforced `min-h-[170px]`, separated KPI flex cards, and added `renderWidgetChart()` single-element guarantee (`CustomDashboard.jsx`).
5. **Unsafe Shared Global State**:
   - *Root Cause*: Concurrent users could overwrite global `state.active_df` and `state.active_model`.
   - *Fix*: Implemented `SessionState` registry keyed by `X-Session-ID` header via `contextvars.ContextVar` in `state.py` & `main.py`.
6. **Synchronous Out-of-Memory Risk in Batch & AutoML Workloads**:
   - *Root Cause*: Scoring large CSVs or cross-validating full 100k+ datasets in one step blocked request workers.
   - *Fix*: Added 5,000-row tournament subsampling (`agent_service.py`), `20,000`-row chunked batch scoring (`ml.py`), DuckDB vectorized SQL (`analytics_engine.py`), and async `BackgroundTasks` + SSE progress streaming (`jobs.py`).

---

## 14. Performance & Metrics Analysis

| Metric / Capability | Measured / Verified Value | Notes & Verification Source |
| :--- | :--- | :--- |
| **Client Production Build** | **`3.80s`** (2,718 modules bundled) | Measured via `cd client && npm run build` (`vite v7.3.1`) on 2026-11-28 |
| **Python Engine Startup & Imports** | Clean import of all routers, `state`, `analytics_engine` | Verified via `python3 -c "from app.main import app ..."` |
| **SQLite Auth Store Migration** | 4 accounts migrated & bcrypt password verified (`true`) | Verified via Node 22 `node:sqlite` initialization check |
| **Sample Dataset AutoML Tournament** | Evaluates on $\le 5,000$-row subsampled split + 10 Optuna trials (12s cap) | Configured in `data_engine/app/services/agent_service.py` |
| **Chunked Batch Inference Chunk Size** | `20,000` rows per vectorized prediction chunk | Configured in `data_engine/app/api/routers/ml.py` |
| **Large-Scale 50k+ Batch Latency & Concurrent RPS** | **Not yet benchmarked under load** | Recommended: benchmark `/model/predict_batch` with a 50k-row CSV and run `server/test-e2e-pipeline.js` |

---

## 15. Security and Reliability Engineering

### Implemented Protections
- **JWT + Bcrypt + RBAC**: 24h signed tokens (`authMiddleware.js`), 10-round salted password hashes cached cleanly (`authUtils.js`), and role guards (`authorize(roles)`).
- **Persistent Credential Storage**: Unique-email SQLite table (`server/models/users.db`) prevents duplicate registrations and survives server restarts.
- **Directory Traversal & Batch Path Sanitization**: Strict `uploadDir` containment check in `dataController.js` and `^[a-zA-Z0-9\-]+$` batch ID regex validation in `ml.py`.
- **PII Masking & Automated File Eviction**: Automated scanning/masking for emails, SSNs, and cards, plus scheduled temporary upload cleanup (`fileCleanup.js`) and tab-close `sendBeacon` cleanup (`api.js`).
- **Session Isolation**: Per-request `X-Session-ID` separation in `state.py` prevents accidental cross-session DataFrame overwrites in the Python engine.

### Known Limitations & Security Hardening Recommendations
1. **Batch Upload Size / Auth Gap on Client-Side Direct Calls**: While `/api/data/*` routes enforce JWT auth, Express `rate-limit` middleware is not yet installed; adding `express-rate-limit` on `/api/auth/login` and `/api/upload` is recommended for public deployments.
2. **SQL Table Name Parameterization in `db.py`**: `introspect_database` and `preview_table` currently interpolate `t_name` / `table_name` in `SELECT ... FROM {table_name}`; although `inspect(engine)` discovers valid table names, validating `table_name` against `inspector.get_table_names()` before querying will eliminate any SQL injection risk.
3. **Process-Local Async Job & Session Memory**: `jobs_store` in `jobs.py` and `_sessions` in `state.py` reside in Python process memory (single Uvicorn worker). Scaling across multiple containers/workers requires connecting the provisioned `REDIS_URL` and disk/object-store Parquet references.
4. **Demo Auto-Login Convenience**: `AuthContext.jsx` automatically logs in as `admin@nexusdash.com` (`admin123`) when no JWT exists for instant demo usability; disable `performAutoLogin()` for strict multi-user enterprise production.

---

## 16. Deployment & Infrastructure Guide

### 16.1 Local Native Development (3 Processes)
```bash
git clone https://github.com/om-73/nexusdash.git
cd nexusdash
chmod +x start-dev.sh
./start-dev.sh
```
Launches:
- **React Frontend**: `http://localhost:5173`
- **Node.js Gateway**: `http://localhost:5001`
- **Python Data Engine**: `http://localhost:8000`

### 16.2 Local 1-Command Free Docker Compose Stack (`docker-compose.yml`)
Includes React Client, Node Gateway, FastAPI Data Engine, **PostgreSQL 16 Alpine**, and **Redis 7 Alpine**:
```bash
docker-compose up --build
```

### 16.3 Cloud Free-Tier Hybrid Deployment
- **Frontend**: **Vercel** (`vercel.json` SPA rewrites) with `VITE_API_URL` targeting the backend API.
- **Unified Backend Container**: **Render** (`Dockerfile`, `render.yaml`) runs Node.js as PID 1 (`PORT=5001`) and spawns FastAPI internally (`SPAWN_PYTHON=true`, `PYTHON_ENGINE_URL=http://127.0.0.1:8000`).

### 16.4 Environment Variables Matrix
| Variable | Service | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `PORT` | Gateway / Engine | `5001` / `8000` | Service bind ports |
| `SPAWN_PYTHON` | Gateway | `false` (Dev) / `true` (Docker) | Spawns Uvicorn automatically under Node |
| `PYTHON_ENGINE_URL` | Gateway | `http://127.0.0.1:8000` | FastAPI internal URL |
| `JWT_SECRET` | Gateway | Dev secret string | HMAC-SHA256 signing secret (override in prod) |
| `FILE_RETENTION_HOURS` | Gateway | `24` (manual) / 30m (daemon) | Upload file retention window |
| `DATABASE_URL` | Gateway / Engine | PostgreSQL URI in Compose | Optional external DB URL |
| `REDIS_URL` | Gateway / Engine | `redis://redis:6379` in Compose | Configured for Redis scaling |
| `GEMINI_API_KEY` / `GROQ_API_KEY` | Gateway | Optional | Optional LLM enrichment (falls back gracefully if unset) |
| `VITE_API_URL` | Client | Auto-detected (`/api` or `:5001/api`) | Overrides API Gateway URL |

---

## 17. Resume-Ready Project Descriptions

### Version A: High-Impact ATS Resume Bullets (Full Stack / Backend / ML Systems)
- **Architected NexusDash, a 100% open-source AutoML & analytics platform** across React 19, Node.js Express 5, and Python FastAPI, automating profiling, self-healing cleaning, feature synthesis, 4-model tournament benchmarking, and 10-trial **Optuna TPE** Bayesian tuning.
- **Built an end-to-end inference and explainability pipeline**, supporting single-row SHAP (`TreeExplainer`/`LinearExplainer`) local attributions, interactive classification threshold tuning (`0.10`–`0.90`), and `20,000`-row chunked **Batch CSV/Excel** prediction with on-the-fly synthetic feature alignment.
- **Engineered multi-tenant & out-of-core analytics modules**, isolating user sessions via `X-Session-ID` `ContextVar` state, streaming real-time SSE background job progress, executing vectorized **DuckDB** SQL queries, and monitoring dataset health via **PSI** and **Kolmogorov-Smirnov** drift tests.
- **Designed schema fusion, persistence, and database introspection tooling**, implementing relational outer joins and modulo-padded horizontal merging, Parquet time-travel snapshots, SQLite persistent auth (`node:sqlite` + bcrypt/JWT), and an interactive SQLAlchemy schema explorer.

### Version B: Short Resume Summary (2–3 Lines)
> **NexusDash** | *React 19, Node.js Express 5, Python FastAPI, Scikit-Learn, SHAP, Optuna, DuckDB, SQLite, Docker*  
> Built a zero-cost, self-hostable AutoML & data intelligence platform automating dataset fusion, self-healing cleaning, Bayesian-tuned model tournaments, SHAP prediction explainability, chunked batch CSV/Excel scoring, statistical drift detection, and multi-page PDF reporting.

### Version C: Backend & Systems Engineering Emphasis
> **NexusDash — Polyglot Data & ML Platform**: Engineered an Express 5 reverse-proxy supervisor orchestrating a FastAPI Python ML engine via child-process spawning, `ContextVar` multi-tenant session isolation, SSE async job streaming, chunked batch scoring, SQLite persistent auth, DuckDB SQL querying, and automated PII/file-lifecycle hygiene.

---

## 18. ATS Keyword Taxonomy

- **Languages**: Python 3.11, JavaScript (ES6+), SQL, HTML5, CSS3.
- **Backend & Distributed Concepts**: FastAPI, Uvicorn, Node.js, Express 5, REST APIs, Server-Sent Events (SSE), BackgroundTasks, Reverse Proxy, Child-Process Supervision, Multi-Tenancy (`ContextVar`), Timeout & Backoff Resilience.
- **Machine Learning & AutoML**: Scikit-Learn, AutoML, Optuna (Bayesian TPE), SHAP (`TreeExplainer`, `LinearExplainer`), Batch Inference, Feature Engineering, Label Encoding, Decision Threshold Tuning, KMeans Clustering, Ensemble Trees.
- **Data Engineering & Observability**: Pandas, NumPy, DuckDB, Polars, SciPy, PyArrow, Parquet Snapshots, Time-Travel Versioning, Schema Fusion, Data Drift Detection (PSI, Kolmogorov-Smirnov), Data Contracts, PII Masking.
- **Databases & Frontend**: SQLite (`node:sqlite`, `sqlite3`), PostgreSQL, MySQL, MongoDB, SQLAlchemy, PyMongo, React 19, Vite, Tailwind CSS v4, Recharts, React-Grid-Layout, jsPDF.
- **Security & DevOps**: JWT Authentication, Bcrypt, RBAC, Directory Traversal Defense, Audit Logging, Docker, Docker Compose, Vercel, Render.

---

## 19. Technical Interview Questions & Answers

### Basic Questions
**Q1: What is NexusDash and what problem did you solve?**  
*A*: NexusDash is a self-hostable, zero-cost AutoML and analytics platform. It removes the manual friction between raw data files/databases and production insights by automating schema fusion, cleaning, feature engineering, multi-model tournament benchmarking + Optuna tuning, local SHAP explanations, batch CSV/Excel scoring, and adaptive KPI dashboards in one unified app.

**Q2: Why did you choose React + Node.js Express + Python FastAPI instead of a pure Python or pure Node backend?**  
*A*: Each runtime plays to its strengths: React 19 renders complex interactive grid dashboards and client-side PDFs cleanly; Node.js Express handles JWT auth, Multer 100MB uploads, audit logging, optional LLM fallbacks, and process supervision efficiently; Python FastAPI gives native access to Scikit-Learn, SHAP, Optuna, DuckDB, Pandas, PyArrow, and SciPy.

### Intermediate Questions
**Q3: How does the AI Agent stay connected to live single-row and batch prediction?**  
*A*: During Stage 5 of `agent_service.py`, the crowned champion model is serialized to `models/model.pkl`, all feature/target `LabelEncoder` instances to `models/encoders.pkl`, and normalized feature/target metadata to `models/metadata.json`. During inference (`ml.py`), if a test row or batch CSV omits engineered `_div_` or `_log1p` features created during training, NexusDash synthesizes them on the fly, safely encodes unseen categories, predicts in `20,000`-row chunks, and decodes target labels back to strings.

**Q4: How did you solve disjoint multi-file merges without creating mostly null tables?**  
*A*: In `data_engine/app/api/routers/data.py`, `load_data()` computes column overlap. If datasets share join keys (`merge`), it executes a clean outer join; if schemas are disjoint (overlap $< 40\%$), it performs a horizontal (`axis=1`) padded merge with collision suffixes (`_2`) and modulo row replication (`(max_len // len(d)) + 1`) so every row retains complete feature values.

**Q5: How do you explain individual predictions to non-technical users?**  
*A*: After every single-row prediction in `ModelPrediction.jsx`, the client calls `POST /model/explain_prediction`. The backend selects `shap.TreeExplainer` for tree ensembles or `shap.LinearExplainer` for linear models (with analytical deviation attribution as fallback) and returns the baseline value plus top positive and negative feature drivers. For binary/classification tasks, users can also drag a Decision Threshold Slider (`0.10`–`0.90`) to explore precision vs. recall sensitivity dynamically.

### Advanced System Design Questions
**Q6: How did you eliminate global state collisions, and what is still needed for horizontal multi-pod scaling?**  
*A*: I replaced global module variables in `data_engine/app/core/state.py` with a thread-safe `SessionState` registry keyed by `X-Session-ID` HTTP headers via Python's `contextvars.ContextVar`, with 2-hour idle TTL eviction. Because `_sessions` and `jobs_store` currently live inside a single Uvicorn process's memory, scaling horizontally across multiple containers requires externalizing session DataFrames to Parquet files on shared object storage (S3/MinIO) with Redis pointing to keys, and backing `/jobs` with Celery + Redis workers.

**Q7: How does NexusDash prevent data drift and schema breakage?**  
*A*: Every dataset ingestion and cleaning step logs a Parquet snapshot and schema hash in `metadata.db` (`MetadataStore.log_run`). The `GET /drift` endpoint in `analytics_engine.py` compares the active numeric distributions against baseline snapshots using 10-bin Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov (`ks_2samp`) $p$-values, flagging moderate ($PSI \ge 0.10$) or significant ($PSI \ge 0.25$) shifts before model accuracy silently degrades.

**Q8: How did you optimize performance for large datasets under free-tier hardware constraints?**  
*A*: Four mechanisms: (1) 5,000-row stratified tournament subsampling in `agent_service.py` before full-partition champion fitting & 10-trial time-bounded Optuna search; (2) `20,000`-row chunked batch scoring in `ml.py`; (3) Vectorized DuckDB in-process SQL (`analytics_engine.py`); and (4) 100k-row sampling for missing-value profiling on $>300\text{k}$-row frames (`utils.py`).

---

## 20. Project Improvement Roadmap

### High Priority (Production Hardening)
- [ ] **Validate Table Names Against Introspected Schema (`db.py`)**: Enforce allowlist check against `inspector.get_table_names()` in `preview_table` and `introspect_database` to prevent SQL identifier injection.
- [ ] **Add Express Rate Limiting (`server/index.js`)**: Protect `/api/auth/*`, `/api/upload`, and `/api/agent/*` using `express-rate-limit`.
- [ ] **Automated Pytest & Vitest Suite**: Add automated API and UI regression suites covering 50k-row batch scoring, SHAP output shapes, Optuna trials, and session isolation.

### Medium Priority (Scalability & Worker Decoupling)
- [ ] **Wire Redis + Celery Workers (`docker-compose.yml`)**: Move `_sessions` (`state.py`) and `jobs_store` (`jobs.py`) from in-memory dicts to Redis + Parquet shared paths so multiple Uvicorn workers can scale horizontally.
- [ ] **UI Wiring for SQL Lab & Drift Alerts**: Expose interactive SQL query workbench and drift alert badges directly inside `EDA.jsx` / `DataClean.jsx` connected to existing `/api/data/query/sql` and `/api/data/drift` APIs.

### Advanced (Enterprise Governance)
- [ ] **Disable Demo Auto-Login Behind Env Flag**: Gate `AuthContext.jsx` auto-login (`admin@nexusdash.com`) behind `VITE_ENABLE_DEMO_LOGIN=true` for strict production deployments.
- [ ] **OpenTelemetry / Prometheus Metrics**: Export API latency, batch throughput, and Optuna tuning telemetry.

---

## 21. Source Code Traceability Matrix

| Feature / Engineering Claim | Verified Source File | Symbol / Endpoint | Line Range |
| :--- | :--- | :--- | :--- |
| **Multi-Tenant Session Registry** | `data_engine/app/core/state.py` | `SessionState`, `get_session()` | [L10–L65](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/core/state.py#L10-L65) |
| **Session Header Middleware (`X-Session-ID`)** | `data_engine/app/main.py` | `session_middleware()` | [L16–L24](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/main.py#L16-L24) |
| **6-Stage AutoML + Optuna Tuning** | `data_engine/app/services/agent_service.py` | `run_autonomous_agent()`, Stage 4b | [L257–L925](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/services/agent_service.py#L257-L925) |
| **Dashboard Blueprint Synthesis** | `data_engine/app/services/agent_service.py` | `agent_custom_dashboard` | [L1194–L1240](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/services/agent_service.py#L1194-L1240) |
| **Model Artifact Loader & Synthesis** | `data_engine/app/api/routers/ml.py` | `_load_model_artifacts()`, `predict_model()` | [L24–L531](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/api/routers/ml.py#L24-L531) |
| **Chunked Batch Inference (CSV/Excel)** | `data_engine/app/api/routers/ml.py` | `predict_batch()`, `download_batch()` | [L533–L766](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/api/routers/ml.py#L533-L766) |
| **SHAP Local Prediction Explainability** | `data_engine/app/api/routers/ml.py` | `explain_prediction()` | [L768–L908](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/api/routers/ml.py#L768-L908) |
| **Inference UI (Batch, SHAP, Threshold)** | `client/src/pages/ModelPrediction.jsx` | `ModelPrediction` | [L1–L520](file:///Users/omprakashsingh/Downloads/nexusdash-/client/src/pages/ModelPrediction.jsx#L1-L520) |
| **Persistent SQLite User Database** | `server/utils/authDb.js`, `server/utils/authUtils.js` | `authDb`, `initializeDefaultUser()` | [authDb.js](file:///Users/omprakashsingh/Downloads/nexusdash-/server/utils/authDb.js) |
| **Async Background Jobs & SSE Stream** | `data_engine/app/api/routers/jobs.py` | `submit_job()`, `stream_job_progress()` | [jobs.py](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/api/routers/jobs.py) |
| **DuckDB Vectorized SQL & PSI/KS Drift** | `data_engine/app/services/analytics_engine.py` | `AnalyticsEngine.execute_sql()`, `detect_dataset_drift()` | [analytics_engine.py](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/services/analytics_engine.py) |
| **Drift & SQL Routes** | `data_engine/app/api/routers/data.py` | `execute_sql_query()`, `get_data_drift()` | [L640–L682](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/api/routers/data.py#L640-L682) |
| **3-Mode Multi-File Schema Fusion** | `data_engine/app/api/routers/data.py` | `_read_single_file_to_df()`, `load_data()` | [L40–L266](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/api/routers/data.py#L40-L266) |
| **Visual DB Introspection & Preview** | `data_engine/app/api/routers/db.py`, `client/src/components/DatabaseModal.jsx` | `introspect_database()`, `preview_table()` | [db.py](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/api/routers/db.py) |
| **Multi-Page Executive PDF Generator** | `client/src/components/ReportGenerator.jsx` | `ReportGenerator` | [ReportGenerator.jsx](file:///Users/omprakashsingh/Downloads/nexusdash-/client/src/components/ReportGenerator.jsx) |
| **12-Col Responsive Chart & Sanitizer** | `client/src/pages/CustomDashboard.jsx` | `renderWidgetChart()`, `processData()` | [CustomDashboard.jsx](file:///Users/omprakashsingh/Downloads/nexusdash-/client/src/pages/CustomDashboard.jsx) |
| **Parquet Snapshots & SQLite Metadata** | `data_engine/app/services/utils.py`, `data_engine/metadata_store.py` | `save_snapshot()`, `MetadataStore` | [utils.py](file:///Users/omprakashsingh/Downloads/nexusdash-/data_engine/app/services/utils.py) |
| **Gateway Orchestrator & `SPAWN_PYTHON`** | `server/index.js`, `server/controllers/dataController.js` | `SPAWN_PYTHON`, `processUpload()` | [server/index.js](file:///Users/omprakashsingh/Downloads/nexusdash-/server/index.js) |
| **LLM 6s Race & Fallbacks** | `server/controllers/agentController.js`, `server/utils/gemini.js`, `groq.js` | `runAgent()`, `chat()` | [agentController.js](file:///Users/omprakashsingh/Downloads/nexusdash-/server/controllers/agentController.js) |
| **Local Zero-Cost Docker & FOSS Guide** | `docker-compose.yml`, `FREE_RESOURCES.md` | Multi-service FOSS stack | [docker-compose.yml](file:///Users/omprakashsingh/Downloads/nexusdash-/docker-compose.yml) |

---
*NexusDash Master Project Documentation — Consolidated & Verified against Active Codebase: 2026-12-09.*
