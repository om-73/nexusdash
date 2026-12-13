# NexusDash • 100% Free & Open-Source Architecture Audit & Resource Guide

> **Zero Paid APIs • Zero Paid Cloud Databases • Zero Recurring Subscriptions • 100% Self-Hostable**

NexusDash is architected from the ground up to deliver enterprise-tier AutoML, statistical data profiling, visual database schema exploration, and batch machine learning inference using **exclusively free and open-source software (FOSS)**.

---

## 1. Architectural Philosophy & Zero-Cost Guarantee

| Dimension | Enterprise Proprietary Model | NexusDash FOSS Architecture | Cost to Run |
|---|---|---|---|
| **Frontend UI** | Tableau / Looker Embedded ($50–$150/user/mo) | **React 19 + Tailwind CSS + Lucide Icons + Recharts** | **\$0.00** |
| **API Gateway** | Kong Enterprise / AWS API Gateway ($100+/mo) | **Node.js Express 5 Gateway** with SQLite session store | **\$0.00** |
| **Data Engine & ML** | DataRobot / Databricks / SageMaker ($1,000+/mo) | **Python 3.11 FastAPI + Scikit-Learn + SciPy** | **\$0.00** |
| **Batch Inference** | AWS Batch / SageMaker Batch Transform ($0.20/hr+) | **Chunked Pandas & Vectorized Numpy Streamer** | **\$0.00** |
| **Explainability** | Proprietary Explainable AI Suites | **SHAP (Lundberg et al.) + Analytical Local Attribution** | **\$0.00** |
| **Hyperparameter Tuning** | Cloud HPO Services (Google Cloud Vertex HPO) | **Optuna Bayesian TPE Optimization** (Akiba et al.) | **\$0.00** |
| **Analytical Querying** | Snowflake / BigQuery ($3–$5/credit) | **DuckDB In-Process Vectorized SQL + SQLite In-Memory** | **\$0.00** |
| **Drift Detection** | WhyLabs / Arize AI / Fiddler ($500+/mo) | **Two-Sample Kolmogorov-Smirnov Test & PSI (SciPy)** | **\$0.00** |
| **Executive Reports** | Adobe Document Cloud / PDF Services | **jsPDF + html-to-image (Client-Side Rendering)** | **\$0.00** |
| **Authentication & Store** | Auth0 / Okta ($23–$100/mo) | **Persistent SQLite (`node:sqlite`) & Free PostgreSQL** | **\$0.00** |

---

## 2. Dependency Audit & Open-Source Licenses

All core and optional dependencies carry permissive, commercially viable open-source licenses allowing unlimited personal, academic, and commercial use without royalties.

### Python Data Engine (`data_engine/requirements.txt`)

| Package | Version | License | Primary Purpose | Memory Footprint |
|---|---|---|---|---|
| **FastAPI** | `>=0.110.0` | **MIT** | High-concurrency async REST API & SSE streaming | ~35 MB base |
| **Uvicorn** | `>=0.28.0` | **BSD-3-Clause** | Lightning-fast ASGI web server implementation | ~15 MB |
| **Scikit-Learn** | `>=1.4.0` | **BSD-3-Clause** | Classical ML algorithms (RF, GBDT, Ridge, KMeans, etc.) | ~90 MB |
| **SciPy** | `>=1.11.0` | **BSD-3-Clause** | KS-test drift statistics, distribution metrics, PSI | ~70 MB |
| **SHAP** | `>=0.44.0` | **MIT** | TreeExplainer & LinearExplainer prediction attributions | ~120 MB (on demand) |
| **Optuna** | `>=3.5.0` | **MIT** | Bayesian hyperparameter optimization (TPE sampler) | ~40 MB |
| **DuckDB** | `>=0.10.0` | **MIT** | Vectorized out-of-core SQL engine for large datasets | ~25 MB |
| **Polars** | `>=0.20.0` | **MIT** | Fast multithreaded columnar evaluation (lazy frames) | ~30 MB |
| **Pandas** | `>=2.2.0` | **BSD-3-Clause** | Tabular manipulation, schema parsing, missing value handling | ~80 MB |
| **NumPy** | `>=1.26.0` | **BSD-3-Clause** | Vectorized linear algebra and array transformations | ~25 MB |
| **SQLAlchemy** | `>=2.0.0` | **MIT** | Universal database connection pooling and introspection | ~20 MB |
| **PyArrow** | `>=15.0.0` | **Apache 2.0** | Zero-copy columnar memory format and Parquet storage | ~50 MB |
| **openpyxl** | `>=3.1.0` | **MIT** | Multi-sheet Excel spreadsheet parsing (`.xlsx`, `.xls`) | ~18 MB |

### Node.js API Gateway (`server/package.json`)

| Package | Version | License | Primary Purpose |
|---|---|---|---|
| **Express** | `^5.2.1` | **MIT** | HTTP Routing, middleware, security headers, rate limiting |
| **node:sqlite** | Built-in (Node 22+) | **Node.js License** | Zero-dependency persistent SQLite storage with transactions |
| **bcryptjs** | `^2.4.3` | **MIT** | Secure one-way adaptive password hashing (10 rounds) |
| **jsonwebtoken** | `^9.0.2` | **MIT** | Stateless HMAC-SHA256 bearer tokens with 24h expiration |
| **multer** | `^2.0.2` | **MIT** | Streaming multi-part form-data file upload processing |
| **axios** | `^1.13.2` | **MIT** | Reverse-proxy communication between Gateway & Data Engine |
| **cors** | `^2.8.5` | **MIT** | Cross-Origin Resource Sharing security enforcement |

### React Frontend (`client/package.json`)

| Package | Version | License | Primary Purpose |
|---|---|---|---|
| **React** | `^19.0.0` | **MIT** | Reactive virtual DOM rendering and component lifecycle |
| **Vite** | `^7.3.1` | **MIT** | Sub-second HMR bundler and tree-shaken production compiler |
| **Tailwind CSS** | `^4.0.0` | **MIT** | Utility-first responsive styling and micro-interactions |
| **Lucide React** | `^1.16.0` | **ISC** | Accessible, lightweight SVG icon system |
| **Recharts** | `^2.15.0` | **MIT** | Declarative charting library for distributions and drivers |
| **jsPDF** | `^4.2.1` | **MIT** | Client-side vector PDF generation and pagination |
| **html-to-image** | `^1.11.13` | **MIT** | DOM-to-canvas pixel rasterization for executive reports |

---

## 3. Production Resource Footprint & Hardware Compatibility

NexusDash is engineered to run smoothly on minimal consumer-grade hardware or free-tier hosting:

- **Minimum Local Hardware Requirements**:
  - **CPU**: 2 Cores (Intel, AMD, or Apple Silicon M1/M2/M3)
  - **RAM**: 2 GB Available RAM
  - **Disk**: 1 GB Free Disk Space
- **Recommended Production Environment**:
  - **CPU**: 4 Cores
  - **RAM**: 4 GB to 8 GB RAM
  - **Storage**: 10 GB SSD for datasets and models

---

## 4. Local One-Command Orchestration (`docker-compose.yml`)

Run the complete multi-tier platform locally with zero external dependencies:

```bash
docker-compose up --build
```

### Exposed Endpoints:
- **Frontend Dashboard**: `http://localhost:5173`
- **Node.js API Gateway**: `http://localhost:5001`
- **Python FastAPI Engine**: `http://localhost:8000`
- **PostgreSQL Database**: `localhost:5432` (`user: nexus`, `password: nexuspass`, `db: nexusdash`)
- **Redis Cache**: `localhost:6379`

---

## 5. Free-Tier Cloud Deployment Guide

NexusDash can be deployed to public cloud platforms at **\$0/month** using generous free-tier offerings:

1. **Frontend (Vercel / Cloudflare Pages / Netlify)**:
   - Free bandwidth and global edge CDN.
   - Deploy `client/` directory with `npm run build` output `dist/`.
2. **API Gateway & Data Engine (Render / Railway / Fly.io Free Tiers)**:
   - Run Node.js gateway and Python engine on free web services or container instances.
   - Built-in cold start resilience (120s axios timeout + automatic exponential backoff retry).
3. **Persistent Database (Supabase / Neon / Render PostgreSQL)**:
   - Free PostgreSQL tier with 500MB storage and connection pooling.
   - Alternatively, use the built-in SQLite file storage (`server/models/users.db`) with zero external database requirements.
