# ResumeIQ – Intelligent Resume Analyzer and Job Matcher

Full-stack application that analyzes PDF resumes against job descriptions using TF-IDF and sentence-transformer semantic matching, then provides actionable improvement recommendations.

## Product Vision

ResumeIQ helps job seekers understand how well their resume matches a target job description and what to improve. A future expansion adds a **Job Application Tracker** (Excel-like table, CRUD, status tracking, dashboard statistics, optional permission-gated Gmail integration) to form a complete Job Search Management Platform.

## Planned Stack

- Python, Pandas, NumPy, Scikit-learn
- NLP, Sentence Transformers (`all-MiniLM-L6-v2`)
- FastAPI (backend)
- React + Vite (frontend)
- SQLite (deferred; added only when needed)

## Project Status: Phase 1 Complete

Backend scaffolding is in place with a FastAPI health-check endpoint and CORS configured for local React development. ML components, database, frontend, and job tracker are **not** implemented in Phase 1.

## Roadmap

| Phase | Focus |
|-------|-------|
| Phase 1 | Backend scaffolding + FastAPI health (complete) |
| Phase 2 | Resume ingestion, preprocessing, skills taxonomy |
| Phase 3 | TF-IDF + sentence-transformer matching |
| Phase 4 | Recommendations + experimental hybrid scoring |
| Phase 5 | React frontend: resume analyzer dashboard |
| Phase 6 | Job Application Tracker MVP (table, CRUD, status, dashboard stats) |
| Phase 7 | Gmail integration (optional, permission-gated) |
| Phase 8 | Testing, polish, deployment prep |

Job Application Tracker requirements (future phase): Excel-like editable application table, add/edit/delete/search, fields for company/title/location/link/date/resume version, status enum (Saved, Applied, Assessment, Interview Scheduled, Interview Completed, Next Round, Offer Received, Rejected, Withdrawn), interview dates, recruiter details, notes, next actions, dashboard statistics, filtering and sorting, optional user-permissioned Gmail integration.

## Getting Started

### Prerequisites

Python 3.9+ is required.

### 1. Create a virtual environment

```bash
python -m venv venv
```

### 2. Activate the virtual environment

macOS / Linux:

```bash
source venv/bin/activate
```

Windows (PowerShell):

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Phase 1 dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. Run the backend

```bash
uvicorn backend.app.main:app --reload --port 8000
```

### 5. Verify the health endpoint

```bash
curl http://localhost:8000/api/v1/health
```

Expected response:

```json
{
  "status": "healthy",
  "service": "resumeiq-backend",
  "version": "0.1.0"
}
```

### 6. Run tests

```bash
pytest backend/tests/ -v
```

### 7. Deactivate the virtual environment

```bash
deactivate
```

## Project Structure

```
resume-iq/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app factory, CORS, routers
│   │   ├── core/
│   │   │   └── config.py        # Application settings
│   │   ├── api/v1/endpoints/    # API route handlers (health only in Phase 1)
│   │   ├── ml/                  # Placeholder for ML components (Phase 2+)
│   │   ├── schemas/             # Placeholder for Pydantic schemas (Phase 2+)
│   │   └── db/                  # Placeholder for database layer (deferred)
│   ├── tests/
│   │   └── test_health.py       # Unit tests for health endpoint
│   └── requirements.txt         # Phase 1 dependencies only
├── frontend/                    # Not created in Phase 1
├── .gitignore
└── README.md
```

## Security Notes

- Never commit `.env` files, uploaded resumes, or personal data.
- Sample resumes and job descriptions for testing must be synthetic only.
- Large ML models are not downloaded during Phase 1.