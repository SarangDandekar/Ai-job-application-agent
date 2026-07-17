# AI Job Application Agent

Multi-agent system that reads your resume + a job description, scores ATS fit with **FAISS** semantic matching, suggests missing skills, generates a tailored resume & cover letter, optionally emails the application, and tracks everything in a database.

Built as a portfolio project for **AI Engineer** roles.

---

## Features

| Agent | What it does |
|--------|----------------|
| **Resume Analyzer** | Extracts skills, experience, education, strengths |
| **ATS Checker** | Hybrid score = keyword coverage + FAISS cosine similarity |
| **Resume Modifier** | JD-tailored rewrite (never invents fake experience) |
| **Cover Letter Generator** | Role-specific professional letter |
| **Job Search Agent** | Parses JDs + demo AI/ML job catalog |
| **Email Agent** | Optional SMTP apply (Gmail App Password) |

**Orchestration:** [LangGraph](https://langchain-ai.github.io/langgraph/) pipeline  
**API:** FastAPI · **UI:** Streamlit · **DB:** PostgreSQL (SQLite for local demo)

---

## Architecture

```
Resume + JD
    │
    ▼
┌─────────────────────────────────────────┐
│              LangGraph                   │
│  analyze_resume → parse_job → ats_check │
│       → modify_resume → cover_letter     │
└─────────────────────────────────────────┘
    │
    ├── FastAPI  (/analyze, /applications, /email/send)
    ├── Streamlit UI
    └── PostgreSQL / SQLite tracker
```

---

## Tech Stack

- **Python 3.10+**
- **LangGraph / LangChain** — multi-agent orchestration
- **OpenAI or Gemini** — LLM backend (switch via `.env`)
- **FAISS** — semantic resume↔JD similarity
- **FastAPI** — REST API
- **Streamlit** — interactive dashboard
- **SQLAlchemy + PostgreSQL** (SQLite default for zero-setup demo)
- **pypdf / python-docx** — resume parsing

---

## Quick Start

### 1. Clone & install

```bash
cd "ai job application"
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment

```bash
copy .env.example .env   # Windows
# cp .env.example .env   # macOS / Linux
```

Edit `.env` and set at least one LLM key:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...

# OR
# LLM_PROVIDER=gemini
# GEMINI_API_KEY=...
```

> Agents degrade gracefully without an API key (keyword-only ATS + template cover letter), but LLM mode is recommended for demos.

### 3. Run Streamlit (all-in-one)

```bash
streamlit run streamlit_app.py
```

Open http://localhost:8501

### 4. Run FastAPI (optional)

```bash
uvicorn app.main:app --reload --port 8000
```

Docs: http://localhost:8000/docs

In the Streamlit sidebar / Apply page, tick **Use FastAPI backend** to call the API instead of the in-process pipeline.

---

## Sample data

Try the included samples:

- `samples/sample_resume.txt`
- `samples/sample_job.txt`

Paste both into the **Apply Pipeline** page and click **Run AI Pipeline**.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health + config flags |
| `POST` | `/analyze` | Full LangGraph pipeline (JSON) |
| `POST` | `/analyze/upload` | Pipeline with resume file upload |
| `GET` | `/applications` | List tracked applications |
| `GET` | `/applications/{id}` | Get one application |
| `POST` | `/email/send` | Send application via SMTP |
| `POST` | `/jobs/search` | Demo job catalog search |

---

## PostgreSQL (production)

Default uses SQLite (`./data/applications.db`). For PostgreSQL:

```env
DATABASE_URL=postgresql://user:password@localhost:5432/ai_job_agent
```

```sql
CREATE DATABASE ai_job_agent;
```

Tables are created automatically on startup via SQLAlchemy.

---

## Email apply (optional)

1. Enable 2FA on Gmail  
2. Create an [App Password](https://myaccount.google.com/apppasswords)  
3. Set in `.env`:

```env
SMTP_USER=you@gmail.com
SMTP_PASSWORD=xxxx-xxxx-xxxx-xxxx
SMTP_FROM=you@gmail.com
```

---

## Project structure

```
ai job application/
├── app/
│   ├── agents/          # 6 specialized agents
│   ├── graph/           # LangGraph pipeline
│   ├── models/          # Pydantic + SQLAlchemy
│   ├── utils/           # FAISS, keywords, resume parser
│   ├── config.py
│   ├── llm.py
│   └── main.py          # FastAPI
├── samples/
├── streamlit_app.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## Resume talking points (for interviews)

- Designed a **multi-agent LangGraph** workflow with typed state and sequential agent nodes  
- Implemented **hybrid ATS scoring** (keyword overlap + FAISS semantic similarity)  
- Built a **FastAPI** service with application tracking on **PostgreSQL/SQLite**  
- Shipped a **Streamlit** UI for end-to-end demos (upload → score → tailor → email)  
- Supported **dual LLM providers** (OpenAI / Gemini) behind a single factory  

---

## License

MIT — use freely for portfolio / learning.
