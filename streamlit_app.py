"""
AI Job Application Agent — Streamlit UI
Run: streamlit run streamlit_app.py
API should be running at http://localhost:8000 (optional — local pipeline also works).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import requests
import streamlit as st

# Ensure project root is on path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.graph.pipeline import run_pipeline
from app.agents.job_search import suggest_demo_jobs
from app.agents.email_agent import build_email_body, send_application_email
from app.models.database import Application, init_db, get_engine
from app.utils.resume_parser import extract_text_from_file, save_upload
from sqlalchemy.orm import sessionmaker

settings = get_settings()
API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="AI Job Application Agent",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styles ──────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Instrument+Serif:ital@0;1&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .hero-title {
        font-family: 'Instrument Serif', serif;
        font-size: 2.6rem;
        line-height: 1.15;
        margin-bottom: 0.25rem;
    }
    .hero-sub { color: #5a6570; font-size: 1.05rem; margin-bottom: 1.5rem; }
    .score-big {
        font-family: 'Instrument Serif', serif;
        font-size: 3.2rem;
        font-weight: 400;
        line-height: 1;
    }
    .tag {
        display: inline-block;
        padding: 0.2rem 0.55rem;
        margin: 0.15rem;
        background: #e8f0ea;
        color: #1e3d2f;
        border-radius: 4px;
        font-size: 0.8rem;
    }
    .tag-miss {
        background: #fce8e6;
        color: #7a241c;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f2b1f 0%, #1a3d2e 55%, #243d32 100%);
    }
    div[data-testid="stSidebar"] * { color: #e8f0ea !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def score_color(score: float) -> str:
    if score >= 75:
        return "#1a7a4c"
    if score >= 50:
        return "#b86e00"
    return "#b3261e"


def init_session():
    defaults = {
        "result": None,
        "resume_text": "",
        "application_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session()


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### AI Job Agent")
    st.caption("LangGraph · FAISS · FastAPI · Streamlit")
    page = st.radio(
        "Navigate",
        ["🚀 Apply Pipeline", "🔍 Job Search", "📋 Tracker", "ℹ️ About"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(f"**LLM:** `{settings.llm_provider}`")
    st.markdown(f"**LLM ready:** `{'yes' if settings.has_llm else 'no — set API key'}`")
    st.markdown(f"**Email:** `{'configured' if settings.has_email else 'optional'}`")


# ── Page: Apply Pipeline ────────────────────────────────────────────────────
if page.startswith("🚀"):
    st.markdown('<p class="hero-title">AI Job Application Agent</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">Upload your resume + paste a JD → ATS score, missing skills, '
        "tailored resume & cover letter in one LangGraph pipeline.</p>",
        unsafe_allow_html=True,
    )

    col_l, col_r = st.columns([1, 1], gap="large")

    with col_l:
        st.subheader("1. Your Resume")
        upload = st.file_uploader("PDF / DOCX / TXT", type=["pdf", "docx", "txt"])
        resume_manual = st.text_area(
            "Or paste resume text",
            height=220,
            value=st.session_state.resume_text,
            placeholder="Paste your resume here…",
        )

    with col_r:
        st.subheader("2. Target Job")
        job_title = st.text_input("Job title", placeholder="e.g. AI Engineer")
        company = st.text_input("Company", placeholder="e.g. NovaLabs")
        job_description = st.text_area(
            "Job description",
            height=220,
            placeholder="Paste the full job description…",
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        do_tailor = st.checkbox("Tailor resume", value=True)
    with c2:
        do_cover = st.checkbox("Generate cover letter", value=True)
    with c3:
        use_api = st.checkbox("Use FastAPI backend", value=False)

    if st.button("Run AI Pipeline", type="primary", use_container_width=True):
        resume_text = resume_manual.strip()
        if upload is not None:
            path = save_upload(upload.getvalue(), upload.name, settings.upload_dir)
            try:
                resume_text = extract_text_from_file(path)
            except Exception as exc:
                st.error(f"Could not parse file: {exc}")
                st.stop()

        if not resume_text or not job_description.strip():
            st.warning("Please provide both a resume and a job description.")
            st.stop()

        st.session_state.resume_text = resume_text

        with st.spinner("Agents running: Resume Analyzer → Job Parser → ATS → Modifier → Cover Letter…"):
            try:
                if use_api:
                    resp = requests.post(
                        f"{API_URL}/analyze",
                        json={
                            "resume_text": resume_text,
                            "job_description": job_description,
                            "job_title": job_title,
                            "company": company,
                            "tailor_resume": do_tailor,
                            "generate_cover_letter": do_cover,
                        },
                        timeout=180,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    st.session_state.result = data["result"]
                    st.session_state.application_id = data.get("application_id")
                else:
                    result = run_pipeline(
                        resume_text=resume_text,
                        job_description=job_description,
                        job_title=job_title,
                        company=company,
                        tailor_resume=do_tailor,
                        generate_cover_letter=do_cover,
                    )
                    # Persist locally
                    init_db()
                    engine = get_engine()
                    Session = sessionmaker(bind=engine)
                    db = Session()
                    missing = result.ats_result.missing_skills if result.ats_result else []
                    row = Application(
                        job_title=job_title or (result.jobs[0].title if result.jobs else ""),
                        company=company or (result.jobs[0].company if result.jobs else ""),
                        job_description=job_description,
                        resume_text=(
                            result.tailored_resume.content
                            if result.tailored_resume
                            else resume_text
                        ),
                        cover_letter=(
                            result.cover_letter.content if result.cover_letter else ""
                        ),
                        ats_score=result.ats_result.score if result.ats_result else 0.0,
                        status="ready",
                        missing_skills=json.dumps(missing),
                    )
                    db.add(row)
                    db.commit()
                    db.refresh(row)
                    st.session_state.application_id = row.id
                    db.close()
                    st.session_state.result = result.model_dump()
            except Exception as exc:
                st.error(f"Pipeline failed: {exc}")
                st.stop()

        st.success("Pipeline complete.")

    # ── Results ──────────────────────────────────────────────────────────────
    result = st.session_state.result
    if result:
        ats = result.get("ats_result") or {}
        analysis = result.get("resume_analysis") or {}
        tailored = result.get("tailored_resume") or {}
        cover = result.get("cover_letter") or {}

        st.divider()
        st.subheader("Results")

        m1, m2, m3, m4 = st.columns(4)
        score = float(ats.get("score") or 0)
        with m1:
            st.markdown(
                f'<p class="score-big" style="color:{score_color(score)}">{score:.0f}</p>'
                "<small>ATS Score</small>",
                unsafe_allow_html=True,
            )
        with m2:
            st.metric("Keyword coverage", f"{ats.get('keyword_coverage', 0):.0f}%")
        with m3:
            st.metric("Semantic similarity", f"{float(ats.get('semantic_similarity') or 0):.0%}")
        with m4:
            st.metric("Application ID", st.session_state.application_id or "—")

        t1, t2, t3, t4 = st.tabs(
            ["ATS Insights", "Resume Analysis", "Tailored Resume", "Cover Letter"]
        )

        with t1:
            matched = ats.get("matched_keywords") or []
            missing = ats.get("missing_skills") or ats.get("missing_keywords") or []
            st.markdown("**Matched keywords**")
            st.markdown(
                " ".join(f'<span class="tag">{k}</span>' for k in matched[:30]) or "_None_",
                unsafe_allow_html=True,
            )
            st.markdown("**Missing / suggested skills**")
            st.markdown(
                " ".join(f'<span class="tag tag-miss">{k}</span>' for k in missing[:20])
                or "_None_",
                unsafe_allow_html=True,
            )
            st.markdown("**Recommendations**")
            for tip in ats.get("recommendations") or []:
                st.markdown(f"- {tip}")

        with t2:
            st.write(f"**Name:** {analysis.get('name', '—')}")
            st.write(f"**Email:** {analysis.get('email', '—')}")
            st.write(f"**YOE:** {analysis.get('years_of_experience', '—')}")
            st.write("**Summary:**", analysis.get("summary", ""))
            st.write("**Skills:**", ", ".join(analysis.get("skills") or []))
            st.write("**Strengths:**", ", ".join(analysis.get("strengths") or []))
            st.write("**Gaps:**", ", ".join(analysis.get("gaps") or []))

        with t3:
            content = tailored.get("content") or ""
            st.text_area("Tailored resume", content, height=360, key="out_resume")
            if tailored.get("changes_made"):
                st.markdown("**Changes made**")
                for c in tailored["changes_made"]:
                    st.markdown(f"- {c}")
            st.download_button(
                "Download tailored resume (.txt)",
                data=content,
                file_name="tailored_resume.txt",
                mime="text/plain",
            )

        with t4:
            letter = cover.get("content") or ""
            subject = cover.get("subject") or ""
            st.text_input("Email subject", subject, key="out_subject")
            st.text_area("Cover letter", letter, height=300, key="out_cover")
            st.download_button(
                "Download cover letter (.txt)",
                data=letter,
                file_name="cover_letter.txt",
                mime="text/plain",
            )

            st.markdown("#### Optional: Send via Email")
            recipient = st.text_input("Recipient HR email", placeholder="hr@company.com")
            if st.button("Send application email"):
                body = build_email_body(
                    cover_letter=letter,
                    candidate_name=analysis.get("name", ""),
                    tailored_resume=content,
                    include_resume=True,
                )
                ok, msg = send_application_email(
                    recipient,
                    subject or f"Application for {job_title}",
                    body,
                )
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)


# ── Page: Job Search ────────────────────────────────────────────────────────
elif page.startswith("🔍"):
    st.markdown('<p class="hero-title">Job Search Agent</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">Demo catalog of AI/ML roles. Paste any JD into the Apply Pipeline to score it.</p>',
        unsafe_allow_html=True,
    )
    q = st.text_input("Search", value="AI Engineer")
    jobs = suggest_demo_jobs(q, max_results=5)
    for job in jobs:
        with st.expander(f"{job.title} · {job.company} · {job.location}"):
            st.write(job.description)
            st.markdown("**Required skills:** " + ", ".join(job.required_skills))
            if st.button("Use this JD in pipeline", key=f"use_{job.company}_{job.title}"):
                st.session_state["prefill_jd"] = job.description
                st.info("Copy the JD above into the Apply Pipeline page.")


# ── Page: Tracker ───────────────────────────────────────────────────────────
elif page.startswith("📋"):
    st.markdown('<p class="hero-title">Application Tracker</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">All pipeline runs are saved to PostgreSQL / SQLite.</p>',
        unsafe_allow_html=True,
    )
    init_db()
    engine = get_engine()
    Session = sessionmaker(bind=engine)
    db = Session()
    rows = db.query(Application).order_by(Application.created_at.desc()).all()

    if not rows:
        st.info("No applications yet. Run the Apply Pipeline first.")
    else:
        for row in rows:
            with st.expander(
                f"#{row.id} · {row.job_title or 'Role'} @ {row.company or 'Company'} "
                f"— ATS {row.ats_score:.0f} · {row.status}"
            ):
                st.write(f"**Created:** {row.created_at}")
                st.write(f"**Recipient:** {row.recipient_email or '—'}")
                try:
                    missing = json.loads(row.missing_skills or "[]")
                except json.JSONDecodeError:
                    missing = []
                if missing:
                    st.write("**Missing skills:**", ", ".join(missing))
                st.text_area("Cover letter", row.cover_letter, height=150, key=f"cl_{row.id}")
                if st.button("Delete", key=f"del_{row.id}"):
                    db.delete(row)
                    db.commit()
                    st.rerun()
    db.close()


# ── Page: About ─────────────────────────────────────────────────────────────
else:
    st.markdown('<p class="hero-title">About this project</p>', unsafe_allow_html=True)
    st.markdown(
        """
Built as a portfolio project for **AI Engineer** roles.

### Agents (LangGraph)
1. **Resume Analyzer** — structured profile extraction  
2. **ATS Checker** — keyword + FAISS semantic scoring  
3. **Resume Modifier** — JD-tailored rewrite (no fabricated experience)  
4. **Cover Letter Generator** — role-specific letter  
5. **Job Search Agent** — JD parsing + demo catalog  
6. **Email Agent** — optional SMTP apply  

### Tech stack
`Python` · `LangGraph` · `OpenAI / Gemini` · `FAISS` · `FastAPI` · `Streamlit` · `PostgreSQL` (SQLite for local demo)

### Run
```bash
pip install -r requirements.txt
cp .env.example .env   # add your API key
uvicorn app.main:app --reload
streamlit run streamlit_app.py
```
        """
    )
