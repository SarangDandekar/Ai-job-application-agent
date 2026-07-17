"""FastAPI application — REST API for the AI Job Application Agent."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from app.config import get_settings
from app.graph.pipeline import run_pipeline
from app.models.database import Application, get_db, init_db
from app.models.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    ApplicationCreate,
    ApplicationOut,
    EmailRequest,
    JobSearchRequest,
    PipelineResult,
)
from app.agents.email_agent import build_email_body, send_application_email
from app.agents.job_search import suggest_demo_jobs
from app.utils.resume_parser import extract_text_from_file, save_upload

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description=(
        "Multi-agent AI system (LangGraph) that analyzes resumes, scores ATS fit, "
        "tailors resumes, writes cover letters, and tracks applications."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    """Initialize folders + DB tables on boot."""
    settings.ensure_dirs()
    init_db()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "app": settings.app_name,
        "llm_provider": settings.llm_provider,
        "llm_configured": settings.has_llm,
        "email_configured": settings.has_email,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest, db: Session = Depends(get_db)):
    if not req.resume_text.strip() or not req.job_description.strip():
        raise HTTPException(400, "resume_text and job_description are required.")

    result = run_pipeline(
        resume_text=req.resume_text,
        job_description=req.job_description,
        job_title=req.job_title,
        company=req.company,
        tailor_resume=req.tailor_resume,
        generate_cover_letter=req.generate_cover_letter,
    )

    # Persist application draft
    missing = []
    ats_score = 0.0
    if result.ats_result:
        missing = result.ats_result.missing_skills
        ats_score = result.ats_result.score

    cover = result.cover_letter.content if result.cover_letter else ""
    tailored = result.tailored_resume.content if result.tailored_resume else req.resume_text

    row = Application(
        job_title=req.job_title or (result.jobs[0].title if result.jobs else ""),
        company=req.company or (result.jobs[0].company if result.jobs else ""),
        job_description=req.job_description,
        resume_text=tailored,
        cover_letter=cover,
        ats_score=ats_score,
        status="ready",
        missing_skills=json.dumps(missing),
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    return AnalyzeResponse(success=True, result=result, application_id=row.id)


@app.post("/analyze/upload", response_model=AnalyzeResponse)
async def analyze_upload(
    job_description: str = Form(...),
    job_title: str = Form(""),
    company: str = Form(""),
    tailor_resume: bool = Form(True),
    generate_cover_letter: bool = Form(True),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    content = await file.read()
    path = save_upload(content, file.filename or "resume.txt", settings.upload_dir)
    try:
        resume_text = extract_text_from_file(path)
    except Exception as exc:
        raise HTTPException(400, f"Could not parse resume: {exc}") from exc

    if not resume_text.strip():
        raise HTTPException(400, "Extracted resume text is empty.")

    req = AnalyzeRequest(
        resume_text=resume_text,
        job_description=job_description,
        job_title=job_title,
        company=company,
        tailor_resume=tailor_resume,
        generate_cover_letter=generate_cover_letter,
    )
    return analyze(req, db)


@app.get("/applications", response_model=list[ApplicationOut])
def list_applications(db: Session = Depends(get_db)):
    rows = db.query(Application).order_by(Application.created_at.desc()).all()
    return rows


@app.get("/applications/{app_id}", response_model=ApplicationOut)
def get_application(app_id: int, db: Session = Depends(get_db)):
    row = db.query(Application).filter(Application.id == app_id).first()
    if not row:
        raise HTTPException(404, "Application not found.")
    return row


@app.post("/applications", response_model=ApplicationOut)
def create_application(payload: ApplicationCreate, db: Session = Depends(get_db)):
    row = Application(
        job_title=payload.job_title,
        company=payload.company,
        job_description=payload.job_description,
        resume_text=payload.resume_text,
        cover_letter=payload.cover_letter,
        ats_score=payload.ats_score,
        status=payload.status.value,
        recipient_email=payload.recipient_email,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@app.delete("/applications/{app_id}")
def delete_application(app_id: int, db: Session = Depends(get_db)):
    row = db.query(Application).filter(Application.id == app_id).first()
    if not row:
        raise HTTPException(404, "Application not found.")
    db.delete(row)
    db.commit()
    return {"deleted": True, "id": app_id}


@app.post("/email/send")
def email_send(req: EmailRequest, db: Session = Depends(get_db)):
    row = db.query(Application).filter(Application.id == req.application_id).first()
    if not row:
        raise HTTPException(404, "Application not found.")

    subject = req.subject or f"Application for {row.job_title} — {row.company}"
    body = req.body or build_email_body(
        cover_letter=row.cover_letter,
        tailored_resume=row.resume_text if req.attach_resume else "",
        include_resume=req.attach_resume,
    )

    ok, message = send_application_email(req.recipient_email, subject, body)
    row.recipient_email = req.recipient_email
    row.status = "sent" if ok else "failed"
    db.commit()
    return {"success": ok, "message": message, "status": row.status}


@app.post("/jobs/search")
def jobs_search(req: JobSearchRequest):
    jobs = suggest_demo_jobs(query=req.query, max_results=req.max_results)
    return {"query": req.query, "results": [j.model_dump() for j in jobs]}


@app.get("/")
def root():
    return {
        "message": f"Welcome to {settings.app_name}",
        "docs": "/docs",
        "health": "/health",
    }
