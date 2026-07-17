"""Shared Pydantic schemas for the job application pipeline."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ApplicationStatus(str, Enum):
    DRAFT = "draft"
    READY = "ready"
    SENT = "sent"
    FAILED = "failed"


class ResumeAnalysis(BaseModel):
    name: str = ""
    email: str = ""
    phone: str = ""
    summary: str = ""
    skills: list[str] = Field(default_factory=list)
    experience: list[dict[str, Any]] = Field(default_factory=list)
    education: list[dict[str, Any]] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    years_of_experience: float = 0.0
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class ATSResult(BaseModel):
    score: float = Field(ge=0, le=100, description="ATS match score 0-100")
    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    semantic_similarity: float = 0.0
    recommendations: list[str] = Field(default_factory=list)
    keyword_coverage: float = 0.0


class TailoredResume(BaseModel):
    content: str = ""
    changes_made: list[str] = Field(default_factory=list)
    highlighted_skills: list[str] = Field(default_factory=list)


class CoverLetter(BaseModel):
    content: str = ""
    subject: str = ""
    tone: str = "professional"


class JobPosting(BaseModel):
    title: str = ""
    company: str = ""
    location: str = ""
    description: str = ""
    required_skills: list[str] = Field(default_factory=list)
    url: str = ""
    source: str = "manual"


class PipelineResult(BaseModel):
    resume_analysis: ResumeAnalysis | None = None
    ats_result: ATSResult | None = None
    tailored_resume: TailoredResume | None = None
    cover_letter: CoverLetter | None = None
    jobs: list[JobPosting] = Field(default_factory=list)
    email_sent: bool = False
    email_message: str = ""
    errors: list[str] = Field(default_factory=list)


class AnalyzeRequest(BaseModel):
    resume_text: str
    job_description: str
    job_title: str = ""
    company: str = ""
    generate_cover_letter: bool = True
    tailor_resume: bool = True


class AnalyzeResponse(BaseModel):
    success: bool
    result: PipelineResult
    application_id: int | None = None


class ApplicationCreate(BaseModel):
    job_title: str
    company: str
    job_description: str
    resume_text: str = ""
    cover_letter: str = ""
    ats_score: float = 0.0
    status: ApplicationStatus = ApplicationStatus.DRAFT
    recipient_email: str = ""


class ApplicationOut(BaseModel):
    id: int
    job_title: str
    company: str
    job_description: str
    resume_text: str
    cover_letter: str
    ats_score: float
    status: str
    recipient_email: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class EmailRequest(BaseModel):
    application_id: int
    recipient_email: str
    subject: str = ""
    body: str = ""
    attach_resume: bool = False


class JobSearchRequest(BaseModel):
    query: str
    location: str = ""
    max_results: int = 5
