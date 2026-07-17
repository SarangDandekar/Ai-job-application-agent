"""Resume Analyzer Agent — extracts structured profile from resume text."""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.models.schemas import ResumeAnalysis


SYSTEM_PROMPT = """You are an expert Resume Analyzer Agent for an AI Job Application system.
Extract structured information from the resume text.
Return ONLY valid JSON matching this schema:
{
  "name": "string",
  "email": "string",
  "phone": "string",
  "summary": "2-3 sentence professional summary",
  "skills": ["skill1", "skill2"],
  "experience": [{"title": "", "company": "", "duration": "", "highlights": [""]}],
  "education": [{"degree": "", "institution": "", "year": ""}],
  "certifications": ["cert1"],
  "years_of_experience": 0.0,
  "strengths": ["strength1"],
  "gaps": ["potential gap vs typical AI/ML roles"]
}
Be precise. Infer years_of_experience from work history when possible."""


def analyze_resume(resume_text: str) -> ResumeAnalysis:
    """Analyze resume using LLM, with regex fallback if LLM unavailable."""
    try:
        from app.llm import get_llm

        llm = get_llm(temperature=0.1)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Resume:\n\n{resume_text[:12000]}"),
        ]
        response = llm.invoke(messages)
        data = _parse_json(response.content)
        return ResumeAnalysis(**data)
    except Exception:
        return _fallback_analysis(resume_text)


def _parse_json(content: str) -> dict:
    content = content.strip()
    # Strip markdown fences if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
    if fence:
        content = fence.group(1).strip()
    return json.loads(content)


def _fallback_analysis(resume_text: str) -> ResumeAnalysis:
    from app.utils.keywords import extract_keywords

    email_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", resume_text)
    phone_match = re.search(r"(\+?\d[\d\s\-()]{8,}\d)", resume_text)
    lines = [ln.strip() for ln in resume_text.splitlines() if ln.strip()]
    name = lines[0] if lines else "Candidate"
    skills = extract_keywords(resume_text)

    return ResumeAnalysis(
        name=name[:80],
        email=email_match.group(0) if email_match else "",
        phone=phone_match.group(0) if phone_match else "",
        summary=resume_text[:300].replace("\n", " "),
        skills=skills[:25],
        experience=[],
        education=[],
        certifications=[],
        years_of_experience=0.0,
        strengths=skills[:5],
        gaps=["Add quantified achievements", "Align skills with target JD"],
    )
