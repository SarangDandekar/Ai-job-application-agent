"""Cover Letter Generator Agent."""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.models.schemas import CoverLetter, ResumeAnalysis


SYSTEM_PROMPT = """You are a Cover Letter Generator Agent.
Write a concise, compelling, professional cover letter tailored to the job.

Rules:
- 3 short paragraphs max (≈250–350 words)
- Specific to the company/role — no generic fluff
- Reference 2–3 concrete skills/experiences from the resume
- Confident but not arrogant tone
- Do not invent experience

Return ONLY valid JSON:
{
  "subject": "Application for <Role> — <Candidate Name>",
  "content": "full cover letter body",
  "tone": "professional"
}"""


def generate_cover_letter(
    resume_text: str,
    job_description: str,
    job_title: str = "",
    company: str = "",
    analysis: ResumeAnalysis | None = None,
) -> CoverLetter:
    """Generate a tailored cover letter."""
    name = analysis.name if analysis and analysis.name else "Candidate"
    try:
        from app.llm import get_llm

        llm = get_llm(temperature=0.5)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Candidate name: {name}\n"
                    f"Job title: {job_title or 'the role'}\n"
                    f"Company: {company or 'the company'}\n\n"
                    f"Resume:\n{resume_text[:5000]}\n\n"
                    f"Job description:\n{job_description[:3500]}"
                )
            ),
        ]
        response = llm.invoke(messages)
        data = _parse_json(response.content)
        return CoverLetter(**data)
    except Exception:
        return _fallback_letter(name, job_title, company, analysis)


def _parse_json(content: str) -> dict:
    content = content.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
    if fence:
        content = fence.group(1).strip()
    return json.loads(content)


def _fallback_letter(
    name: str,
    job_title: str,
    company: str,
    analysis: ResumeAnalysis | None,
) -> CoverLetter:
    role = job_title or "the open position"
    org = company or "your organization"
    skills = ", ".join((analysis.skills[:5] if analysis else ["relevant skills"]))
    body = (
        f"Dear Hiring Manager,\n\n"
        f"I am writing to express my interest in the {role} role at {org}. "
        f"With a background that includes {skills}, I am confident I can "
        f"contribute meaningfully to your team.\n\n"
        f"I would welcome the opportunity to discuss how my experience aligns "
        f"with your needs. Thank you for your time and consideration.\n\n"
        f"Sincerely,\n{name}"
    )
    return CoverLetter(
        subject=f"Application for {role} — {name}",
        content=body,
        tone="professional",
    )
