"""Resume Modifier Agent — produces a JD-tailored resume without inventing facts."""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.models.schemas import ATSResult, ResumeAnalysis, TailoredResume


SYSTEM_PROMPT = """You are a Resume Modifier Agent specializing in ATS optimization.
Rewrite the candidate's resume to better match the target job description.

STRICT RULES:
1. NEVER invent companies, titles, degrees, or achievements the candidate did not have.
2. You MAY rephrase bullets, reorder skills, and emphasize relevant experience.
3. Integrate missing keywords ONLY when they are truthful inferences from existing content.
4. Keep a clean, ATS-friendly plain-text format.

Return ONLY valid JSON:
{
  "content": "full tailored resume as plain text",
  "changes_made": ["change 1", "change 2"],
  "highlighted_skills": ["skill1", "skill2"]
}"""


def modify_resume(
    resume_text: str,
    job_description: str,
    analysis: ResumeAnalysis | None = None,
    ats: ATSResult | None = None,
) -> TailoredResume:
    """Generate a tailored resume version."""
    try:
        from app.llm import get_llm

        llm = get_llm(temperature=0.4)
        context = {
            "skills": analysis.skills if analysis else [],
            "missing_skills": ats.missing_skills if ats else [],
            "missing_keywords": ats.missing_keywords[:20] if ats else [],
            "ats_score": ats.score if ats else None,
        }
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Original resume:\n{resume_text[:8000]}\n\n"
                    f"Target job description:\n{job_description[:4000]}\n\n"
                    f"Context:\n{json.dumps(context)}"
                )
            ),
        ]
        response = llm.invoke(messages)
        data = _parse_json(response.content)
        return TailoredResume(**data)
    except Exception:
        return _fallback_tailor(resume_text, ats)


def _parse_json(content: str) -> dict:
    content = content.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
    if fence:
        content = fence.group(1).strip()
    return json.loads(content)


def _fallback_tailor(resume_text: str, ats: ATSResult | None) -> TailoredResume:
    missing = (ats.missing_skills if ats else [])[:8]
    skills_block = ""
    if missing:
        skills_block = (
            "\n\n--- TARGET KEYWORDS TO CONSIDER (add only if truthful) ---\n"
            + ", ".join(missing)
        )
    return TailoredResume(
        content=resume_text.strip() + skills_block,
        changes_made=[
            "Appended suggested target keywords for manual review (LLM unavailable).",
        ],
        highlighted_skills=missing,
    )
