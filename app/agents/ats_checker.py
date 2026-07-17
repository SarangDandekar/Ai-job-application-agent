"""ATS Checker Agent — keyword + semantic scoring against a job description."""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.models.schemas import ATSResult
from app.utils.faiss_store import semantic_similarity
from app.utils.keywords import keyword_overlap


SYSTEM_PROMPT = """You are an ATS Checker Agent. Given resume text, job description,
matched keywords, missing keywords, and a semantic similarity score, produce actionable ATS advice.
Return ONLY valid JSON:
{
  "missing_skills": ["skill candidates should add if truthful"],
  "recommendations": ["specific improvement tip 1", "tip 2", "tip 3"]
}
Never invent fake work experience. Only suggest truthful skill/keyword improvements."""


def check_ats(resume_text: str, job_description: str) -> ATSResult:
    """Compute hybrid ATS score = 60% keyword coverage + 40% semantic similarity."""
    overlap = keyword_overlap(resume_text, job_description)
    sem = semantic_similarity(resume_text, job_description)

    keyword_score = overlap["keyword_coverage"]  # 0-100
    semantic_score = sem * 100  # 0-100
    final_score = round(0.6 * keyword_score + 0.4 * semantic_score, 1)
    final_score = max(0.0, min(100.0, final_score))

    missing_skills: list[str] = []
    recommendations: list[str] = []

    try:
        from app.llm import get_llm

        llm = get_llm(temperature=0.2)
        payload = {
            "matched": overlap["matched_keywords"][:30],
            "missing": overlap["missing_keywords"][:30],
            "semantic_similarity": sem,
            "keyword_coverage": overlap["keyword_coverage"],
        }
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Resume excerpt:\n{resume_text[:4000]}\n\n"
                    f"Job description:\n{job_description[:4000]}\n\n"
                    f"Stats:\n{json.dumps(payload)}"
                )
            ),
        ]
        response = llm.invoke(messages)
        data = _parse_json(response.content)
        missing_skills = data.get("missing_skills", overlap["missing_keywords"][:10])
        recommendations = data.get("recommendations", [])
    except Exception:
        missing_skills = overlap["missing_keywords"][:10]
        recommendations = _default_recommendations(final_score, missing_skills)

    return ATSResult(
        score=final_score,
        matched_keywords=overlap["matched_keywords"][:40],
        missing_keywords=overlap["missing_keywords"][:40],
        missing_skills=missing_skills[:15],
        semantic_similarity=round(sem, 4),
        recommendations=recommendations[:8],
        keyword_coverage=overlap["keyword_coverage"],
    )


def _parse_json(content: str) -> dict:
    content = content.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
    if fence:
        content = fence.group(1).strip()
    return json.loads(content)


def _default_recommendations(score: float, missing: list[str]) -> list[str]:
    tips = []
    if score < 50:
        tips.append("ATS score is low — mirror exact keywords from the job description.")
    elif score < 75:
        tips.append("Decent match — weave missing keywords into experience bullets naturally.")
    else:
        tips.append("Strong ATS match — focus on quantified impact statements.")
    if missing:
        tips.append(f"Consider adding (if truthful): {', '.join(missing[:5])}.")
    tips.append("Use standard section headers: Summary, Experience, Skills, Education.")
    tips.append("Prefer plain text / DOCX over image-heavy PDFs for ATS parsing.")
    return tips
