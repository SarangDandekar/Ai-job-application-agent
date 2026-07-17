"""Keyword extraction and rule-based ATS helpers."""

from __future__ import annotations

import re
from collections import Counter


# Common tech / soft-skill vocabulary for keyword mining when LLM is unavailable
TECH_KEYWORDS = {
    "python", "java", "javascript", "typescript", "react", "node", "nodejs",
    "fastapi", "django", "flask", "spring", "sql", "postgresql", "mongodb",
    "mysql", "redis", "docker", "kubernetes", "aws", "azure", "gcp", "ci/cd",
    "git", "linux", "rest", "graphql", "machine learning", "deep learning",
    "nlp", "llm", "langchain", "langgraph", "openai", "tensorflow", "pytorch",
    "scikit-learn", "pandas", "numpy", "faiss", "rag", "embeddings", "vector db",
    "transformers", "huggingface", "prompt engineering", "agents", "mlops",
    "airflow", "spark", "kafka", "tableau", "power bi", "excel", "agile",
    "scrum", "communication", "leadership", "problem solving", "system design",
    "microservices", "api", "selenium", "pytest", "junit", "html", "css",
    "tailwind", "next.js", "vue", "angular", "c++", "c#", "go", "rust",
    "scala", "r", "matlab", "opencv", "computer vision", "bert", "gpt",
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def extract_keywords(text: str, min_len: int = 2) -> list[str]:
    """Extract relevant keywords from free text using vocabulary + n-grams."""
    lower = normalize(text)
    found: list[str] = []

    for kw in sorted(TECH_KEYWORDS, key=len, reverse=True):
        pattern = r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])"
        if re.search(pattern, lower):
            found.append(kw)

    # Also capture capitalized multi-word phrases as potential skills
    phrases = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b", text)
    for p in phrases:
        p_lower = p.lower()
        if len(p_lower) >= min_len and p_lower not in found:
            if p_lower in TECH_KEYWORDS or len(p.split()) > 1:
                found.append(p_lower)

    return list(dict.fromkeys(found))


def keyword_overlap(resume_text: str, job_text: str) -> dict:
    """Compute keyword match stats between resume and job description."""
    resume_kws = set(extract_keywords(resume_text))
    job_kws = set(extract_keywords(job_text))

    if not job_kws:
        # Fallback: top tokens from job description
        tokens = re.findall(r"[a-zA-Z][a-zA-Z+#.]{2,}", job_text.lower())
        job_kws = {t for t, _ in Counter(tokens).most_common(40)}

    matched = sorted(resume_kws & job_kws)
    missing = sorted(job_kws - resume_kws)
    coverage = (len(matched) / len(job_kws) * 100) if job_kws else 0.0

    return {
        "matched_keywords": matched,
        "missing_keywords": missing,
        "keyword_coverage": round(coverage, 2),
        "resume_keywords": sorted(resume_kws),
        "job_keywords": sorted(job_kws),
    }
