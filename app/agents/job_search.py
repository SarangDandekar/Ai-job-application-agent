"""Job Search Agent — extracts structured requirements + suggests search queries.

Note: Live job-board scraping often violates ToS. This agent focuses on:
1) Parsing a pasted JD into a structured JobPosting
2) Generating smart search queries the user can run on LinkedIn/Indeed/Naukri
3) Optional demo/sample job suggestions for portfolio demos
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.models.schemas import JobPosting


SYSTEM_PROMPT = """You are a Job Search Agent for AI/ML and software engineering roles.
Given a job description (and optional query), extract structured job info and
suggest 3 search queries for LinkedIn / Indeed / Naukri.

Return ONLY valid JSON:
{
  "job": {
    "title": "",
    "company": "",
    "location": "",
    "description": "short cleaned summary of the JD",
    "required_skills": ["skill1"],
    "url": "",
    "source": "manual"
  },
  "search_queries": ["query1", "query2", "query3"]
}"""


def parse_job_description(
    job_description: str,
    job_title: str = "",
    company: str = "",
) -> tuple[JobPosting, list[str]]:
    """Parse JD into JobPosting + search query suggestions."""
    try:
        from app.llm import get_llm

        llm = get_llm(temperature=0.2)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Hint title: {job_title}\nHint company: {company}\n\n"
                    f"Job description:\n{job_description[:6000]}"
                )
            ),
        ]
        response = llm.invoke(messages)
        data = _parse_json(response.content)
        job = JobPosting(**data.get("job", {}))
        if job_title and not job.title:
            job.title = job_title
        if company and not job.company:
            job.company = company
        if not job.description:
            job.description = job_description[:2000]
        queries = data.get("search_queries", [])
        return job, queries
    except Exception:
        return _fallback_parse(job_description, job_title, company)


def suggest_demo_jobs(query: str = "AI Engineer", max_results: int = 5) -> list[JobPosting]:
    """Return sample postings for UI demos when no live API is configured."""
    catalog = [
        JobPosting(
            title="AI Engineer",
            company="NovaLabs",
            location="Bangalore / Remote",
            description=(
                "Build LLM agents with LangChain/LangGraph, RAG pipelines with FAISS, "
                "and FastAPI microservices. Experience with Python, OpenAI/Gemini, "
                "PostgreSQL, and Streamlit dashboards preferred."
            ),
            required_skills=[
                "Python", "LangGraph", "LangChain", "FAISS", "FastAPI",
                "OpenAI", "RAG", "PostgreSQL",
            ],
            source="demo",
        ),
        JobPosting(
            title="Machine Learning Engineer",
            company="DataForge",
            location="Hyderabad",
            description=(
                "Design, train, and deploy ML models. Strong in PyTorch, scikit-learn, "
                "feature engineering, MLOps, Docker, and cloud (AWS/GCP)."
            ),
            required_skills=[
                "Python", "PyTorch", "scikit-learn", "MLOps", "Docker", "AWS",
            ],
            source="demo",
        ),
        JobPosting(
            title="LLM Application Developer",
            company="PromptWorks",
            location="Remote",
            description=(
                "Develop production GenAI apps: prompt engineering, tool-calling agents, "
                "evaluation harnesses, and vector search over enterprise docs."
            ),
            required_skills=[
                "Python", "LLM", "Prompt Engineering", "Agents", "Embeddings", "RAG",
            ],
            source="demo",
        ),
        JobPosting(
            title="Backend Engineer (AI Platform)",
            company="CloudNest",
            location="Pune",
            description=(
                "Own FastAPI services powering AI features. PostgreSQL, Redis, "
                "async Python, observability, and integrating third-party LLM APIs."
            ),
            required_skills=[
                "Python", "FastAPI", "PostgreSQL", "Redis", "Docker", "REST",
            ],
            source="demo",
        ),
        JobPosting(
            title="Generative AI Intern",
            company="StartupHub",
            location="Mumbai / Hybrid",
            description=(
                "Assist in building chatbots and document Q&A systems using "
                "LangChain, Streamlit, and FAISS. Great learning opportunity."
            ),
            required_skills=[
                "Python", "LangChain", "Streamlit", "FAISS", "NLP",
            ],
            source="demo",
        ),
    ]
    q = query.lower()
    scored = []
    for job in catalog:
        blob = f"{job.title} {job.company} {' '.join(job.required_skills)}".lower()
        score = sum(1 for tok in q.split() if tok in blob)
        scored.append((score, job))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [j for _, j in scored[:max_results]]


def _parse_json(content: str) -> dict:
    content = content.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
    if fence:
        content = fence.group(1).strip()
    return json.loads(content)


def _fallback_parse(
    job_description: str,
    job_title: str,
    company: str,
) -> tuple[JobPosting, list[str]]:
    from app.utils.keywords import extract_keywords

    skills = extract_keywords(job_description)
    job = JobPosting(
        title=job_title or "Software / AI Engineer",
        company=company or "Target Company",
        location="",
        description=job_description[:2000],
        required_skills=skills[:15],
        source="manual",
    )
    queries = [
        f"{job.title} {company}".strip(),
        f"{job.title} Python LangGraph",
        f"AI Engineer {', '.join(skills[:3])}",
    ]
    return job, queries
