"""LangGraph orchestration for the AI Job Application pipeline."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.agents.ats_checker import check_ats
from app.agents.cover_letter import generate_cover_letter
from app.agents.job_search import parse_job_description
from app.agents.resume_analyzer import analyze_resume
from app.agents.resume_modifier import modify_resume
from app.models.schemas import (
    ATSResult,
    CoverLetter,
    JobPosting,
    PipelineResult,
    ResumeAnalysis,
    TailoredResume,
)


class AgentState(TypedDict, total=False):
    resume_text: str
    job_description: str
    job_title: str
    company: str
    tailor_resume: bool
    generate_cover_letter: bool
    resume_analysis: ResumeAnalysis | None
    ats_result: ATSResult | None
    tailored_resume: TailoredResume | None
    cover_letter: CoverLetter | None
    job_posting: JobPosting | None
    search_queries: list[str]
    errors: list[str]


def _node_analyze_resume(state: AgentState) -> dict[str, Any]:
    try:
        analysis = analyze_resume(state["resume_text"])
        return {"resume_analysis": analysis}
    except Exception as exc:
        errors = list(state.get("errors") or [])
        errors.append(f"ResumeAnalyzer: {exc}")
        return {"errors": errors, "resume_analysis": None}


def _node_parse_job(state: AgentState) -> dict[str, Any]:
    try:
        job, queries = parse_job_description(
            state["job_description"],
            job_title=state.get("job_title", ""),
            company=state.get("company", ""),
        )
        return {"job_posting": job, "search_queries": queries}
    except Exception as exc:
        errors = list(state.get("errors") or [])
        errors.append(f"JobSearch: {exc}")
        return {"errors": errors}


def _node_ats_check(state: AgentState) -> dict[str, Any]:
    try:
        ats = check_ats(state["resume_text"], state["job_description"])
        return {"ats_result": ats}
    except Exception as exc:
        errors = list(state.get("errors") or [])
        errors.append(f"ATSChecker: {exc}")
        return {"errors": errors, "ats_result": None}


def _node_modify_resume(state: AgentState) -> dict[str, Any]:
    if not state.get("tailor_resume", True):
        return {
            "tailored_resume": TailoredResume(
                content=state["resume_text"],
                changes_made=["Skipped — tailor_resume=False"],
                highlighted_skills=[],
            )
        }
    try:
        tailored = modify_resume(
            state["resume_text"],
            state["job_description"],
            analysis=state.get("resume_analysis"),
            ats=state.get("ats_result"),
        )
        return {"tailored_resume": tailored}
    except Exception as exc:
        errors = list(state.get("errors") or [])
        errors.append(f"ResumeModifier: {exc}")
        return {"errors": errors}


def _node_cover_letter(state: AgentState) -> dict[str, Any]:
    if not state.get("generate_cover_letter", True):
        return {"cover_letter": None}
    try:
        letter = generate_cover_letter(
            state["resume_text"],
            state["job_description"],
            job_title=state.get("job_title", ""),
            company=state.get("company", ""),
            analysis=state.get("resume_analysis"),
        )
        return {"cover_letter": letter}
    except Exception as exc:
        errors = list(state.get("errors") or [])
        errors.append(f"CoverLetter: {exc}")
        return {"errors": errors}


def build_graph():
    """Compile the LangGraph multi-agent workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("analyze_resume", _node_analyze_resume)
    graph.add_node("parse_job", _node_parse_job)
    graph.add_node("ats_check", _node_ats_check)
    graph.add_node("modify_resume", _node_modify_resume)
    graph.add_node("cover_letter", _node_cover_letter)

    graph.set_entry_point("analyze_resume")
    graph.add_edge("analyze_resume", "parse_job")
    graph.add_edge("parse_job", "ats_check")
    graph.add_edge("ats_check", "modify_resume")
    graph.add_edge("modify_resume", "cover_letter")
    graph.add_edge("cover_letter", END)

    return graph.compile()


_compiled = None


def get_graph():
    global _compiled
    if _compiled is None:
        _compiled = build_graph()
    return _compiled


def run_pipeline(
    resume_text: str,
    job_description: str,
    job_title: str = "",
    company: str = "",
    tailor_resume: bool = True,
    generate_cover_letter: bool = True,
) -> PipelineResult:
    """Run the full multi-agent pipeline and return a PipelineResult."""
    graph = get_graph()
    initial: AgentState = {
        "resume_text": resume_text,
        "job_description": job_description,
        "job_title": job_title,
        "company": company,
        "tailor_resume": tailor_resume,
        "generate_cover_letter": generate_cover_letter,
        "errors": [],
    }
    final = graph.invoke(initial)

    jobs = []
    if final.get("job_posting"):
        jobs = [final["job_posting"]]

    return PipelineResult(
        resume_analysis=final.get("resume_analysis"),
        ats_result=final.get("ats_result"),
        tailored_resume=final.get("tailored_resume"),
        cover_letter=final.get("cover_letter"),
        jobs=jobs,
        errors=final.get("errors") or [],
    )
