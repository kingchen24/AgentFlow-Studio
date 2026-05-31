"""Main AgentFlow Studio workflow - Enhanced multi-agent research with visualization."""

import asyncio
import time
from typing import Literal, Optional

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    get_buffer_string,
    filter_messages,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from agentflow_studio.tracker.state_tracker import StateTracker
from agentflow_studio.tracker.token_counter import TokenCounter
from agentflow_studio.tools.enhanced_search import duckduckgo_search, arxiv_search
from agentflow_studio.tools.file_tools import read_file_tool, parse_pdf_tool

# ============================================================
# Structured Output Models
# ============================================================

class ResearchPlan(BaseModel):
    """Research plan with task breakdown."""
    topic: str = Field(description="Main research topic")
    sub_topics: list[str] = Field(description="List of sub-topics to research")
    search_queries: list[str] = Field(description="Search queries for each sub-topic")
    analysis_required: bool = Field(description="Whether data analysis is needed")
    fact_check_required: bool = Field(description="Whether fact checking is needed")


class FactCheckResult(BaseModel):
    """Fact check verification result."""
    claim: str
    rating: str  # VERIFIED, PARTIALLY_VERIFIED, UNVERIFIED, DISPUTED
    evidence: str
    confidence: float


class DataAnalysisResult(BaseModel):
    """Data analysis findings."""
    summary: str
    key_statistics: str
    patterns: str
    recommendations: str


# ============================================================
# Graph State
# ============================================================

class AgentFlowState(dict):
    """Main state for the AgentFlow Studio workflow."""
    messages: list
    research_topic: str
    research_plan: Optional[dict]
    search_results: list
    analysis_results: Optional[str]
    fact_check_results: Optional[list]
    final_report: Optional[str]
    kb_context: Optional[str]


# ============================================================
# Tool Definitions
# ============================================================

ALL_TOOLS = [duckduckgo_search, arxiv_search, read_file_tool, parse_pdf_tool]

# ============================================================
# Node Functions
# ============================================================

async def planner_node(state: dict, config: RunnableConfig) -> dict:
    """Plan the research approach and break down the task."""
    tracker = StateTracker.get_instance()
    token_counter = TokenCounter.get_instance()
    start_time = time.time()
    
    tracker.log_agent_state("planner", "running", {})
    
    model = init_chat_model(
        configurable_fields=("model", "max_tokens", "api_key"),
    )
    
    plan_prompt = f"""You are a Research Planner. Break down the research topic into sub-topics 
and generate search queries.

Research Topic: {state.get('research_topic', 'No topic provided')}

Return a structured plan with:
1. Main topic
2. Sub-topics to investigate (3-5)
3. Specific search queries for each sub-topic
4. Whether data analysis is needed
5. Whether fact checking is needed"""

    model_with_structure = model.with_structured_output(ResearchPlan)
    response = await model_with_structure.ainvoke([HumanMessage(content=plan_prompt)])
    
    end_time = time.time()
    
    # Track token usage
    token_counter.record_usage(
        node_name="planner",
        model="gpt-4.1",
        prompt_text=plan_prompt,
        completion_text=str(response.model_dump())
    )
    
    tracker.log_node_execution(
        "planner", start_time, end_time,
        input_state_keys=["research_topic"],
        output_state_keys=["research_plan"],
        success=True
    )
    tracker.log_agent_state("planner", "completed", {
        "sub_topics": response.sub_topics,
        "queries_count": len(response.search_queries)
    })
    
    return {
        "research_plan": response.model_dump(),
        "search_results": [],
    }


async def researcher_node(state: dict, config: RunnableConfig) -> dict:
    """Execute research using available tools."""
    tracker = StateTracker.get_instance()
    token_counter = TokenCounter.get_instance()
    start_time = time.time()
    
    tracker.log_agent_state("researcher", "running", {})
    
    plan = state.get("research_plan", {})
    queries = plan.get("search_queries", [])
    
    all_results = []
    
    # Execute searches
    for query in queries[:5]:  # Limit to 5 queries
        tool_start = time.time()
        try:
            result = await duckduckgo_search.ainvoke({"query": query, "max_results": 3})
            all_results.append(f"### Query: {query}\n{result}")
            
            tracker.log_tool_call(
                "duckduckgo_search",
                {"query": query},
                result[:200],
                tool_start,
                time.time(),
                success=True
            )
        except Exception as e:
            tracker.log_tool_call(
                "duckduckgo_search",
                {"query": query},
                "",
                tool_start,
                time.time(),
                success=False,
                error=str(e)
            )
    
    end_time = time.time()
    
    token_counter.record_usage(
        node_name="researcher",
        model="gpt-4.1-mini",
        prompt_text="Search execution",
        completion_text="\n".join(all_results)[:500]
    )
    
    tracker.log_node_execution(
        "researcher", start_time, end_time,
        input_state_keys=["research_plan"],
        output_state_keys=["search_results"],
        success=True
    )
    tracker.log_agent_state("researcher", "completed", {
        "results_count": len(all_results)
    })
    
    return {"search_results": all_results}


async def analyst_node(state: dict, config: RunnableConfig) -> dict:
    """Analyze research findings and generate insights."""
    tracker = StateTracker.get_instance()
    token_counter = TokenCounter.get_instance()
    start_time = time.time()
    
    plan = state.get("research_plan", {})
    if not plan.get("analysis_required", False):
        tracker.log_agent_state("analyst", "skipped", {"reason": "not_required"})
        return {"analysis_results": None}
    
    tracker.log_agent_state("analyst", "running", {})
    
    model = init_chat_model(configurable_fields=("model", "max_tokens", "api_key"))
    
    search_results = "\n\n".join(state.get("search_results", []))
    analysis_prompt = f"""Analyze the following research findings and provide:
1. Key statistics and data points
2. Patterns and trends identified
3. Notable outliers or anomalies
4. Actionable recommendations

Research Findings:
{search_results[:8000]}"""

    model_with_structure = model.with_structured_output(DataAnalysisResult)
    response = await model_with_structure.ainvoke([HumanMessage(content=analysis_prompt)])
    
    end_time = time.time()
    
    token_counter.record_usage(
        node_name="analyst",
        model="gpt-4.1",
        prompt_text=analysis_prompt,
        completion_text=str(response.model_dump())
    )
    
    tracker.log_node_execution(
        "analyst", start_time, end_time,
        input_state_keys=["search_results"],
        output_state_keys=["analysis_results"],
        success=True
    )
    tracker.log_agent_state("analyst", "completed", {})
    
    return {"analysis_results": response.model_dump_json()}


async def fact_checker_node(state: dict, config: RunnableConfig) -> dict:
    """Verify key claims in the research findings."""
    tracker = StateTracker.get_instance()
    token_counter = TokenCounter.get_instance()
    start_time = time.time()
    
    plan = state.get("research_plan", {})
    if not plan.get("fact_check_required", False):
        tracker.log_agent_state("fact_checker", "skipped", {"reason": "not_required"})
        return {"fact_check_results": None}
    
    tracker.log_agent_state("fact_checker", "running", {})
    
    model = init_chat_model(configurable_fields=("model", "max_tokens", "api_key"))
    
    search_results = "\n\n".join(state.get("search_results", []))
    fact_check_prompt = f"""Verify the key claims in the following research findings.
For each claim, rate it as: VERIFIED, PARTIALLY_VERIFIED, UNVERIFIED, or DISPUTED.
Provide evidence and confidence scores.

Research Findings:
{search_results[:8000]}"""

    response = await model.ainvoke([HumanMessage(content=fact_check_prompt)])
    
    end_time = time.time()
    
    token_counter.record_usage(
        node_name="fact_checker",
        model="gpt-4.1-mini",
        prompt_text=fact_check_prompt,
        completion_text=str(response.content)
    )
    
    tracker.log_node_execution(
        "fact_checker", start_time, end_time,
        input_state_keys=["search_results"],
        output_state_keys=["fact_check_results"],
        success=True
    )
    tracker.log_agent_state("fact_checker", "completed", {})
    
    return {"fact_check_results": [{"verification": response.content}]}


async def report_writer_node(state: dict, config: RunnableConfig) -> dict:
    """Generate the final comprehensive report."""
    tracker = StateTracker.get_instance()
    token_counter = TokenCounter.get_instance()
    start_time = time.time()
    
    tracker.log_agent_state("report_writer", "running", {})
    
    model = init_chat_model(configurable_fields=("model", "max_tokens", "api_key"))
    
    topic = state.get("research_topic", "")
    plan = state.get("research_plan", {})
    search_results = "\n\n".join(state.get("search_results", []))
    analysis = state.get("analysis_results", "")
    fact_checks = state.get("fact_check_results", [])
    
    report_prompt = f"""Create a comprehensive research report based on the following findings.

# Research Topic
{topic}

# Research Plan
{plan}

# Search Results
{search_results[:10000]}

# Data Analysis
{analysis[:5000] if analysis else 'Not performed'}

# Fact Checking
{fact_checks if fact_checks else 'Not performed'}

Format the report in Markdown with:
- Executive Summary
- Key Findings
- Detailed Analysis
- Data Insights (if available)
- Fact Check Results (if available)
- Conclusions
- Sources

Make it professional, well-structured, and comprehensive."""

    response = await model.ainvoke([HumanMessage(content=report_prompt)])
    
    end_time = time.time()
    
    token_counter.record_usage(
        node_name="report_writer",
        model="gpt-4.1",
        prompt_text=report_prompt,
        completion_text=str(response.content)
    )
    
    tracker.log_node_execution(
        "report_writer", start_time, end_time,
        input_state_keys=["research_topic", "search_results", "analysis_results", "fact_check_results"],
        output_state_keys=["final_report"],
        success=True
    )
    tracker.log_agent_state("report_writer", "completed", {})
    
    return {
        "final_report": response.content,
        "messages": [response]
    }


# ============================================================
# Graph Construction
# ============================================================

builder = StateGraph(dict)

# Add nodes
builder.add_node("planner", planner_node)
builder.add_node("researcher", researcher_node)
builder.add_node("analyst", analyst_node)
builder.add_node("fact_checker", fact_checker_node)
builder.add_node("report_writer", report_writer_node)

# Define edges
builder.add_edge(START, "planner")
builder.add_edge("planner", "researcher")
builder.add_edge("researcher", "analyst")
builder.add_edge("analyst", "fact_checker")
builder.add_edge("fact_checker", "report_writer")
builder.add_edge("report_writer", END)

# Compile
agentflow_graph = builder.compile()
