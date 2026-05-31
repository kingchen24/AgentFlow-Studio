"""Fact Checker Agent - verifies claims and cross-references sources."""

from typing import Literal
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from langchain.chat_models import init_chat_model

from agentflow_studio.tracker.state_tracker import StateTracker

FACT_CHECKER_SYSTEM_PROMPT = """You are a meticulous Fact Checker agent. Your job is to verify claims, 
cross-reference information across multiple sources, and identify any inaccuracies or inconsistencies.

<Instructions>
1. Analyze each claim presented to you
2. Cross-reference with available sources
3. Rate each claim: VERIFIED / PARTIALLY_VERIFIED / UNVERIFIED / DISPUTED
4. Provide evidence for your assessment
5. Flag any contradictory information
</Instructions>

<Output Format>
For each claim, provide:
- Claim: [original claim]
- Rating: [VERIFIED/PARTIALLY_VERIFIED/UNVERIFIED/DISPUTED]
- Evidence: [supporting or contradicting evidence]
- Sources: [list of sources]
- Confidence: [0.0-1.0]
</Output Format>"""


class FactCheckerState(dict):
    """State for the Fact Checker agent."""
    messages: list
    claims: list
    verification_results: list
    overall_confidence: float


async def fact_checker_node(state: dict, config: RunnableConfig) -> dict:
    """Execute fact checking on provided claims."""
    tracker = StateTracker.get_instance()
    tracker.log_agent_state("fact_checker", "running", {"claims_count": len(state.get("claims", []))})
    
    model = init_chat_model(configurable_fields=("model",))
    messages = [
        SystemMessage(content=FACT_CHECKER_SYSTEM_PROMPT),
        HumanMessage(content=f"Please verify the following claims:\n\n{state.get('claims', [])}")
    ]
    
    response = await model.ainvoke(messages)
    tracker.log_agent_state("fact_checker", "completed", {"result_length": len(str(response.content))})
    
    return {
        "messages": [response],
        "verification_results": [response.content],
    }


fact_checker_graph = StateGraph(dict)
fact_checker_graph.add_node("fact_checker", fact_checker_node)
fact_checker_graph.add_edge(START, "fact_checker")
fact_checker_graph.add_edge("fact_checker", END)

fact_checker_agent = fact_checker_graph.compile()
