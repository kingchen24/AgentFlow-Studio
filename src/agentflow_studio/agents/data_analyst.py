"""Data Analyst Agent - performs statistical analysis and generates insights."""

import json
from typing import Literal
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from langchain.chat_models import init_chat_model

from agentflow_studio.tracker.state_tracker import StateTracker

DATA_ANALYST_SYSTEM_PROMPT = """You are a skilled Data Analyst agent. Your job is to analyze data,
identify patterns, compute statistics, and generate actionable insights.

<Instructions>
1. Examine the provided data carefully
2. Compute relevant statistics (mean, median, distribution, trends, etc.)
3. Identify patterns, outliers, and correlations
4. Generate visual descriptions of findings
5. Provide actionable recommendations based on the data
</Instructions>

<Output Format>
- **Summary**: Brief overview of the data
- **Key Statistics**: Important numerical findings
- **Patterns Identified**: Trends and correlations found
- **Outliers/Anomalies**: Notable deviations
- **Recommendations**: Actionable insights
- **Data Quality Assessment**: Completeness and reliability evaluation
</Output Format>"""


async def data_analyst_node(state: dict, config: RunnableConfig) -> dict:
    """Execute data analysis on provided dataset."""
    tracker = StateTracker.get_instance()
    tracker.log_agent_state("data_analyst", "running", {"data_size": len(str(state.get("data", "")))})
    
    model = init_chat_model(configurable_fields=("model",))
    messages = [
        SystemMessage(content=DATA_ANALYST_SYSTEM_PROMPT),
        HumanMessage(content=f"Please analyze the following data:\n\n{state.get('data', 'No data provided')}")
    ]
    
    response = await model.ainvoke(messages)
    tracker.log_agent_state("data_analyst", "completed", {"result_length": len(str(response.content))})
    
    return {
        "messages": [response],
        "analysis_results": response.content,
    }


data_analyst_graph = StateGraph(dict)
data_analyst_graph.add_node("data_analyst", data_analyst_node)
data_analyst_graph.add_edge(START, "data_analyst")
data_analyst_graph.add_edge("data_analyst", END)

data_analyst_agent = data_analyst_graph.compile()
