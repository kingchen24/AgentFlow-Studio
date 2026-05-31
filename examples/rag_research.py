"""Example: Use knowledge base RAG with research."""

import asyncio
from agentflow_studio.main import run_research, add_to_kb


async def main():
    # Step 1: Add some knowledge to the KB
    add_to_kb(
        content="LangGraph is a framework for building stateful, multi-actor applications with LLMs. "
                "It uses a graph-based approach where nodes represent computation steps and edges "
                "represent the flow of data. LangGraph supports cycles, branching, and human-in-the-loop.",
        doc_id="langgraph_overview",
        metadata={"topic": "AI Agent Frameworks", "source": "langchain docs"}
    )
    
    add_to_kb(
        content="CrewAI is a multi-agent framework that uses role-based agent collaboration. "
                "Agents have defined roles, goals, and backstories. The framework supports "
                "sequential and hierarchical task execution with built-in delegation.",
        doc_id="crewai_overview",
        metadata={"topic": "AI Agent Frameworks", "source": "crewai docs"}
    )
    
    add_to_kb(
        content="AutoGen (now AG2) by Microsoft is a conversational multi-agent framework. "
                "It enables agents to communicate through conversations to solve tasks. "
                "Supports code execution, human feedback, and complex multi-agent topologies.",
        doc_id="autogen_overview",
        metadata={"topic": "AI Agent Frameworks", "source": "microsoft docs"}
    )
    
    # Step 2: Run research with KB enabled
    result = await run_research(
        topic="Compare LangGraph, CrewAI, and AutoGen for building multi-agent systems",
        model="openai:gpt-4.1-mini",
        enable_kb=True,
    )
    
    if result["success"]:
        print(f"\n✅ Research completed with RAG!")
        print(f"Session ID: {result['session_id']}")
    else:
        print(f"❌ Failed: {result.get('error')}")


if __name__ == "__main__":
    asyncio.run(main())
