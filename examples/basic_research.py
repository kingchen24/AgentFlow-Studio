"""Example: Run a research workflow with AgentFlow Studio."""

import asyncio
from agentflow_studio.main import run_research


async def main():
    # Example 1: Basic research
    result = await run_research(
        topic="What are the latest advancements in AI Agent frameworks in 2026?",
        model="openai:gpt-4.1-mini",
    )
    
    if result["success"]:
        print(f"\n✅ Research completed!")
        print(f"Report length: {len(result['final_report'])} chars")
        print(f"Total tokens: {result['token_usage']['total_tokens']:,}")
        print(f"Session ID: {result['session_id']}")
    else:
        print(f"❌ Research failed: {result.get('error')}")


if __name__ == "__main__":
    asyncio.run(main())
