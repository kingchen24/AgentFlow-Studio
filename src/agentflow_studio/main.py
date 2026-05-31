"""AgentFlow Studio - Main entry point and CLI."""

import asyncio
import os
import sys
import time
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

from agentflow_studio.graph import agentflow_graph
from agentflow_studio.rag.knowledge_base import KnowledgeBase
from agentflow_studio.tracker.state_tracker import StateTracker
from agentflow_studio.tracker.token_counter import TokenCounter
from agentflow_studio.tracker.workflow_logger import WorkflowLogger


async def run_research(
    topic: str,
    model: str = "openai:gpt-4.1-mini",
    enable_kb: bool = False,
    kb_dir: str = "./kb_data"
) -> dict:
    """Run a complete research workflow.
    
    Args:
        topic: Research topic/question
        model: Model to use (format: "provider:model_name")
        enable_kb: Whether to use knowledge base for RAG
        kb_dir: Knowledge base persistence directory
        
    Returns:
        Dictionary with final report and execution summary
    """
    # Initialize tracking
    StateTracker.reset()
    TokenCounter.reset()
    WorkflowLogger.reset()
    
    tracker = StateTracker.get_instance()
    token_counter = TokenCounter.get_instance()
    logger = WorkflowLogger.get_instance()
    
    tracker.start_workflow("research")
    session_id = logger.start_session("research")
    
    # Initialize knowledge base if enabled
    kb_context = None
    if enable_kb:
        kb = KnowledgeBase.get_instance(kb_dir)
        kb_results = kb.search(topic, top_k=3)
        if kb_results:
            kb_context = "\n\n".join([r["content"] for r in kb_results])
            print(f"[KB] Found {len(kb_results)} relevant documents")
    
    # Prepare input
    initial_state = {
        "research_topic": topic,
        "messages": [],
    }
    
    if kb_context:
        initial_state["kb_context"] = kb_context
    
    # Run the workflow
    config = {
        "configurable": {
            "model": model,
            "max_tokens": 4096,
        }
    }
    
    print(f"\n{'='*60}")
    print(f"🔬 AgentFlow Studio - Research Workflow")
    print(f"{'='*60}")
    print(f"Topic: {topic}")
    print(f"Model: {model}")
    print(f"Knowledge Base: {'Enabled' if enable_kb else 'Disabled'}")
    print(f"{'='*60}\n")
    
    try:
        result = await agentflow_graph.ainvoke(initial_state, config)
        
        tracker.end_workflow()
        
        # Collect data
        logger.collect_from_tracker(tracker, token_counter)
        logger.end_session()
        
        # Print results
        final_report = result.get("final_report", "No report generated")
        print("\n" + "="*60)
        print("📝 FINAL REPORT")
        print("="*60)
        print(final_report[:2000])
        if len(final_report) > 2000:
            print(f"\n... (truncated, total {len(final_report)} chars)")
        
        # Print summary
        summary = tracker.get_summary()
        token_summary = token_counter.get_total_usage()
        
        print("\n" + "="*60)
        print("📊 EXECUTION SUMMARY")
        print("="*60)
        print(f"Total Time: {summary['total_time']:.2f}s")
        print(f"Agent States: {summary['agent_states']}")
        print(f"Tool Calls: {summary['tool_calls']}")
        print(f"Node Executions: {summary['node_executions']}")
        print(f"Total Tokens: {token_summary.get('total_tokens', 0):,}")
        print(f"Est. Cost: ${token_summary.get('total_cost', 0):.4f}")
        print(f"\nExecution Path: {' → '.join(summary['execution_path'])}")
        print(f"Session ID: {session_id}")
        print(f"Log saved to: logs/{session_id}_research.json")
        
        return {
            "success": True,
            "final_report": final_report,
            "summary": summary,
            "token_usage": token_summary,
            "session_id": session_id
        }
        
    except Exception as e:
        tracker.log_agent_state("workflow", "error", {"error": str(e)})
        tracker.end_workflow()
        logger.log_error(str(e))
        logger.end_session()
        
        print(f"\n❌ Error: {e}")
        return {
            "success": False,
            "error": str(e),
            "session_id": session_id
        }


def start_dashboard(host: str = "127.0.0.1", port: int = 8765):
    """Start the AgentFlow Studio Dashboard server."""
    import uvicorn
    from agentflow_studio.dashboard.server import app
    
    print(f"\n{'='*60}")
    print(f"🎛️  AgentFlow Studio Dashboard")
    print(f"{'='*60}")
    print(f"Starting server at http://{host}:{port}")
    print(f"Open your browser to view the workflow visualization")
    print(f"{'='*60}\n")
    
    uvicorn.run(app, host=host, port=port, log_level="info")


def add_to_kb(content: str, doc_id: str = None, metadata: dict = None, kb_dir: str = "./kb_data"):
    """Add content to the knowledge base.
    
    Args:
        content: Text content to add
        doc_id: Optional document ID
        metadata: Optional metadata dict
        kb_dir: Knowledge base directory
    """
    kb = KnowledgeBase.get_instance(kb_dir)
    
    if doc_id is None:
        import hashlib
        doc_id = hashlib.md5(content.encode()).hexdigest()[:12]
    
    success = kb.add_document(doc_id, content, metadata)
    if success:
        print(f"✅ Added document '{doc_id}' to knowledge base")
    else:
        print(f"❌ Failed to add document")
    
    stats = kb.get_stats()
    print(f"KB Stats: {stats['total_documents']} docs, {stats['total_characters']:,} chars")
    return success


def add_file_to_kb(file_path: str, kb_dir: str = "./kb_data"):
    """Add a file's content to the knowledge base.
    
    Args:
        file_path: Path to the file
        kb_dir: Knowledge base directory
    """
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return False
    
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    doc_id = os.path.basename(file_path)
    metadata = {
        "source": file_path,
        "file_type": os.path.splitext(file_path)[1],
        "size": len(content)
    }
    
    return add_to_kb(content, doc_id, metadata, kb_dir)


def list_kb(kb_dir: str = "./kb_data"):
    """List all documents in the knowledge base."""
    kb = KnowledgeBase.get_instance(kb_dir)
    docs = kb.list_documents()
    stats = kb.get_stats()
    
    print(f"\n📚 Knowledge Base ({stats['total_documents']} documents, {stats['total_characters']:,} chars)")
    print(f"ChromaDB: {'Enabled' if stats['chromadb_enabled'] else 'Disabled (keyword search)'}")
    print("-" * 60)
    
    for doc in docs:
        print(f"  [{doc['id']}] {doc['content_preview'][:100]}")
        if doc.get('metadata'):
            print(f"       Meta: {doc['metadata']}")
    
    return docs


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="AgentFlow Studio - Enhanced Agent Workflow Platform")
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Research command
    research_parser = subparsers.add_parser("research", help="Run a research workflow")
    research_parser.add_argument("topic", help="Research topic/question")
    research_parser.add_argument("--model", default="openai:gpt-4.1-mini", help="Model to use")
    research_parser.add_argument("--kb", action="store_true", help="Enable knowledge base RAG")
    research_parser.add_argument("--kb-dir", default="./kb_data", help="Knowledge base directory")
    
    # Dashboard command
    dashboard_parser = subparsers.add_parser("dashboard", help="Start the visualization dashboard")
    dashboard_parser.add_argument("--host", default="127.0.0.1", help="Host to bind")
    dashboard_parser.add_argument("--port", type=int, default=8765, help="Port to bind")
    
    # KB commands
    kb_parser = subparsers.add_parser("kb", help="Knowledge base management")
    kb_sub = kb_parser.add_subparsers(dest="kb_command")
    
    kb_add = kb_sub.add_parser("add", help="Add content to KB")
    kb_add.add_argument("content", help="Text content or file path")
    kb_add.add_argument("--file", action="store_true", help="Treat content as file path")
    kb_add.add_argument("--kb-dir", default="./kb_data", help="Knowledge base directory")
    
    kb_list = kb_sub.add_parser("list", help="List KB documents")
    kb_list.add_argument("--kb-dir", default="./kb_data", help="Knowledge base directory")
    
    kb_search = kb_sub.add_parser("search", help="Search KB")
    kb_search.add_argument("query", help="Search query")
    kb_search.add_argument("--kb-dir", default="./kb_data", help="Knowledge base directory")
    kb_search.add_argument("--top-k", type=int, default=5, help="Number of results")
    
    args = parser.parse_args()
    
    if args.command == "research":
        asyncio.run(run_research(
            args.topic, 
            model=args.model,
            enable_kb=args.kb,
            kb_dir=args.kb_dir
        ))
    
    elif args.command == "dashboard":
        start_dashboard(args.host, args.port)
    
    elif args.command == "kb":
        if args.kb_command == "add":
            if args.file:
                add_file_to_kb(args.content, args.kb_dir)
            else:
                add_to_kb(args.content, kb_dir=args.kb_dir)
        elif args.kb_command == "list":
            list_kb(args.kb_dir)
        elif args.kb_command == "search":
            kb = KnowledgeBase.get_instance(args.kb_dir)
            results = kb.search(args.query, args.top_k)
            print(f"\n🔍 Search results for: {args.query}")
            for r in results:
                print(f"  [{r['id']}] Score: {r['score']:.2f}")
                print(f"       {r['content'][:200]}")
        else:
            kb_parser.print_help()
    
    else:
        parser.print_help()
