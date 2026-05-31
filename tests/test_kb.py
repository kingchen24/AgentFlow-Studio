"""Test the Knowledge Base module."""
from agentflow_studio.rag.knowledge_base import KnowledgeBase

def test_kb_basic():
    kb = KnowledgeBase("./test_kb")
    kb.add_document("test1", "LangGraph is a framework for building stateful multi-actor applications with LLMs")
    kb.add_document("test2", "CrewAI enables role-based multi-agent collaboration")
    
    stats = kb.get_stats()
    print(f"KB Stats: {stats}")
    
    results = kb.search("multi-agent framework", 3)
    print(f"Found {len(results)} results:")
    for r in results:
        print(f"  - {r['id']}: score={r['score']:.2f}")
    
    # Try keyword fallback
    if len(results) == 0:
        print("Semantic search returned 0 results, checking keyword fallback...")
        results = kb._keyword_search("framework", 3)
        print(f"Keyword search found {len(results)} results")
    
    kb.clear()
    print("KB test completed!")

if __name__ == "__main__":
    test_kb_basic()
