"""Enhanced search tools for AgentFlow Studio."""

import asyncio
from typing import List, Optional
from langchain_core.tools import tool


@tool(description="Search the web using DuckDuckGo. Returns title, URL, and snippet for each result.")
async def duckduckgo_search(query: str, max_results: int = 5) -> str:
    """Search the web using DuckDuckGo (no API key required).
    
    Args:
        query: Search query string
        max_results: Maximum number of results to return
        
    Returns:
        Formatted search results with titles, URLs, and snippets
    """
    try:
        from duckduckgo_search import DDGS
        
        results = []
        with DDGS() as ddgs:
            search_results = list(ddgs.text(query, max_results=max_results))
            for i, r in enumerate(search_results):
                results.append(
                    f"[{i+1}] {r.get('title', 'No title')}\n"
                    f"    URL: {r.get('href', 'No URL')}\n"
                    f"    {r.get('body', 'No snippet')}\n"
                )
        
        if not results:
            return "No results found."
        
        return "\n".join(results)
    except ImportError:
        return "DuckDuckGo search not available. Please install duckduckgo-search package."
    except Exception as e:
        return f"Search error: {str(e)}"


@tool(description="Search academic papers on arXiv. Returns paper title, authors, abstract, and URL.")
async def arxiv_search(
    query: str, 
    max_results: int = 5,
    sort_by: str = "relevance"
) -> str:
    """Search for academic papers on arXiv.
    
    Args:
        query: Search query string
        max_results: Maximum number of results
        sort_by: Sort criterion (relevance, lastUpdatedDate, submittedDate)
        
    Returns:
        Formatted search results with paper details
    """
    try:
        import arxiv
        
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance if sort_by == "relevance" 
            else arxiv.SortCriterion.LastUpdatedDate
        )
        
        results = []
        for paper in search.results():
            authors = ", ".join([a.name for a in paper.authors[:3]])
            if len(paper.authors) > 3:
                authors += " et al."
            
            results.append(
                f"📄 **{paper.title}**\n"
                f"   Authors: {authors}\n"
                f"   Published: {paper.published.strftime('%Y-%m-%d') if paper.published else 'N/A'}\n"
                f"   URL: {paper.entry_id}\n"
                f"   Abstract: {paper.summary[:300]}...\n"
            )
        
        if not results:
            return "No arXiv papers found."
        
        return "\n\n".join(results)
    except ImportError:
        return "arXiv search not available. Please install arxiv package."
    except Exception as e:
        return f"arXiv search error: {str(e)}"
