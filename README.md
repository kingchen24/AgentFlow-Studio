# 🔬 AgentFlow Studio

> **Enhanced Agent Workflow Research & Visualization Platform**
> 
> Built on LangGraph with multi-agent architecture, RAG knowledge base, MCP integration, real-time workflow visualization, and comprehensive agent state tracking.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.5+-green.svg)](https://github.com/langchain-ai/langgraph)

---

## 📖 Overview

AgentFlow Studio is a comprehensive platform for building, running, and visualizing AI Agent workflows. It provides:

- **🧠 Multi-Agent Pipeline**: Planner → Researcher → Analyst → Fact Checker → Report Writer
- **📊 Real-time Dashboard**: Visualize agent states, tool calls, token usage, and execution paths
- **📚 RAG Knowledge Base**: Built-in vector search with ChromaDB for local knowledge
- **🔧 Rich Tool Set**: DuckDuckGo search, arXiv papers, file reading, PDF parsing
- **📈 Performance Tracking**: Token counting, cost estimation, execution timing
- **🔄 MCP Integration**: Model Context Protocol support for external tool servers

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    AgentFlow Studio                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐              │
│  │  🧠      │───▶│  🔍      │───▶│  📈      │              │
│  │ Planner  │    │Researcher│    │ Analyst  │              │
│  └──────────┘    └──────────┘    └──────────┘              │
│       │               │               │                    │
│       ▼               ▼               ▼                    │
│  ┌──────────────────────────────────────┐                  │
│  │         Tool Layer                   │                  │
│  │  🔍 DuckDuckGo  📄 arXiv  📁 Files  │                  │
│  │  📑 PDF Parse   🔌 MCP Tools        │                  │
│  └──────────────────────────────────────┘                  │
│       │               │               │                    │
│       ▼               ▼               ▼                    │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐              │
│  │  ✅      │───▶│  📝      │───▶│  📊      │              │
│  │FactCheck │    │ Report   │    │Dashboard │              │
│  │   er     │    │ Writer   │    │   UI     │              │
│  └──────────┘    └──────────┘    └──────────┘              │
│                                                             │
│  ┌──────────────────────────────────────────┐              │
│  │         Tracking Layer                   │              │
│  │  📊 StateTracker  💰 TokenCounter        │              │
│  │  📝 WorkflowLogger  📚 KnowledgeBase     │              │
│  └──────────────────────────────────────────┘              │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- OpenAI API key (or other LLM provider)

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/agentflow-studio.git
cd agentflow-studio

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -e .

# Set up environment
cp .env.example .env
# Edit .env with your API keys
```

### Run Your First Research

```bash
# Run a research workflow
python -m agentflow_studio.main research "What are the latest AI Agent frameworks in 2026?"
```

### Start the Dashboard

```bash
# Start visualization dashboard
python -m agentflow_studio.main dashboard

# Open http://127.0.0.1:8765 in your browser
```

### Use Knowledge Base (RAG)

```bash
# Add documents to KB
python -m agentflow_studio.main kb add "LangGraph is a framework for building stateful LLM applications..." --kb-dir ./kb_data

# Search KB
python -m agentflow_studio.main kb search "LangGraph multi-agent"

# Run research with KB enabled
python -m agentflow_studio.main research "Compare AI Agent frameworks" --kb
```

---

## 📊 Dashboard Features

The real-time dashboard visualizes:

| Feature | Description |
|---------|-------------|
| **Workflow Pipeline** | Visual representation of the agent pipeline with node status |
| **Agent Timeline** | Real-time state changes for each agent (pending → running → completed) |
| **Tool Calls** | Detailed log of every tool invocation with timing and results |
| **Token Usage** | Prompt vs completion token breakdown with cost estimation |
| **Execution Path** | Ordered path through workflow nodes with timing |
| **Session History** | Access to previous workflow execution logs |

---

## 🧩 Workflow Design

### Agent Pipeline

```
User Input (research topic)
    │
    ▼
┌──────────┐
│  🧠      │  Breaks down topic into sub-topics and search queries
│ Planner  │  Output: ResearchPlan (sub_topics, queries, analysis flags)
└────┬─────┘
     │
     ▼
┌──────────┐
│  🔍      │  Executes search queries using DuckDuckGo, arXiv, etc.
│Researcher│  Output: Search results with URLs and snippets
└────┬─────┘
     │
     ▼
┌──────────┐
│  📈      │  Analyzes findings for patterns, statistics, insights
│ Analyst  │  Output: DataAnalysisResult (summary, stats, recommendations)
└────┬─────┘
     │
     ▼
┌──────────┐
│  ✅      │  Verifies claims, cross-references sources
│FactCheck │  Output: Claim verification with confidence scores
└────┬─────┘
     │
     ▼
┌──────────┐
│  📝      │  Generates comprehensive Markdown report
│ Report   │  Output: Final report with executive summary, findings, sources
│ Writer   │
└──────────┘
```

### State Management

State flows through the graph using LangGraph's `Command` pattern:
- **Input**: `research_topic`, `messages`
- **Intermediate**: `research_plan`, `search_results`, `analysis_results`, `fact_check_results`
- **Output**: `final_report`

### Memory Design

- **Session Memory**: Full state tracking via `StateTracker` singleton
- **Token Memory**: `TokenCounter` tracks usage across all nodes
- **Persistent Memory**: `WorkflowLogger` saves execution logs as JSON
- **Knowledge Memory**: `KnowledgeBase` with ChromaDB vector store

---

## 🛠️ Available Tools

| Tool | Description | API Key Required |
|------|-------------|------------------|
| `duckduckgo_search` | Web search via DuckDuckGo | No |
| `arxiv_search` | Academic paper search | No |
| `read_file_tool` | Read local text files | No |
| `parse_pdf_tool` | Extract text from PDF | No |
| `tavily_search` | Enhanced web search (optional) | Yes |

---

## 🔌 MCP Integration

AgentFlow Studio supports Model Context Protocol (MCP) for connecting external tool servers:

```python
# Configure MCP in your .env or config
MCP_CONFIG = {
    "url": "https://your-mcp-server.com",
    "tools": ["search", "database", "calculator"],
    "auth_required": False
}
```

---

## 📈 Key Features (vs Base Project)

Compared to `langchain-ai/open_deep_research`, AgentFlow Studio adds:

| Feature | open_deep_research | AgentFlow Studio |
|---------|-------------------|------------------|
| **Agent Types** | Supervisor + Researcher | Planner, Researcher, Analyst, FactChecker, ReportWriter |
| **Tools** | Tavily search | DuckDuckGo, arXiv, File, PDF, Tavily |
| **RAG** | ❌ | ✅ ChromaDB Knowledge Base |
| **Dashboard** | LangGraph Studio only | ✅ Custom Web Dashboard |
| **Token Tracking** | ❌ | ✅ Per-node token counting + cost estimation |
| **State Tracking** | ❌ | ✅ Real-time agent state timeline |
| **Execution Logging** | ❌ | ✅ JSON workflow logs |
| **MCP** | ✅ | ✅ Enhanced MCP management |
| **Visualization** | Basic graph view | Rich pipeline visualization + timeline |

---

## 📁 Project Structure

```
agentflow-studio/
├── src/agentflow_studio/
│   ├── __init__.py
│   ├── main.py                  # CLI entry point
│   ├── graph.py                 # LangGraph workflow definition
│   ├── agents/                  # Agent implementations
│   │   ├── __init__.py
│   │   ├── fact_checker.py      # Fact checking agent
│   │   └── data_analyst.py      # Data analysis agent
│   ├── tools/                   # Tool implementations
│   │   ├── __init__.py
│   │   ├── enhanced_search.py   # DuckDuckGo + arXiv search
│   │   └── file_tools.py        # File + PDF tools
│   ├── rag/                     # RAG module
│   │   ├── __init__.py
│   │   └── knowledge_base.py    # ChromaDB vector store
│   ├── tracker/                 # Tracking & monitoring
│   │   ├── __init__.py
│   │   ├── state_tracker.py     # Agent state tracking
│   │   ├── token_counter.py     # Token usage tracking
│   │   └── workflow_logger.py   # Execution logging
│   └── dashboard/               # Web dashboard
│       ├── __init__.py
│       ├── server.py            # FastAPI server
│       └── templates/
│           └── dashboard.html   # Dashboard UI
├── examples/                    # Example scripts
│   ├── basic_research.py
│   ├── rag_research.py
│   └── start_dashboard.py
├── tests/                       # Test files
├── pyproject.toml
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🧪 Running Tests

```bash
pip install -e ".[dev]"
pytest tests/
```

---

## 🤝 Contributing

Contributions are welcome! Areas for contribution:

1. **New Agents**: Add specialized agents (Code Analyst, Translator, etc.)
2. **New Tools**: Integrate more search APIs, data sources
3. **Dashboard Enhancements**: Add charts, graphs, export features
4. **RAG Improvements**: Better chunking, hybrid search, re-ranking
5. **Multi-LLM Support**: Add more model providers

---

## 📝 Resume Project Description

> **AgentFlow Studio** - An enhanced AI Agent workflow platform built on LangGraph. Designed and implemented a 5-agent pipeline (Planner → Researcher → Analyst → FactChecker → ReportWriter) with real-time visualization dashboard. Integrated RAG knowledge base using ChromaDB, multi-tool search (DuckDuckGo, arXiv), and comprehensive execution tracking including token counting, cost estimation, and state monitoring. Added MCP protocol support for external tool integration. Built with FastAPI dashboard featuring agent timeline, tool call logging, and token usage analytics.

---

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

---

## ⭐ Acknowledgments

- Built on [LangGraph](https://github.com/langchain-ai/langgraph) by LangChain AI
- Inspired by [open_deep_research](https://github.com/langchain-ai/open_deep_research)
- Uses [ChromaDB](https://github.com/chroma-core/chroma) for vector search
