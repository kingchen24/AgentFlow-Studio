"""AgentFlow Studio Dashboard - Real-time workflow visualization web server."""

import json
import os
import time
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from agentflow_studio.tracker.state_tracker import StateTracker
from agentflow_studio.tracker.token_counter import TokenCounter
from agentflow_studio.tracker.workflow_logger import WorkflowLogger

app = FastAPI(title="AgentFlow Studio Dashboard", version="0.1.0")

# Templates directory
TEMPLATES_DIR = Path(__file__).parent / "templates"
TEMPLATES_DIR.mkdir(exist_ok=True)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Main dashboard page."""
    return templates.TemplateResponse("dashboard.html", {"request": request})


@app.get("/api/workflow/status")
async def workflow_status():
    """Get current workflow status."""
    tracker = StateTracker.get_instance()
    token_counter = TokenCounter.get_instance()
    
    summary = tracker.get_summary()
    token_usage = token_counter.get_total_usage()
    
    return {
        "workflow": summary,
        "tokens": token_usage,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/workflow/timeline")
async def workflow_timeline():
    """Get agent state timeline."""
    tracker = StateTracker.get_instance()
    return {"timeline": tracker.get_agent_timeline()}


@app.get("/api/workflow/tools")
async def workflow_tools():
    """Get tool call history."""
    tracker = StateTracker.get_instance()
    return {
        "tool_calls": [
            {
                "tool": r.tool_name,
                "duration": r.end_time - r.start_time,
                "success": r.success,
                "args": str(r.args)[:200],
                "result_preview": r.result_summary[:200]
            }
            for r in tracker.tool_calls
        ]
    }


@app.get("/api/workflow/nodes")
async def workflow_nodes():
    """Get node execution path."""
    tracker = StateTracker.get_instance()
    return {
        "nodes": [
            {
                "name": r.node_name,
                "duration": r.end_time - r.start_time,
                "success": r.success,
                "input_keys": r.input_state_keys,
                "output_keys": r.output_state_keys
            }
            for r in tracker.node_executions
        ]
    }


@app.get("/api/workflow/tokens")
async def workflow_tokens():
    """Get token usage breakdown."""
    token_counter = TokenCounter.get_instance()
    return token_counter.get_total_usage()


@app.get("/api/logs/recent")
async def recent_logs(limit: int = 10):
    """Get recent workflow logs."""
    logger = WorkflowLogger.get_instance()
    return {"logs": logger.get_recent_logs(limit)}


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


def create_dashboard_server():
    """Create and return the dashboard FastAPI app."""
    return app
