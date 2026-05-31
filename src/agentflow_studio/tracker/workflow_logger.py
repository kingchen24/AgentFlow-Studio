"""Workflow Logger - structured logging for workflow execution."""

import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict


@dataclass
class WorkflowLog:
    """Complete workflow execution log."""
    session_id: str
    workflow_name: str
    start_time: str
    end_time: Optional[str] = None
    total_duration_seconds: float = 0.0
    agent_timeline: List[Dict] = field(default_factory=list)
    tool_calls: List[Dict] = field(default_factory=list)
    node_executions: List[Dict] = field(default_factory=list)
    token_usage: Dict = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


class WorkflowLogger:
    """Structured logger for complete workflow execution tracking."""
    
    _instance: Optional["WorkflowLogger"] = None
    
    def __init__(self, log_dir: str = "./logs"):
        self.log_dir = log_dir
        self.current_log: Optional[WorkflowLog] = None
        os.makedirs(log_dir, exist_ok=True)
    
    @classmethod
    def get_instance(cls, log_dir: str = "./logs") -> "WorkflowLogger":
        if cls._instance is None:
            cls._instance = cls(log_dir)
        return cls._instance
    
    @classmethod
    def reset(cls):
        cls._instance = None
    
    def start_session(self, workflow_name: str) -> str:
        """Start a new workflow session."""
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.current_log = WorkflowLog(
            session_id=session_id,
            workflow_name=workflow_name,
            start_time=datetime.now().isoformat()
        )
        return session_id
    
    def end_session(self):
        """End the current workflow session."""
        if self.current_log:
            self.current_log.end_time = datetime.now().isoformat()
            if self.current_log.start_time:
                start = datetime.fromisoformat(self.current_log.start_time)
                end = datetime.fromisoformat(self.current_log.end_time)
                self.current_log.total_duration_seconds = (end - start).total_seconds()
            
            # Save to file
            self._save_log()
    
    def log_error(self, error: str):
        """Log an error."""
        if self.current_log:
            self.current_log.errors.append(error)
    
    def collect_from_tracker(self, state_tracker, token_counter):
        """Collect data from StateTracker and TokenCounter."""
        if not self.current_log:
            return
        
        from agentflow_studio.tracker.state_tracker import StateTracker
        from agentflow_studio.tracker.token_counter import TokenCounter
        
        if state_tracker:
            self.current_log.agent_timeline = state_tracker.get_agent_timeline()
            self.current_log.tool_calls = [
                {
                    "tool": r.tool_name,
                    "duration": r.end_time - r.start_time,
                    "success": r.success,
                    "args_preview": str(r.args)[:200]
                }
                for r in state_tracker.tool_calls
            ]
            self.current_log.node_executions = [
                {
                    "node": r.node_name,
                    "duration": r.end_time - r.start_time,
                    "success": r.success
                }
                for r in state_tracker.node_executions
            ]
        
        if token_counter:
            self.current_log.token_usage = token_counter.get_total_usage()
    
    def _save_log(self):
        """Save the workflow log to a JSON file."""
        if not self.current_log:
            return
        
        filename = f"{self.current_log.session_id}_{self.current_log.workflow_name}.json"
        filepath = os.path.join(self.log_dir, filename)
        
        try:
            log_dict = asdict(self.current_log)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(log_dict, f, indent=2, ensure_ascii=False, default=str)
        except Exception as e:
            print(f"[WorkflowLogger] Error saving log: {e}")
    
    def get_recent_logs(self, limit: int = 10) -> List[Dict]:
        """Get recent workflow logs."""
        logs = []
        try:
            files = sorted(
                [f for f in os.listdir(self.log_dir) if f.endswith(".json")],
                key=lambda x: os.path.getmtime(os.path.join(self.log_dir, x)),
                reverse=True
            )
            
            for filename in files[:limit]:
                filepath = os.path.join(self.log_dir, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    logs.append(json.load(f))
        except Exception:
            pass
        
        return logs
