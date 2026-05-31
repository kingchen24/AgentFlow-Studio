"""State Tracker - monitors and records agent state changes throughout workflow execution."""

import time
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class AgentStateRecord:
    """Record of an agent's state at a point in time."""
    agent_name: str
    state: str  # pending, running, completed, error
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallRecord:
    """Record of a tool call."""
    tool_name: str
    args: Dict[str, Any]
    result_summary: str
    start_time: float
    end_time: float
    success: bool
    error: Optional[str] = None


@dataclass
class NodeExecutionRecord:
    """Record of a graph node execution."""
    node_name: str
    start_time: float
    end_time: float
    input_state_keys: List[str]
    output_state_keys: List[str]
    success: bool
    error: Optional[str] = None


class StateTracker:
    """Tracks agent states, tool calls, and node executions throughout the workflow.
    
    Singleton pattern ensures consistent tracking across all components.
    """
    
    _instance: Optional["StateTracker"] = None
    
    def __init__(self):
        self.agent_states: List[AgentStateRecord] = []
        self.tool_calls: List[ToolCallRecord] = []
        self.node_executions: List[NodeExecutionRecord] = []
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.workflow_name: str = "default"
        self.session_id: str = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    @classmethod
    def get_instance(cls) -> "StateTracker":
        """Get or create the singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def reset(cls):
        """Reset the singleton instance for a new session."""
        cls._instance = cls()
    
    def start_workflow(self, name: str = "default"):
        """Mark the start of a workflow execution."""
        self.workflow_name = name
        self.start_time = time.time()
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def end_workflow(self):
        """Mark the end of a workflow execution."""
        self.end_time = time.time()
    
    def log_agent_state(self, agent_name: str, state: str, metadata: Dict[str, Any] = None):
        """Log an agent state change."""
        record = AgentStateRecord(
            agent_name=agent_name,
            state=state,
            timestamp=time.time(),
            metadata=metadata or {}
        )
        self.agent_states.append(record)
    
    def log_tool_call(
        self, 
        tool_name: str, 
        args: Dict[str, Any], 
        result_summary: str,
        start_time: float,
        end_time: float,
        success: bool = True,
        error: Optional[str] = None
    ):
        """Log a tool call execution."""
        record = ToolCallRecord(
            tool_name=tool_name,
            args=args,
            result_summary=result_summary[:500],
            start_time=start_time,
            end_time=end_time,
            success=success,
            error=error
        )
        self.tool_calls.append(record)
    
    def log_node_execution(
        self,
        node_name: str,
        start_time: float,
        end_time: float,
        input_state_keys: List[str],
        output_state_keys: List[str],
        success: bool = True,
        error: Optional[str] = None
    ):
        """Log a node execution."""
        record = NodeExecutionRecord(
            node_name=node_name,
            start_time=start_time,
            end_time=end_time,
            input_state_keys=input_state_keys,
            output_state_keys=output_state_keys,
            success=success,
            error=error
        )
        self.node_executions.append(record)
    
    def get_agent_timeline(self) -> List[Dict]:
        """Get agent state changes as a timeline."""
        return [
            {
                "agent": r.agent_name,
                "state": r.state,
                "timestamp": r.timestamp,
                "elapsed": r.timestamp - (self.start_time or r.timestamp),
                "metadata": r.metadata
            }
            for r in self.agent_states
        ]
    
    def get_execution_path(self) -> List[str]:
        """Get the ordered execution path of nodes."""
        return [r.node_name for r in self.node_executions]
    
    def get_total_execution_time(self) -> float:
        """Get total workflow execution time in seconds."""
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return 0.0
    
    def get_node_execution_times(self) -> Dict[str, float]:
        """Get execution time for each node."""
        times = {}
        for r in self.node_executions:
            duration = r.end_time - r.start_time
            if r.node_name in times:
                times[r.node_name] += duration
            else:
                times[r.node_name] = duration
        return times
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a comprehensive summary of the workflow execution."""
        return {
            "session_id": self.session_id,
            "workflow_name": self.workflow_name,
            "total_time": self.get_total_execution_time(),
            "agent_states": len(self.agent_states),
            "tool_calls": len(self.tool_calls),
            "node_executions": len(self.node_executions),
            "execution_path": self.get_execution_path(),
            "node_times": self.get_node_execution_times(),
            "agent_timeline": self.get_agent_timeline(),
            "tool_calls_detail": [
                {
                    "tool": r.tool_name,
                    "duration": r.end_time - r.start_time,
                    "success": r.success,
                    "args_preview": str(r.args)[:200]
                }
                for r in self.tool_calls
            ]
        }
