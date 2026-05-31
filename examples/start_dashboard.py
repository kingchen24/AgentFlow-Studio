"""Example: Start the AgentFlow Studio Dashboard."""

from agentflow_studio.main import start_dashboard

if __name__ == "__main__":
    # Start the dashboard on default port 8765
    start_dashboard(host="127.0.0.1", port=8765)
