"""Token Counter - tracks token consumption across the workflow."""

import tiktoken
from typing import Dict, Optional
from dataclasses import dataclass, field


@dataclass
class TokenUsage:
    """Token usage record for a single call."""
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


# Approximate pricing per 1M tokens (as of 2025-2026)
MODEL_PRICING = {
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4": {"input": 30.00, "output": 60.00},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    "claude-sonnet-4": {"input": 3.00, "output": 15.00},
    "claude-opus-4": {"input": 15.00, "output": 75.00},
    "claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
    "claude-3-5-haiku": {"input": 0.80, "output": 4.00},
    "deepseek-chat": {"input": 0.27, "output": 1.10},
    "deepseek-reasoner": {"input": 0.55, "output": 2.19},
}


class TokenCounter:
    """Tracks token usage across all LLM calls in the workflow.
    
    Singleton pattern for consistent tracking.
    """
    
    _instance: Optional["TokenCounter"] = None
    
    def __init__(self):
        self.usages: Dict[str, list] = {}  # node_name -> [TokenUsage]
        self._encoders: Dict[str, any] = {}
    
    @classmethod
    def get_instance(cls) -> "TokenCounter":
        """Get or create singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def reset(cls):
        """Reset for new session."""
        cls._instance = cls()
    
    def _get_encoder(self, model: str = "gpt-4o"):
        """Get or create a tokenizer for a model."""
        if model not in self._encoders:
            try:
                self._encoders[model] = tiktoken.encoding_for_model(model)
            except Exception:
                self._encoders[model] = tiktoken.get_encoding("cl100k_base")
        return self._encoders[model]
    
    def estimate_tokens(self, text: str, model: str = "gpt-4o") -> int:
        """Estimate token count for a text string."""
        if not text:
            return 0
        try:
            encoder = self._get_encoder(model)
            return len(encoder.encode(text))
        except Exception:
            # Rough estimate: ~4 chars per token
            return len(text) // 4
    
    def record_usage(
        self,
        node_name: str,
        model: str,
        prompt_text: str = "",
        completion_text: str = "",
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None
    ):
        """Record token usage for a node.
        
        Args:
            node_name: Name of the workflow node
            model: Model identifier
            prompt_text: Prompt text (for estimation if token counts not provided)
            completion_text: Completion text (for estimation if token counts not provided)
            prompt_tokens: Actual prompt token count (from API response)
            completion_tokens: Actual completion token count (from API response)
        """
        if prompt_tokens is None:
            prompt_tokens = self.estimate_tokens(prompt_text, model)
        if completion_tokens is None:
            completion_tokens = self.estimate_tokens(completion_text, model)
        
        total = prompt_tokens + completion_tokens
        
        # Calculate cost
        cost = 0.0
        model_key = model.split(":")[-1] if ":" in model else model
        for pricing_key, pricing in MODEL_PRICING.items():
            if pricing_key in model_key.lower():
                cost = (prompt_tokens / 1_000_000) * pricing["input"] + \
                       (completion_tokens / 1_000_000) * pricing["output"]
                break
        
        usage = TokenUsage(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total,
            cost_usd=cost
        )
        
        if node_name not in self.usages:
            self.usages[node_name] = []
        self.usages[node_name].append(usage)
    
    def get_node_token_usage(self, node_name: str) -> Dict:
        """Get token usage summary for a specific node."""
        if node_name not in self.usages:
            return {"node": node_name, "calls": 0, "total_tokens": 0, "total_cost": 0.0}
        
        usages = self.usages[node_name]
        return {
            "node": node_name,
            "calls": len(usages),
            "total_prompt_tokens": sum(u.prompt_tokens for u in usages),
            "total_completion_tokens": sum(u.completion_tokens for u in usages),
            "total_tokens": sum(u.total_tokens for u in usages),
            "total_cost": sum(u.cost_usd for u in usages),
            "models_used": list(set(u.model for u in usages))
        }
    
    def get_total_usage(self) -> Dict:
        """Get total token usage across all nodes."""
        all_usages = []
        for usages in self.usages.values():
            all_usages.extend(usages)
        
        if not all_usages:
            return {
                "total_calls": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_tokens": 0,
                "total_cost": 0.0,
                "by_node": {}
            }
        
        return {
            "total_calls": len(all_usages),
            "total_prompt_tokens": sum(u.prompt_tokens for u in all_usages),
            "total_completion_tokens": sum(u.completion_tokens for u in all_usages),
            "total_tokens": sum(u.total_tokens for u in all_usages),
            "total_cost": sum(u.cost_usd for u in all_usages),
            "by_node": {
                node: self.get_node_token_usage(node)
                for node in self.usages
            }
        }
