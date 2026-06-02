"""
app/agents/base_agent.py

Base agent class — foundation for all agents.

WHAT IS AN AGENT LOOP?
1. Receive task
2. Think (call LLM with task + context)
3. Decide (should I use a tool? am I done?)
4. Act (call tool if needed)
5. Observe (add tool result to context)
6. Repeat from step 2 until done
7. Return final answer

This is called the ReAct pattern:
Reason → Act → Observe → Reason → Act...

WHY A BASE CLASS?
All agents share:
- LLM calling logic
- Memory (conversation history)
- Logging
- Error handling
- Token management

Each agent only defines:
- Its specific tools
- Its system prompt
- Its specific task logic
"""

import json
import time
from abc import ABC, abstractmethod
from groq import Groq
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class BaseAgent(ABC):
    """
    Base class for all agents.

    AGENT ANATOMY:
    - name: identifies the agent in logs
    - system_prompt: defines agent's role and behavior
    - tools: functions the agent can call
    - memory: conversation history
    - max_iterations: prevents infinite loops
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        max_iterations: int = 5,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.memory = []            # conversation history
        self.iteration_count = 0
        self.client = Groq(api_key=settings.groq_api_key)

        logger.info("agent_initialized", agent=self.name)

    def think(self, user_message: str) -> str:
        """
        Core LLM call — agent reasons about current state.

        Adds message to memory, calls LLM,
        adds response to memory, returns response.

        WHY MAINTAIN MEMORY?
        Each LLM call is stateless.
        Memory = we manually include previous
        messages in every call.
        This gives the agent "continuity".
        """
        # Add user message to memory
        self.memory.append({
            "role": "user",
            "content": user_message
        })

        # Call LLM with full conversation history
        response = self.client.chat.completions.create(
            model=settings.groq_model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                *self.memory
            ],
            temperature=0.1,
            max_tokens=1000,
        )

        assistant_message = response.choices[0].message.content

        # Add response to memory
        self.memory.append({
            "role": "assistant",
            "content": assistant_message
        })

        return assistant_message

    def remember(self, role: str, content: str):
        """Add a message to agent memory manually."""
        self.memory.append({"role": role, "content": content})

    def clear_memory(self):
        """Reset conversation history for new task."""
        self.memory = []
        self.iteration_count = 0

    def log_step(self, step: str, details: dict = None):
        """Structured logging for agent steps."""
        logger.info(
            "agent_step",
            agent=self.name,
            step=step,
            iteration=self.iteration_count,
            **(details or {})
        )

    @abstractmethod
    def run(self, task: str) -> dict:
        """
        Execute the agent's main task.
        Each agent implements its own run() logic.
        Must return a dict with results.
        """
        pass


class AgentResult:
    """
    Standardized result from any agent.
    All agents return this same structure.

    WHY STANDARDIZE?
    Orchestrator needs to pass results between agents.
    Consistent structure = easier composition.
    """

    def __init__(
        self,
        agent_name: str,
        task: str,
        output: dict,
        success: bool = True,
        error: str = None,
        duration_seconds: float = 0.0,
    ):
        self.agent_name = agent_name
        self.task = task
        self.output = output
        self.success = success
        self.error = error
        self.duration_seconds = duration_seconds

    def to_dict(self) -> dict:
        return {
            "agent": self.agent_name,
            "task": self.task,
            "output": self.output,
            "success": self.success,
            "error": self.error,
            "duration_seconds": self.duration_seconds,
        }