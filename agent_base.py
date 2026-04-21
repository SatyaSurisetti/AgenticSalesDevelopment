"""
Base agent class — every agent (00–09) inherits from AgentBase.
Provides lifecycle hooks, logging, confidence gating, and escalation support.
"""

from __future__ import annotations
import logging
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, Optional

from models import AgentResult, AgentTask, EscalationReason, EscalationTicket

logger = logging.getLogger(__name__)


class AgentBase(ABC):
    """
    Abstract base for all 10 agents.

    Subclasses must implement:
        - agent_id (class attribute)
        - agent_name (class attribute)
        - _execute(task) → AgentResult

    The public run(task) method wraps _execute with:
        - Pre/post logging
        - Exception catching → safe AgentResult
        - Confidence threshold enforcement
        - Automatic escalation ticket creation
    """

    agent_id: str = "base"
    agent_name: str = "Base Agent"
    confidence_threshold: float = 0.70   # below this → escalate
    max_retries: int = 3

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._logger = logging.getLogger(f"agent.{self.agent_id}")

    # ── Public entry point ────────────────────────────────────────

    def run(self, task: AgentTask) -> AgentResult:
        """Execute the task with full lifecycle management."""
        self._logger.info(
            "START  task_id=%s  agent=%s  prospect=%s",
            task.task_id, self.agent_id, task.prospect_id
        )
        start = datetime.utcnow()

        for attempt in range(1, self.max_retries + 1):
            try:
                result = self._execute(task)
                result.task_id = task.task_id
                result.agent_id = self.agent_id

                # Gate on confidence
                if result.confidence < self.confidence_threshold and not result.requires_human_review:
                    result.requires_human_review = True
                    result.escalation_reason = (
                        result.escalation_reason or EscalationReason.LOW_CONFIDENCE
                    )

                elapsed = (datetime.utcnow() - start).total_seconds()
                self._logger.info(
                    "DONE   task_id=%s  success=%s  confidence=%.2f  elapsed=%.2fs",
                    task.task_id, result.success, result.confidence, elapsed
                )
                return result

            except Exception as exc:  # noqa: BLE001
                self._logger.warning(
                    "RETRY  attempt=%d/%d  task_id=%s  error=%s",
                    attempt, self.max_retries, task.task_id, exc
                )
                if attempt == self.max_retries:
                    self._logger.error(
                        "FAIL   task_id=%s  agent=%s  error=%s",
                        task.task_id, self.agent_id, exc
                    )
                    return AgentResult(
                        task_id=task.task_id,
                        agent_id=self.agent_id,
                        success=False,
                        error=str(exc),
                        confidence=0.0,
                        requires_human_review=True,
                        escalation_reason=EscalationReason.LOW_CONFIDENCE,
                    )

    # ── Abstract core ─────────────────────────────────────────────

    @abstractmethod
    def _execute(self, task: AgentTask) -> AgentResult:
        """Core agent logic. Subclasses implement this."""
        ...

    # ── Helpers available to all agents ──────────────────────────

    def _make_task_id(self) -> str:
        return str(uuid.uuid4())

    def _make_escalation_ticket(
        self,
        agent_id: str,
        reason: EscalationReason,
        context: str,
        suggested_action: str,
        prospect_id: Optional[str] = None,
    ) -> EscalationTicket:
        return EscalationTicket(
            ticket_id=str(uuid.uuid4()),
            agent_id=agent_id,
            prospect_id=prospect_id,
            reason=reason,
            context=context,
            suggested_action=suggested_action,
        )

    def _log_info(self, msg: str, **kwargs: Any) -> None:
        self._logger.info(msg, *kwargs.values() if kwargs else ())

    def _log_warning(self, msg: str, **kwargs: Any) -> None:
        self._logger.warning(msg, *kwargs.values() if kwargs else ())
