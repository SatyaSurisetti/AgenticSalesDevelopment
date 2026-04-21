"""
Agent 00 — Orchestrator (Master Control Agent)
================================================
The central coordinator that:
  1. Accepts a raw prospect list as input
  2. Builds an ordered pipeline of agent tasks
  3. Dispatches tasks to each specialist agent in sequence
  4. Routes results, handles errors, and manages state across the full workflow
  5. Escalates to Agent 09 (Human-in-Loop) whenever confidence is low or
     a downstream agent flags human review

Tasks:
  T-00-01  Parse and validate inbound prospect data
  T-00-02  Create ordered task pipeline per prospect
  T-00-03  Dispatch tasks to specialist agents (01–08)
  T-00-04  Monitor pipeline state and detect stalls
  T-00-05  Route escalations to Agent 09
  T-00-06  Aggregate final pipeline report
  T-00-07  Handle retry/fallback logic for failed agent steps
"""

from __future__ import annotations
import asyncio
import logging
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_base import AgentBase
from models import (
    AgentResult,
    AgentTask,
    EscalationReason,
    LeadStatus,
    Prospect,
)

logger = logging.getLogger("agent.00.orchestrator")


# ── Pipeline step definition ──────────────────────────────────────

class PipelineStep:
    """One step in the ordered agent pipeline."""

    def __init__(
        self,
        agent_id: str,
        agent_fn: Callable[[AgentTask], AgentResult],
        required: bool = True,
        depends_on: Optional[str] = None,  # agent_id whose success is required first
    ):
        self.agent_id = agent_id
        self.agent_fn = agent_fn
        self.required = required
        self.depends_on = depends_on


# ── Pipeline execution record ─────────────────────────────────────

class ProspectPipelineRecord:
    """Tracks per-prospect pipeline state."""

    def __init__(self, prospect: Prospect):
        self.prospect = prospect
        self.step_results: Dict[str, AgentResult] = {}
        self.failed_steps: List[str] = []
        self.escalated_steps: List[str] = []
        self.completed = False
        self.started_at = datetime.utcnow()
        self.finished_at: Optional[datetime] = None


# ── Orchestrator ──────────────────────────────────────────────────

class OrchestratorAgent(AgentBase):
    """
    Agent 00 — Master Control Agent.

    Coordinates the full 9-agent pipeline for every prospect.
    Supports both sequential (sync) and concurrent (async) execution modes.
    """

    agent_id = "00"
    agent_name = "Orchestrator Agent"
    confidence_threshold = 0.60   # orchestrator is lenient; individual agents gate harder

    # Pipeline order: (agent_id, required)
    PIPELINE_ORDER: List[Tuple[str, bool]] = [
        ("01", True),   # ICP & Research
        ("02", True),   # Data Enrichment
        ("03", True),   # Signal Detection
        ("04", True),   # Personalization
        ("05", True),   # Outreach Sequence
        ("06", True),   # Qualification
        ("07", False),  # Meeting Scheduler — only runs if lead is hot
        ("08", True),   # CRM Sync & Reporting
        # Agent 09 is called on-demand for escalations, not in main sequence
    ]

    def __init__(
        self,
        agent_registry: Dict[str, AgentBase],
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(config)
        self.registry = agent_registry   # { agent_id: AgentBase instance }
        self._pipeline_records: Dict[str, ProspectPipelineRecord] = {}

    # ── AgentBase contract ────────────────────────────────────────

    def _execute(self, task: AgentTask) -> AgentResult:
        """
        Main orchestration loop.

        Expects task.payload = {
            "prospects": [Prospect.dict(), ...],
            "config": { optional overrides }
        }
        """
        raw_prospects = task.payload.get("prospects", [])
        if not raw_prospects:
            return AgentResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=False,
                error="No prospects provided in payload",
            )

        prospects = [Prospect(**p) if isinstance(p, dict) else p for p in raw_prospects]
        logger.info("Orchestrator received %d prospects", len(prospects))

        results_summary: Dict[str, Any] = {
            "total": len(prospects),
            "completed": 0,
            "meetings_booked": 0,
            "qualified": 0,
            "disqualified": 0,
            "escalated": 0,
            "failed": 0,
        }

        processed_prospects: List[Prospect] = []

        for prospect in prospects:
            record = self._run_prospect_pipeline(prospect)
            self._pipeline_records[prospect.id] = record

            final_prospect = record.prospect
            processed_prospects.append(final_prospect)

            # Tally
            if record.completed:
                results_summary["completed"] += 1
            if final_prospect.status == LeadStatus.MEETING_BOOKED:
                results_summary["meetings_booked"] += 1
            if final_prospect.status == LeadStatus.QUALIFIED:
                results_summary["qualified"] += 1
            if final_prospect.status == LeadStatus.DISQUALIFIED:
                results_summary["disqualified"] += 1
            if record.escalated_steps:
                results_summary["escalated"] += 1
            if record.failed_steps:
                results_summary["failed"] += 1

        return AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=True,
            data={
                "summary": results_summary,
                "prospects": [p.dict() for p in processed_prospects],
            },
            confidence=1.0,
        )

    # ── Per-prospect pipeline ─────────────────────────────────────

    def _run_prospect_pipeline(self, prospect: Prospect) -> ProspectPipelineRecord:
        """Run the full ordered pipeline for a single prospect."""
        record = ProspectPipelineRecord(prospect)

        for agent_id, required in self.PIPELINE_ORDER:
            # Conditional: only schedule meeting if lead is hot
            if agent_id == "07" and not self._is_hot_lead(record.prospect):
                logger.debug(
                    "Skipping Meeting Scheduler for prospect %s (not hot)",
                    prospect.id,
                )
                continue

            result = self._dispatch(agent_id, record.prospect)
            record.step_results[agent_id] = result

            if result.requires_human_review:
                record.escalated_steps.append(agent_id)
                self._escalate_to_agent_09(result, record.prospect)

            if result.success and result.prospect:
                record.prospect = result.prospect  # propagate enriched state
            elif not result.success and required:
                logger.warning(
                    "Required agent %s failed for prospect %s. Halting pipeline.",
                    agent_id, prospect.id,
                )
                record.failed_steps.append(agent_id)
                break  # stop the pipeline for this prospect

        record.completed = True
        record.finished_at = datetime.utcnow()
        return record

    # ── Dispatch helpers ──────────────────────────────────────────

    def _dispatch(self, agent_id: str, prospect: Prospect) -> AgentResult:
        """Build a task and dispatch it to the specified agent."""
        agent = self.registry.get(agent_id)
        if not agent:
            return AgentResult(
                task_id=str(uuid.uuid4()),
                agent_id=agent_id,
                success=False,
                error=f"Agent {agent_id} not found in registry",
            )

        task = AgentTask(
            task_id=str(uuid.uuid4()),
            agent_id=agent_id,
            prospect_id=prospect.id,
            payload={"prospect": prospect.dict()},
        )

        logger.debug("Dispatching to Agent %s for prospect %s", agent_id, prospect.id)
        return agent.run(task)

    def _escalate_to_agent_09(self, result: AgentResult, prospect: Prospect) -> None:
        """Forward low-confidence or flagged results to the guardrails agent."""
        agent_09 = self.registry.get("09")
        if not agent_09:
            logger.warning("Agent 09 (Human-in-Loop) not registered — escalation skipped")
            return

        task = AgentTask(
            task_id=str(uuid.uuid4()),
            agent_id="09",
            prospect_id=prospect.id,
            payload={
                "escalated_result": result.dict(),
                "prospect": prospect.dict(),
                "reason": result.escalation_reason,
            },
            priority=9,  # high priority
        )
        agent_09.run(task)

    # ── Routing logic ─────────────────────────────────────────────

    @staticmethod
    def _is_hot_lead(prospect: Prospect) -> bool:
        """A lead is 'hot' if qualification score >= 70 or status is QUALIFIED."""
        if prospect.status == LeadStatus.QUALIFIED:
            return True
        if prospect.qualification_score and prospect.qualification_score >= 70:
            return True
        return False

    # ── Monitoring helpers ────────────────────────────────────────

    def get_pipeline_status(self) -> Dict[str, Any]:
        """Return current state of all tracked prospect pipelines."""
        return {
            pid: {
                "completed": rec.completed,
                "steps_done": list(rec.step_results.keys()),
                "failed": rec.failed_steps,
                "escalated": rec.escalated_steps,
                "prospect_status": rec.prospect.status,
            }
            for pid, rec in self._pipeline_records.items()
        }

    def retry_failed(self, prospect_id: str) -> Optional[ProspectPipelineRecord]:
        """Re-run the pipeline from the first failed step for a given prospect."""
        record = self._pipeline_records.get(prospect_id)
        if not record or not record.failed_steps:
            return None

        first_failed = record.failed_steps[0]
        failed_index = next(
            (i for i, (aid, _) in enumerate(self.PIPELINE_ORDER) if aid == first_failed),
            None,
        )
        if failed_index is None:
            return None

        # Re-run from failure point
        for agent_id, required in self.PIPELINE_ORDER[failed_index:]:
            result = self._dispatch(agent_id, record.prospect)
            record.step_results[agent_id] = result
            if result.success and result.prospect:
                record.prospect = result.prospect
            elif not result.success and required:
                break

        return record
