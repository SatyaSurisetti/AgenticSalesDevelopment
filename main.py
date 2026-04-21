"""
main.py — Agentic Sales Development Platform
=============================================
Full integration: wires all 10 agents (00–09), runs the pipeline
end-to-end on a sample prospect list, and prints a final report.

Run:
    python main.py

Environment variables (optional — set for live API calls):
    OPENAI_API_KEY
    SENDGRID_API_KEY
    HUBSPOT_API_KEY
    SALESFORCE_TOKEN
    SALESFORCE_INSTANCE_URL
    CLEARBIT_API_KEY
    APOLLO_API_KEY
    HUNTER_API_KEY
    CRUNCHBASE_API_KEY
    LINKEDIN_API_KEY
    CALENDLY_API_KEY
    ZOOM_API_KEY
    NEWSAPI_KEY
    SLACK_WEBHOOK
"""

from __future__ import annotations
import json
import logging
import os
import uuid
from datetime import datetime

# ── Import all agents ─────────────────────────────────────────────
from agent_00_orchestrator import OrchestratorAgent
from agent_01_icp_research import ICPResearchAgent
from agent_02_data_enrichment import DataEnrichmentAgent
from agents_03_04_05 import (
    OutreachSequenceAgent,
    PersonalizationAgent,
    SignalDetectionAgent,
)
from agents_06_07_08_09 import (
    CRMSyncAgent,
    HumanInLoopGuardrailsAgent,
    MeetingSchedulerAgent,
    QualificationAgent,
)
from models import AgentTask

# ── Logging setup ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("main")


# ── Shared config (populated from env vars) ───────────────────────

def build_config() -> dict:
    return {
        "openai_api_key":          os.getenv("OPENAI_API_KEY", ""),
        "sendgrid_api_key":        os.getenv("SENDGRID_API_KEY", ""),
        "hubspot_api_key":         os.getenv("HUBSPOT_API_KEY", ""),
        "salesforce_token":        os.getenv("SALESFORCE_TOKEN", ""),
        "salesforce_instance_url": os.getenv("SALESFORCE_INSTANCE_URL", ""),
        "clearbit_api_key":        os.getenv("CLEARBIT_API_KEY", ""),
        "apollo_api_key":          os.getenv("APOLLO_API_KEY", ""),
        "hunter_api_key":          os.getenv("HUNTER_API_KEY", ""),
        "crunchbase_api_key":      os.getenv("CRUNCHBASE_API_KEY", ""),
        "linkedin_api_key":        os.getenv("LINKEDIN_API_KEY", ""),
        "calendly_api_key":        os.getenv("CALENDLY_API_KEY", ""),
        "zoom_api_key":            os.getenv("ZOOM_API_KEY", ""),
        "newsapi_key":             os.getenv("NEWSAPI_KEY", ""),
        "slack_webhook":           os.getenv("SLACK_WEBHOOK", ""),
        "builtwith_api_key":       os.getenv("BUILTWITH_API_KEY", ""),
        "g2_api_key":              os.getenv("G2_API_KEY", ""),
        # CRM platform: "hubspot" | "salesforce"
        "crm_platform": "hubspot",
        # AE details for meeting scheduler
        "ae_name": "Alex Johnson",
        "ae_email": "alex.johnson@yourdomain.com",
        "ae_calendly_url": "https://calendly.com/alex-johnson/30min",
        "from_email": "satya@yourdomain.com",
        "from_name": "Satya Surisetti",
        # Guardrails
        "opt_out_emails": [],
        # BANT or MEDDIC
        "framework": "bant",
    }


# ── Agent registry factory ────────────────────────────────────────

def build_registry(config: dict) -> dict:
    """Instantiate and register all 9 specialist agents (01–09)."""
    return {
        "01": ICPResearchAgent(config),
        "02": DataEnrichmentAgent(config),
        "03": SignalDetectionAgent(config),
        "04": PersonalizationAgent(config),
        "05": OutreachSequenceAgent(config),
        "06": QualificationAgent(config),
        "07": MeetingSchedulerAgent(config),
        "08": CRMSyncAgent(config),
        "09": HumanInLoopGuardrailsAgent(config),
    }


# ── Sample ICP criteria & target markets ──────────────────────────

SAMPLE_ICP = {
    "industries": ["Financial Services", "Healthcare", "Retail"],
    "employee_min": 200,
    "employee_max": 10000,
    "revenue_min_usd": 10_000_000,
    "required_tech_stack": [],
    "desired_tech_stack": ["Salesforce", "SAP", "Workday"],
    "excluded_tech_stack": [],
    "geo_regions": ["USA", "UK", "Singapore"],
    "seniority_targets": ["C-Suite", "VP", "Director"],
}

SAMPLE_EXCLUDED_DOMAINS = ["yourcompany.com", "existingclient.com"]
SAMPLE_TARGET_MARKETS = ["Financial Services", "Healthcare", "Retail", "Manufacturing"]


# ── Main ──────────────────────────────────────────────────────────

def main() -> None:
    logger.info("=" * 60)
    logger.info("Agentic Sales Development Platform — Starting Up")
    logger.info("=" * 60)

    config = build_config()
    registry = build_registry(config)
    orchestrator = OrchestratorAgent(agent_registry=registry, config=config)

    # ── Step 1: ICP Research (Agent 01 runs standalone first to produce prospect list)
    logger.info("\n[PHASE 1] ICP Research — building prospect list...")
    research_task = AgentTask(
        task_id=str(uuid.uuid4()),
        agent_id="01",
        payload={
            "icp_criteria": SAMPLE_ICP,
            "target_markets": SAMPLE_TARGET_MARKETS,
            "excluded_domains": SAMPLE_EXCLUDED_DOMAINS,
        },
    )
    research_result = registry["01"].run(research_task)

    if not research_result.success:
        logger.error("ICP Research failed: %s", research_result.error)
        return

    prospects_raw = research_result.data.get("prospects", [])
    logger.info("Agent 01 produced %d prospects", len(prospects_raw))

    if not prospects_raw:
        logger.warning("No prospects found — exiting.")
        return

    # ── Step 2: Run full pipeline via Orchestrator (Agents 02–09)
    logger.info("\n[PHASE 2] Full pipeline — dispatching to Orchestrator...")
    pipeline_task = AgentTask(
        task_id=str(uuid.uuid4()),
        agent_id="00",
        payload={"prospects": prospects_raw},
    )
    pipeline_result = orchestrator.run(pipeline_task)

    # ── Step 3: Print final report
    logger.info("\n[PHASE 3] Pipeline complete — printing report...")
    _print_report(pipeline_result.data)

    # ── Step 4: Print pipeline status per prospect
    logger.info("\n[PHASE 4] Prospect pipeline status:")
    status = orchestrator.get_pipeline_status()
    for pid, info in status.items():
        logger.info(
            "  Prospect %s | status=%-20s | steps=%s | failed=%s | escalated=%s",
            pid[:8],
            info["prospect_status"],
            info["steps_done"],
            info["failed"] or "none",
            info["escalated"] or "none",
        )

    # ── Step 5: Print Agent 09 audit trail
    guardrails: HumanInLoopGuardrailsAgent = registry["09"]  # type: ignore
    audit = guardrails.get_audit_trail()
    if audit:
        logger.info("\n[AUDIT TRAIL] %d entries logged by Agent 09", len(audit))
        for entry in audit[:3]:  # print first 3
            logger.info(
                "  %s | risk=%-8s | violations=%s",
                entry["audit_id"][:8],
                entry["risk_level"],
                entry["violations"] or "none",
            )


def _print_report(data: dict) -> None:
    summary = data.get("summary", {})
    print("\n" + "=" * 60)
    print("  AGENTIC SALES DEVELOPMENT — PIPELINE REPORT")
    print("  Generated:", datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"))
    print("=" * 60)
    print(f"  Total prospects processed : {summary.get('total', 0)}")
    print(f"  Pipeline completed        : {summary.get('completed', 0)}")
    print(f"  Meetings booked           : {summary.get('meetings_booked', 0)}")
    print(f"  Qualified leads           : {summary.get('qualified', 0)}")
    print(f"  Disqualified              : {summary.get('disqualified', 0)}")
    print(f"  Escalated for review      : {summary.get('escalated', 0)}")
    print(f"  Pipeline errors           : {summary.get('failed', 0)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
