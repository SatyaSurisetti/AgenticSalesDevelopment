# Agentic Sales Development Platform

A production-grade, multi-agent system that autonomously researches prospects,
personalizes outreach, qualifies leads, and books meetings — from ICP to calendar invite.

---

## Architecture: 10 Agents

```
                    ┌─────────────────────────────┐
                    │   Agent 00 — Orchestrator    │
                    │   Master Control & Router    │
                    └──────────────┬──────────────┘
                                   │ dispatches
          ┌────────────────────────┼────────────────────────┐
          │                        │                        │
    ┌─────▼──────┐          ┌──────▼──────┐         ┌──────▼──────┐
    │ Agent 01   │          │  Agent 02   │         │  Agent 03   │
    │ ICP &      │─────────▶│  Data       │────────▶│  Signal     │
    │ Research   │          │  Enrichment │         │  Detection  │
    └────────────┘          └─────────────┘         └──────┬──────┘
                                                           │
    ┌──────────────────────────────────────────────────────▼──────┐
    │ Agent 04 — Personalization                                   │
    │ Generates hyper-personalised email + LinkedIn messages       │
    └──────────────────────────────────────┬──────────────────────┘
                                           │
    ┌──────────────────────────────────────▼──────────────────────┐
    │ Agent 05 — Outreach Sequence                                 │
    │ Executes multi-touch, multi-channel cadence                  │
    └──────────────────────────────────────┬──────────────────────┘
                                           │
    ┌──────────────────────────────────────▼──────────────────────┐
    │ Agent 06 — Qualification (BANT/MEDDIC)                       │
    │ Scores leads, routes: hot → AE / warm → nurture              │
    └────────┬─────────────────────────────┬───────────────────────┘
             │ (hot leads only)            │
    ┌────────▼──────────┐      ┌───────────▼──────────────────────┐
    │ Agent 07          │      │ Agent 08 — CRM Sync & Reporting   │
    │ Meeting Scheduler │      │ Syncs all data, generates reports │
    └───────────────────┘      └──────────────────────────────────┘

    ┌──────────────────────────────────────────────────────────────┐
    │ Agent 09 — Human-in-Loop & Guardrails (always active)        │
    │ Compliance, content safety, audit trail, escalation          │
    └──────────────────────────────────────────────────────────────┘
```

---

## File Structure

```
agentic_sales_dev/
├── models.py                  # Shared Pydantic data models
├── agent_base.py              # Abstract base class for all agents
├── agent_00_orchestrator.py   # Agent 00: Master control
├── agent_01_icp_research.py   # Agent 01: ICP & research
├── agent_02_data_enrichment.py # Agent 02: Data enrichment
├── agents_03_04_05.py         # Agents 03 (Signal), 04 (Personalization), 05 (Outreach)
├── agents_06_07_08_09.py      # Agents 06 (Qualification), 07 (Scheduler), 08 (CRM), 09 (Guardrails)
├── main.py                    # Entry point — wires and runs the full pipeline
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set environment variables (or create a .env file)
export OPENAI_API_KEY=sk-...
export HUBSPOT_API_KEY=...        # optional
export SENDGRID_API_KEY=...       # optional

# 3. Run the pipeline
python main.py
```

Without API keys set, the platform runs in **dry-run mode**: ICP research uses
mock company data, email sends are logged not sent, and CRM sync is simulated.

---

## Agent Reference

| Agent | ID | Key Task | Input | Output |
|-------|-----|----------|-------|--------|
| Orchestrator | 00 | Pipeline control | Prospect list | Full pipeline results |
| ICP & Research | 01 | Build prospect list | ICP criteria | Scored prospects |
| Data Enrichment | 02 | Enrich records | Raw prospect | Enriched prospect |
| Signal Detection | 03 | Buying intent | Enriched prospect | Signal-scored prospect |
| Personalization | 04 | Write messages | Signal-scored prospect | Personalised messages |
| Outreach Sequence | 05 | Send campaign | Personalized prospect | Active sequence |
| Qualification | 06 | BANT scoring | Replied prospect | Routed lead |
| Meeting Scheduler | 07 | Book meeting | Qualified (hot) lead | Meeting booking |
| CRM Sync | 08 | Sync + report | Any prospect | CRM records + report |
| Guardrails | 09 | Safety + audit | Escalated results | Audit trail + tickets |

---

## Extending the Platform

**Add a new agent:**
1. Subclass `AgentBase` in a new file
2. Set `agent_id` and `agent_name`
3. Implement `_execute(task) -> AgentResult`
4. Register in `main.py` `build_registry()`
5. Add to `OrchestratorAgent.PIPELINE_ORDER`

**Switch CRM platform:**
Set `crm_platform = "salesforce"` in config and provide `salesforce_token` + `salesforce_instance_url`.

**Switch qualification framework:**
Set `framework = "meddic"` in config (MEDDIC scoring logic to be implemented in `QualificationAgent`).
