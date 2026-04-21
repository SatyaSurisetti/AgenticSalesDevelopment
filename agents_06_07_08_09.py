"""
Agent 06 — Qualification Agent
================================
Evaluates prospect responses, scores lead quality, and makes autonomous
routing decisions based on the configured qualification framework.

Tasks:
  T-06-01  Parse inbound replies and classify intent (hot/warm/cold)
  T-06-02  Ask automated clarifying questions when needed
  T-06-03  Apply BANT / MEDDIC / custom qualification framework
  T-06-04  Score leads 1–100 across Budget, Authority, Need, Timing
  T-06-05  Route hot leads to AE queue with full context packet
  T-06-06  Recycle or disqualify cold leads with reason codes
"""

from __future__ import annotations
import logging
import json
from typing import Any, Dict, Optional

from openai import OpenAI

from agent_base import AgentBase
from models import (
    AgentResult,
    AgentTask,
    EscalationReason,
    LeadStatus,
    Prospect,
    QualificationFramework,
    QualificationResult,
)

logger = logging.getLogger("agent.06.qualification")


class QualificationAgent(AgentBase):

    agent_id = "06"
    agent_name = "Qualification Agent"
    confidence_threshold = 0.68

    HOT_THRESHOLD = 70
    WARM_THRESHOLD = 45

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.llm = OpenAI(api_key=(config or {}).get("openai_api_key", ""))
        self.framework = QualificationFramework(
            (config or {}).get("framework", QualificationFramework.BANT)
        )

    def _execute(self, task: AgentTask) -> AgentResult:
        prospect_data = task.payload.get("prospect")
        prospect = Prospect(**prospect_data) if isinstance(prospect_data, dict) else prospect_data

        reply_text: str = task.payload.get("reply_text", "")

        # T-06-01: Classify intent
        intent = self._classify_intent(reply_text, prospect)

        # T-06-02: Clarifying questions (if warm and incomplete data)
        clarifying_needed = (intent == "warm" and not reply_text)

        # T-06-03 + T-06-04: Score with framework
        qual_result = self._score_bant(prospect, reply_text, intent)

        # T-06-05 / T-06-06: Routing decision
        routing = self._route(qual_result.total_score)
        qual_result.routing = routing

        prospect.qualification_score = qual_result.total_score
        prospect.qualification_notes = qual_result.summary
        prospect.metadata["qualification"] = qual_result.dict()

        if routing == "hot":
            prospect.status = LeadStatus.QUALIFIED
        elif routing == "disqualify":
            prospect.status = LeadStatus.DISQUALIFIED
        # warm/nurture stay in current status

        requires_review = qual_result.total_score >= 85  # high-value — human should verify
        confidence = 0.90 if reply_text else 0.60

        return AgentResult(
            task_id=task.task_id, agent_id=self.agent_id,
            success=True, prospect=prospect, confidence=confidence,
            requires_human_review=requires_review,
            escalation_reason=EscalationReason.HIGH_VALUE_DEAL if requires_review else None,
            data={
                "routing": routing,
                "score": qual_result.total_score,
                "intent": intent,
                "clarifying_needed": clarifying_needed,
            },
        )

    # ── T-06-01: Intent classification ───────────────────────────

    def _classify_intent(self, reply_text: str, prospect: Prospect) -> str:
        """Classify prospect intent: hot / warm / cold / unsubscribe."""
        if not reply_text:
            # No reply — use signal score as proxy
            score = prospect.icp_score.total_score if prospect.icp_score else 50
            return "hot" if score >= 75 else "warm" if score >= 50 else "cold"

        positive_keywords = ["interested", "yes", "let's", "schedule", "call", "meeting", "tell me more", "sounds good"]
        negative_keywords = ["unsubscribe", "not interested", "remove", "stop", "opt out"]
        neutral_keywords = ["maybe", "not now", "reach out", "later", "future"]

        text_lower = reply_text.lower()

        if any(kw in text_lower for kw in negative_keywords):
            return "cold"
        if any(kw in text_lower for kw in positive_keywords):
            return "hot"
        if any(kw in text_lower for kw in neutral_keywords):
            return "warm"

        # LLM fallback for ambiguous replies
        return self._llm_intent_classify(reply_text)

    def _llm_intent_classify(self, reply_text: str) -> str:
        prompt = f"""
Classify the B2B sales reply intent. Reply with ONE word only: hot, warm, cold, or unsubscribe.

Reply: "{reply_text}"
"""
        try:
            resp = self.llm.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=5,
            )
            result = resp.choices[0].message.content.strip().lower()
            return result if result in ("hot", "warm", "cold", "unsubscribe") else "warm"
        except Exception as exc:
            logger.warning("LLM intent classification failed: %s", exc)
            return "warm"

    # ── T-06-03 + T-06-04: BANT scoring ──────────────────────────

    def _score_bant(
        self, prospect: Prospect, reply_text: str, intent: str
    ) -> QualificationResult:
        """
        Score prospect against BANT (Budget, Authority, Need, Timing).
        Each dimension: 0–25 points. Total: 0–100.
        """
        prompt = f"""
You are a B2B sales qualification expert. Score this prospect on BANT.
Return ONLY valid JSON with keys: budget, authority, need, timing, summary.
Each score is 0–25. Summary is 1–2 sentences.

Prospect:
  Company: {prospect.company.name} ({prospect.company.industry})
  Size: {prospect.company.employee_count} employees
  Funding: {prospect.company.funding_stage}
  Contact: {prospect.contact.title}, seniority={prospect.contact.seniority}
  ICP Score: {prospect.icp_score.total_score if prospect.icp_score else 'unknown'}
  Buying signals: {[s.description for s in prospect.signals[:3]]}
  Intent from reply: {intent}
  Reply text: "{reply_text or 'No reply received'}"
"""
        try:
            resp = self.llm.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content)
            budget    = min(float(data.get("budget", 12)), 25)
            authority = min(float(data.get("authority", 12)), 25)
            need      = min(float(data.get("need", 12)), 25)
            timing    = min(float(data.get("timing", 12)), 25)
        except Exception as exc:
            logger.warning("BANT LLM scoring failed: %s. Using heuristics.", exc)
            budget, authority, need, timing = self._heuristic_bant(prospect, intent)
            data = {}

        total = budget + authority + need + timing
        summary = data.get("summary", f"BANT score {total:.0f}/100. Intent: {intent}.")

        return QualificationResult(
            prospect_id=prospect.id,
            framework=self.framework,
            budget_score=budget,
            authority_score=authority,
            need_score=need,
            timing_score=timing,
            total_score=round(total, 1),
            routing="",  # set by caller
            summary=summary,
        )

    def _heuristic_bant(
        self, prospect: Prospect, intent: str
    ) -> tuple:
        """Rule-based BANT scores when LLM is unavailable."""
        budget = 18 if (prospect.company.funding_stage or "").lower() in ("series b", "series c", "public") else 12
        authority = 22 if prospect.contact.seniority in ("C-Suite", "VP") else 14
        icp = prospect.icp_score.total_score if prospect.icp_score else 50
        need = 20 if icp >= 70 else 12
        timing = 22 if intent == "hot" else 14 if intent == "warm" else 8
        return budget, authority, need, timing

    # ── T-06-05/06: Routing ───────────────────────────────────────

    def _route(self, score: float) -> str:
        if score >= self.HOT_THRESHOLD:
            return "hot"
        elif score >= self.WARM_THRESHOLD:
            return "warm"
        elif score >= 25:
            return "nurture"
        return "disqualify"


# ─────────────────────────────────────────────────────────────────
# Agent 07 — Meeting Scheduler Agent
# ─────────────────────────────────────────────────────────────────

"""
Agent 07 — Meeting Scheduler Agent
=====================================
Autonomously negotiates, books, and confirms meetings between
qualified prospects and the appropriate Account Executive.

Tasks:
  T-07-01  Detect meeting intent from prospect reply using NLP
  T-07-02  Access AE calendar availability in real time
  T-07-03  Propose 2–3 optimal time slots with timezone handling
  T-07-04  Send calendar invite with conference link
  T-07-05  Handle rescheduling, cancellations, and reminders
  T-07-06  Send pre-meeting prep package to AE automatically
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI

from agent_base import AgentBase
from models import (
    AgentResult,
    AgentTask,
    LeadStatus,
    MeetingBooking,
    MeetingSlot,
    Prospect,
)

logger = logging.getLogger("agent.07.meeting_scheduler")


class MeetingSchedulerAgent(AgentBase):

    agent_id = "07"
    agent_name = "Meeting Scheduler Agent"
    confidence_threshold = 0.70

    MEETING_DURATION_MINUTES = 30

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.llm = OpenAI(api_key=(config or {}).get("openai_api_key", ""))
        self.google_calendar_token = (config or {}).get("google_calendar_token", "")
        self.outlook_token = (config or {}).get("outlook_token", "")
        self.calendly_api_key = (config or {}).get("calendly_api_key", "")
        self.zoom_api_key = (config or {}).get("zoom_api_key", "")
        self.ae_email = (config or {}).get("ae_email", "ae@yourdomain.com")
        self.ae_name = (config or {}).get("ae_name", "Account Executive")
        self.ae_calendly_url = (config or {}).get("ae_calendly_url", "")

    def _execute(self, task: AgentTask) -> AgentResult:
        prospect_data = task.payload.get("prospect")
        prospect = Prospect(**prospect_data) if isinstance(prospect_data, dict) else prospect_data
        reply_text: str = task.payload.get("reply_text", "")

        # T-07-01: Confirm meeting intent
        intent_confirmed = self._confirm_meeting_intent(reply_text, prospect)
        if not intent_confirmed:
            return AgentResult(
                task_id=task.task_id, agent_id=self.agent_id,
                success=False, prospect=prospect, confidence=0.90,
                data={"skipped": "No meeting intent detected"},
            )

        # T-07-02: Get available slots
        available_slots = self._get_available_slots()

        # T-07-03: Select best 3 slots
        proposed_slots = available_slots[:3]

        # T-07-04: Send invite (use Calendly if configured, else direct calendar)
        booking = self._book_meeting(prospect, proposed_slots[0])

        if booking.confirmed:
            prospect.status = LeadStatus.MEETING_BOOKED
            prospect.meeting_booked_at = datetime.utcnow()
            prospect.metadata["meeting_booking"] = booking.dict()

            # T-07-05: Send confirmation
            self._send_confirmation(booking, prospect)

            # T-07-06: Send AE prep brief
            self._send_ae_prep_brief(booking, prospect)

        confidence = 0.95 if booking.confirmed else 0.40
        return AgentResult(
            task_id=task.task_id, agent_id=self.agent_id,
            success=booking.confirmed, prospect=prospect, confidence=confidence,
            data={
                "booking_id": booking.booking_id,
                "meeting_time": booking.slot.start_time.isoformat() if booking.confirmed else None,
                "ae": self.ae_name,
            },
        )

    # ── T-07-01: Intent detection ─────────────────────────────────

    def _confirm_meeting_intent(self, reply_text: str, prospect: Prospect) -> bool:
        """Return True if prospect reply or status indicates meeting readiness."""
        if prospect.status == LeadStatus.QUALIFIED:
            return True
        if not reply_text:
            return False
        meeting_keywords = ["schedule", "book", "call", "meeting", "chat", "available", "let's talk", "time"]
        return any(kw in reply_text.lower() for kw in meeting_keywords)

    # ── T-07-02: Calendar availability ───────────────────────────

    def _get_available_slots(self) -> List[MeetingSlot]:
        """
        Fetch AE calendar availability.
        Priority: Calendly → Google Calendar → Outlook → Generated stubs.
        """
        # Calendly (simplest integration)
        if self.calendly_api_key:
            slots = self._get_calendly_slots()
            if slots:
                return slots

        # Google Calendar
        if self.google_calendar_token:
            slots = self._get_google_calendar_slots()
            if slots:
                return slots

        # Stub slots (next 3 business days, 10am–11am UTC)
        return self._generate_stub_slots()

    def _get_calendly_slots(self) -> List[MeetingSlot]:
        if not self.ae_calendly_url:
            return []
        url = "https://api.calendly.com/event_types"
        headers = {"Authorization": f"Bearer {self.calendly_api_key}"}
        try:
            resp = httpx.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            event_types = resp.json().get("collection", [])
            if event_types:
                meeting_link = event_types[0].get("scheduling_url", self.ae_calendly_url)
                # Return one slot pointing to Calendly (prospect self-schedules)
                now = datetime.now(timezone.utc)
                return [MeetingSlot(
                    start_time=now + timedelta(days=1),
                    end_time=now + timedelta(days=1, minutes=self.MEETING_DURATION_MINUTES),
                    ae_name=self.ae_name,
                    calendar_link=meeting_link,
                    meeting_link=meeting_link,
                )]
        except Exception as exc:
            logger.warning("Calendly slots fetch failed: %s", exc)
        return []

    def _get_google_calendar_slots(self) -> List[MeetingSlot]:
        url = "https://www.googleapis.com/calendar/v3/freeBusy"
        headers = {"Authorization": f"Bearer {self.google_calendar_token}"}
        now = datetime.now(timezone.utc)
        body = {
            "timeMin": now.isoformat(),
            "timeMax": (now + timedelta(days=7)).isoformat(),
            "items": [{"id": self.ae_email}],
        }
        try:
            resp = httpx.post(url, json=body, headers=headers, timeout=10)
            resp.raise_for_status()
            busy = resp.json().get("calendars", {}).get(self.ae_email, {}).get("busy", [])
            return self._compute_free_slots(busy, now)
        except Exception as exc:
            logger.warning("Google Calendar freebusy failed: %s", exc)
        return []

    def _compute_free_slots(
        self, busy_periods: List[Dict[str, str]], from_dt: datetime
    ) -> List[MeetingSlot]:
        """Find 30-min free slots on business days between 9am–5pm UTC."""
        slots: List[MeetingSlot] = []
        candidate = from_dt.replace(hour=9, minute=0, second=0, microsecond=0) + timedelta(days=1)

        while len(slots) < 5 and (candidate - from_dt).days < 14:
            if candidate.weekday() < 5:  # Mon–Fri
                slot_end = candidate + timedelta(minutes=self.MEETING_DURATION_MINUTES)
                is_busy = any(
                    datetime.fromisoformat(b["start"]) < slot_end
                    and datetime.fromisoformat(b["end"]) > candidate
                    for b in busy_periods
                )
                if not is_busy:
                    slots.append(MeetingSlot(
                        start_time=candidate,
                        end_time=slot_end,
                        ae_name=self.ae_name,
                    ))
            candidate += timedelta(hours=1)

        return slots

    def _generate_stub_slots(self) -> List[MeetingSlot]:
        now = datetime.now(timezone.utc)
        return [
            MeetingSlot(
                start_time=now + timedelta(days=i),
                end_time=now + timedelta(days=i, minutes=self.MEETING_DURATION_MINUTES),
                ae_name=self.ae_name,
                meeting_link="https://zoom.us/j/STUB",
            )
            for i in range(1, 4)
            if (now + timedelta(days=i)).weekday() < 5
        ]

    # ── T-07-04: Book meeting ─────────────────────────────────────

    def _book_meeting(
        self, prospect: Prospect, slot: MeetingSlot
    ) -> MeetingBooking:
        """Create a Google Calendar event or Zoom meeting and send invites."""
        meeting_link = slot.meeting_link

        # Create Zoom meeting if no link yet
        if not meeting_link and self.zoom_api_key:
            meeting_link = self._create_zoom_meeting(slot)

        booking = MeetingBooking(
            booking_id=str(uuid.uuid4()),
            prospect_id=prospect.id,
            slot=MeetingSlot(
                start_time=slot.start_time,
                end_time=slot.end_time,
                ae_name=self.ae_name,
                meeting_link=meeting_link,
                calendar_link=slot.calendar_link,
            ),
            confirmed=True,  # In production: wait for calendar confirmation event
        )
        booking.confirmation_sent_at = datetime.utcnow()
        return booking

    def _create_zoom_meeting(self, slot: MeetingSlot) -> Optional[str]:
        url = "https://api.zoom.us/v2/users/me/meetings"
        headers = {"Authorization": f"Bearer {self.zoom_api_key}", "Content-Type": "application/json"}
        body = {
            "topic": "Discovery Call",
            "type": 2,  # Scheduled meeting
            "start_time": slot.start_time.isoformat(),
            "duration": self.MEETING_DURATION_MINUTES,
            "settings": {"join_before_host": False, "waiting_room": True},
        }
        try:
            resp = httpx.post(url, json=body, headers=headers, timeout=10)
            resp.raise_for_status()
            return resp.json().get("join_url")
        except Exception as exc:
            logger.warning("Zoom meeting creation failed: %s", exc)
            return None

    # ── T-07-05: Confirmation ─────────────────────────────────────

    def _send_confirmation(self, booking: MeetingBooking, prospect: Prospect) -> None:
        """Log confirmation message (actual send via OutreachSequenceAgent in prod)."""
        logger.info(
            "Meeting confirmation queued for %s — %s at %s (Link: %s)",
            prospect.contact.email,
            booking.slot.ae_name,
            booking.slot.start_time.strftime("%b %d %H:%M UTC"),
            booking.slot.meeting_link,
        )

    # ── T-07-06: AE prep brief ────────────────────────────────────

    def _send_ae_prep_brief(self, booking: MeetingBooking, prospect: Prospect) -> None:
        """
        Generate and send pre-meeting brief to AE.
        Includes company snapshot, signals, qualification score, and suggested talk track.
        """
        if not self.llm:
            return

        qual = prospect.metadata.get("qualification", {})
        prompt = f"""
Generate a concise pre-meeting brief for an Account Executive (max 200 words).

Prospect: {prospect.contact.first_name} {prospect.contact.last_name}, {prospect.contact.title}
Company: {prospect.company.name} ({prospect.company.industry})
  Employees: {prospect.company.employee_count}
  Tech Stack: {', '.join(prospect.company.tech_stack[:5])}
  Funding: {prospect.company.funding_stage}
Qualification Score: {qual.get('total_score', 'N/A')}/100
Key Signals: {[s.description for s in prospect.signals[:2]]}
BANT Summary: {qual.get('summary', 'N/A')}
Meeting time: {booking.slot.start_time.strftime("%b %d, %Y at %H:%M UTC")}

Include: 1 key talking point, 1 recommended question, 1 risk to watch.
"""
        try:
            resp = self.llm.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=250,
            )
            brief = resp.choices[0].message.content.strip()
            prospect.metadata["ae_prep_brief"] = brief
            logger.info("AE prep brief generated for prospect %s", prospect.id)
        except Exception as exc:
            logger.warning("AE prep brief generation failed: %s", exc)


# ─────────────────────────────────────────────────────────────────
# Agent 08 — CRM Sync & Reporting Agent
# ─────────────────────────────────────────────────────────────────

"""
Agent 08 — CRM Sync & Reporting Agent
========================================
Maintains a single source of truth by syncing all agent actions to
CRM and generating pipeline performance intelligence.

Tasks:
  T-08-01  Write every touchpoint, reply, score to CRM in real time
  T-08-02  Update contact and company records with enriched data
  T-08-03  Generate daily/weekly pipeline and velocity reports
  T-08-04  Flag data quality issues and trigger cleanup workflows
  T-08-05  Build attribution models: agent contribution to pipeline
  T-08-06  Feed performance data back to Orchestrator for learning
"""

import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI

from agent_base import AgentBase
from models import (
    AgentResult,
    AgentTask,
    CRMRecord,
    LeadStatus,
    Prospect,
)

logger = logging.getLogger("agent.08.crm_sync")


class CRMSyncAgent(AgentBase):

    agent_id = "08"
    agent_name = "CRM Sync & Reporting Agent"
    confidence_threshold = 0.80

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.llm = OpenAI(api_key=(config or {}).get("openai_api_key", ""))
        self.crm_platform = (config or {}).get("crm_platform", "hubspot")
        self.hubspot_api_key = (config or {}).get("hubspot_api_key", "")
        self.salesforce_token = (config or {}).get("salesforce_token", "")
        self.salesforce_instance_url = (config or {}).get("salesforce_instance_url", "")

    def _execute(self, task: AgentTask) -> AgentResult:
        prospect_data = task.payload.get("prospect")
        prospect = Prospect(**prospect_data) if isinstance(prospect_data, dict) else prospect_data
        batch: List[Prospect] = task.payload.get("batch", [])
        if not batch:
            batch = [prospect]

        crm_records: List[CRMRecord] = []
        errors: List[str] = []

        for p in batch:
            # T-08-01 + T-08-02: Upsert contact and company
            record = self._upsert_to_crm(p)
            if record:
                p.crm_record_id = record.crm_id
                p.status = LeadStatus.SYNCED_TO_CRM
                crm_records.append(record)
            else:
                errors.append(p.id)

        # T-08-04: Flag data quality issues
        quality_issues = self._check_data_quality(batch)

        # T-08-05: Attribution snapshot
        attribution = self._compute_attribution(batch)

        # T-08-03: Build summary report
        report = self._generate_report(batch, crm_records, attribution)

        success = len(errors) == 0
        return AgentResult(
            task_id=task.task_id, agent_id=self.agent_id,
            success=success, confidence=0.90 if success else 0.50,
            data={
                "synced": len(crm_records),
                "errors": errors,
                "quality_issues": quality_issues,
                "attribution": attribution,
                "report": report,
            },
        )

    # ── T-08-01 + T-08-02: CRM upsert ────────────────────────────

    def _upsert_to_crm(self, prospect: Prospect) -> Optional[CRMRecord]:
        """Route to the configured CRM platform."""
        if self.crm_platform == "hubspot" and self.hubspot_api_key:
            return self._hubspot_upsert(prospect)
        elif self.crm_platform == "salesforce" and self.salesforce_token:
            return self._salesforce_upsert(prospect)
        else:
            return self._dry_run_upsert(prospect)

    def _hubspot_upsert(self, prospect: Prospect) -> Optional[CRMRecord]:
        """Upsert a HubSpot contact via HubSpot CRM API v3."""
        url = "https://api.hubapi.com/crm/v3/objects/contacts"
        headers = {
            "Authorization": f"Bearer {self.hubspot_api_key}",
            "Content-Type": "application/json",
        }
        properties = {
            "firstname": prospect.contact.first_name,
            "lastname": prospect.contact.last_name,
            "email": prospect.contact.email or "",
            "phone": prospect.contact.phone or "",
            "jobtitle": prospect.contact.title,
            "company": prospect.company.name,
            "website": prospect.company.domain,
            "industry": prospect.company.industry,
            "numberofemployees": str(prospect.company.employee_count or ""),
            "hs_lead_status": prospect.status.value,
            "icp_score__c": str(prospect.icp_score.total_score if prospect.icp_score else ""),
            "qualification_score__c": str(prospect.qualification_score or ""),
        }
        # Check if contact exists first
        search_url = "https://api.hubapi.com/crm/v3/objects/contacts/search"
        search_body = {"filterGroups": [{"filters": [{"propertyName": "email", "operator": "EQ", "value": prospect.contact.email or ""}]}], "limit": 1}
        try:
            search_resp = httpx.post(search_url, json=search_body, headers=headers, timeout=10)
            results = search_resp.json().get("results", [])
            if results:
                contact_id = results[0]["id"]
                # Update existing
                patch_url = f"{url}/{contact_id}"
                httpx.patch(patch_url, json={"properties": properties}, headers=headers, timeout=10)
            else:
                # Create new
                create_resp = httpx.post(url, json={"properties": properties}, headers=headers, timeout=10)
                create_resp.raise_for_status()
                contact_id = create_resp.json()["id"]

            return CRMRecord(
                crm_id=contact_id,
                prospect_id=prospect.id,
                crm_platform="hubspot",
                contact_id=contact_id,
            )
        except Exception as exc:
            logger.error("HubSpot upsert failed for %s: %s", prospect.id, exc)
            return None

    def _salesforce_upsert(self, prospect: Prospect) -> Optional[CRMRecord]:
        """Upsert a Salesforce Lead via REST API."""
        url = f"{self.salesforce_instance_url}/services/data/v57.0/sobjects/Lead"
        headers = {
            "Authorization": f"Bearer {self.salesforce_token}",
            "Content-Type": "application/json",
        }
        payload = {
            "FirstName": prospect.contact.first_name,
            "LastName": prospect.contact.last_name or "Unknown",
            "Email": prospect.contact.email or "",
            "Phone": prospect.contact.phone or "",
            "Title": prospect.contact.title,
            "Company": prospect.company.name,
            "Industry": prospect.company.industry,
            "NumberOfEmployees": prospect.company.employee_count,
            "LeadSource": "AI Agent",
            "Status": "Working - Contacted",
            "ICP_Score__c": prospect.icp_score.total_score if prospect.icp_score else None,
            "Qualification_Score__c": prospect.qualification_score,
        }
        try:
            resp = httpx.post(url, json=payload, headers=headers, timeout=10)
            resp.raise_for_status()
            sf_id = resp.json().get("id", str(uuid.uuid4()))
            return CRMRecord(
                crm_id=sf_id,
                prospect_id=prospect.id,
                crm_platform="salesforce",
                contact_id=sf_id,
            )
        except Exception as exc:
            logger.error("Salesforce upsert failed for %s: %s", prospect.id, exc)
            return None

    def _dry_run_upsert(self, prospect: Prospect) -> CRMRecord:
        """Log-only upsert when no CRM is configured."""
        fake_id = f"DRY-{str(uuid.uuid4())[:8]}"
        logger.info("[DRY RUN] CRM upsert for %s — %s @ %s", fake_id, prospect.contact.email, prospect.company.name)
        return CRMRecord(
            crm_id=fake_id,
            prospect_id=prospect.id,
            crm_platform="dry_run",
        )

    # ── T-08-04: Data quality checks ──────────────────────────────

    def _check_data_quality(self, prospects: List[Prospect]) -> List[Dict[str, str]]:
        issues: List[Dict[str, str]] = []
        for p in prospects:
            if not p.contact.email:
                issues.append({"prospect_id": p.id, "issue": "missing_email"})
            if not p.company.employee_count:
                issues.append({"prospect_id": p.id, "issue": "missing_employee_count"})
            if not p.icp_score:
                issues.append({"prospect_id": p.id, "issue": "missing_icp_score"})
        return issues

    # ── T-08-05: Attribution ──────────────────────────────────────

    def _compute_attribution(self, prospects: List[Prospect]) -> Dict[str, Any]:
        return {
            "total_prospects": len(prospects),
            "meetings_booked": sum(1 for p in prospects if p.status == LeadStatus.MEETING_BOOKED),
            "qualified": sum(1 for p in prospects if p.status == LeadStatus.QUALIFIED),
            "disqualified": sum(1 for p in prospects if p.status == LeadStatus.DISQUALIFIED),
            "avg_icp_score": round(
                sum(p.icp_score.total_score for p in prospects if p.icp_score)
                / max(1, sum(1 for p in prospects if p.icp_score)), 1
            ),
            "signal_coverage_pct": round(
                100 * sum(1 for p in prospects if p.signals) / max(1, len(prospects)), 1
            ),
        }

    # ── T-08-03: Report generation ────────────────────────────────

    def _generate_report(
        self,
        prospects: List[Prospect],
        records: List[CRMRecord],
        attribution: Dict[str, Any],
    ) -> str:
        return (
            f"Pipeline Report — {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}\n"
            f"Prospects processed : {attribution['total_prospects']}\n"
            f"CRM records synced  : {len(records)}\n"
            f"Meetings booked     : {attribution['meetings_booked']}\n"
            f"Qualified leads     : {attribution['qualified']}\n"
            f"Avg ICP score       : {attribution['avg_icp_score']}/100\n"
            f"Signal coverage     : {attribution['signal_coverage_pct']}%\n"
        )


# ─────────────────────────────────────────────────────────────────
# Agent 09 — Human-in-Loop & Guardrails Agent
# ─────────────────────────────────────────────────────────────────

"""
Agent 09 — Human-in-Loop & Guardrails Agent
============================================
Ensures responsible AI operations by flagging edge cases,
managing human approvals, and enforcing compliance rules.

Tasks:
  T-09-01  Intercept high-risk or uncertain agent decisions for review
  T-09-02  Apply content safety checks to all outgoing messages
  T-09-03  Enforce opt-out, GDPR, and CAN-SPAM compliance
  T-09-04  Escalate to human SDR/manager when confidence is low
  T-09-05  Audit log all agent decisions with full traceability
  T-09-06  Continuous performance monitoring and drift detection
"""

import logging
import uuid
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from openai import OpenAI

from agent_base import AgentBase
from models import (
    AgentResult,
    AgentTask,
    EscalationReason,
    EscalationTicket,
    Prospect,
)

logger = logging.getLogger("agent.09.guardrails")


class HumanInLoopGuardrailsAgent(AgentBase):

    agent_id = "09"
    agent_name = "Human-in-Loop & Guardrails Agent"
    confidence_threshold = 0.50   # deliberately low — this agent decides to escalate

    # Keywords that trigger compliance block
    BLOCKED_CONTENT_PATTERNS = [
        "click here to unsubscribe",
        "you have been selected",
        "limited time offer",
        "act now",
        "guaranteed",
        "100% free",
    ]

    GDPR_SENSITIVE_REGIONS = {"EU", "EEA", "UK", "Germany", "France", "Netherlands"}

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.llm = OpenAI(api_key=(config or {}).get("openai_api_key", ""))
        self.opt_out_list: set = set((config or {}).get("opt_out_emails", []))
        self.audit_log: List[Dict[str, Any]] = []
        self.slack_webhook = (config or {}).get("slack_webhook", "")
        self.notification_email = (config or {}).get("notification_email", "")

    def _execute(self, task: AgentTask) -> AgentResult:
        escalated_result_data = task.payload.get("escalated_result", {})
        prospect_data = task.payload.get("prospect")
        reason = task.payload.get("reason", EscalationReason.LOW_CONFIDENCE)

        prospect = Prospect(**prospect_data) if isinstance(prospect_data, dict) else prospect_data

        # T-09-01: Assess risk level
        risk_assessment = self._assess_risk(escalated_result_data, prospect, reason)

        # T-09-02: Content safety check on outgoing messages
        content_violations = self._check_content_safety(prospect)

        # T-09-03: GDPR / compliance check
        compliance_issues = self._check_compliance(prospect)

        # T-09-05: Audit log
        audit_entry = self._write_audit_log(task, prospect, risk_assessment, content_violations, compliance_issues)

        # T-09-04: Create escalation ticket if needed
        ticket: Optional[EscalationTicket] = None
        requires_human = (
            risk_assessment["risk_level"] in ("high", "critical")
            or bool(content_violations)
            or bool(compliance_issues)
        )

        if requires_human:
            ticket = self._create_escalation_ticket(
                prospect, reason, risk_assessment, content_violations, compliance_issues
            )
            self._notify_human(ticket)

        # T-09-06: Drift detection (simplified — production uses ML monitoring)
        drift_flags = self._check_for_drift(escalated_result_data)

        return AgentResult(
            task_id=task.task_id, agent_id=self.agent_id,
            success=True, prospect=prospect,
            confidence=0.95,
            requires_human_review=requires_human,
            data={
                "risk_level": risk_assessment["risk_level"],
                "content_violations": content_violations,
                "compliance_issues": compliance_issues,
                "escalation_ticket_id": ticket.ticket_id if ticket else None,
                "audit_id": audit_entry["audit_id"],
                "drift_flags": drift_flags,
            },
        )

    # ── T-09-01: Risk assessment ──────────────────────────────────

    def _assess_risk(
        self,
        agent_result: Dict[str, Any],
        prospect: Prospect,
        reason: str,
    ) -> Dict[str, Any]:
        """Determine risk level based on confidence, deal size, and escalation reason."""
        confidence = agent_result.get("confidence", 1.0)
        qual_score = prospect.qualification_score or 0

        # Risk mapping
        if reason == EscalationReason.HIGH_VALUE_DEAL or qual_score >= 85:
            risk_level = "high"
        elif confidence < 0.40:
            risk_level = "critical"
        elif confidence < 0.65 or reason == EscalationReason.CONTENT_SAFETY:
            risk_level = "high"
        elif confidence < 0.80:
            risk_level = "medium"
        else:
            risk_level = "low"

        return {
            "risk_level": risk_level,
            "confidence": confidence,
            "reason": reason,
            "qual_score": qual_score,
        }

    # ── T-09-02: Content safety ───────────────────────────────────

    def _check_content_safety(self, prospect: Prospect) -> List[str]:
        """Check all personalized messages for policy violations."""
        violations: List[str] = []

        for channel, message in prospect.personalized_messages.items():
            message_lower = message.lower()

            # Rule-based patterns
            for pattern in self.BLOCKED_CONTENT_PATTERNS:
                if pattern in message_lower:
                    violations.append(f"{channel}: blocked pattern '{pattern}'")

            # LLM content moderation
            if self.llm:
                llm_flags = self._llm_content_check(message, channel)
                violations.extend(llm_flags)

        return violations

    def _llm_content_check(self, message: str, channel: str) -> List[str]:
        """Use OpenAI Moderation API to check for policy violations."""
        try:
            import httpx as _httpx
            resp = _httpx.post(
                "https://api.openai.com/v1/moderations",
                headers={"Authorization": f"Bearer {self.llm.api_key}"},
                json={"input": message},
                timeout=10,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [{}])[0]
            if results.get("flagged"):
                flagged_cats = [k for k, v in results.get("categories", {}).items() if v]
                return [f"{channel}: moderation flag — {', '.join(flagged_cats)}"]
        except Exception as exc:
            logger.warning("OpenAI moderation check failed: %s", exc)
        return []

    # ── T-09-03: Compliance checks ────────────────────────────────

    def _check_compliance(self, prospect: Prospect) -> List[str]:
        """Check GDPR, CAN-SPAM, and opt-out compliance."""
        issues: List[str] = []

        # Opt-out list check
        if prospect.contact.email and prospect.contact.email.lower() in self.opt_out_list:
            issues.append(f"OPT-OUT: {prospect.contact.email} is on the opt-out list — BLOCK")

        # GDPR: require explicit basis for EU/UK contacts
        location = (prospect.company.hq_location or "").upper()
        if any(region in location for region in self.GDPR_SENSITIVE_REGIONS):
            if not prospect.metadata.get("gdpr_consent_basis"):
                issues.append("GDPR: EU/UK prospect without documented processing basis")

        # CAN-SPAM: must have physical address in email footer
        for channel, message in prospect.personalized_messages.items():
            if channel == "email" and "unsubscribe" not in message.lower():
                issues.append("CAN-SPAM: email missing unsubscribe mechanism")

        return issues

    # ── T-09-04: Escalation ticket ────────────────────────────────

    def _create_escalation_ticket(
        self,
        prospect: Prospect,
        reason: str,
        risk: Dict[str, Any],
        content_violations: List[str],
        compliance_issues: List[str],
    ) -> EscalationTicket:
        context_parts = [f"Risk level: {risk['risk_level']}"]
        if content_violations:
            context_parts.append(f"Content violations: {'; '.join(content_violations)}")
        if compliance_issues:
            context_parts.append(f"Compliance issues: {'; '.join(compliance_issues)}")

        action = (
            "BLOCK outreach immediately — compliance violation detected"
            if compliance_issues
            else "Review and approve/reject agent decision before proceeding"
        )

        return EscalationTicket(
            ticket_id=str(uuid.uuid4()),
            agent_id=self.agent_id,
            prospect_id=prospect.id,
            reason=EscalationReason(reason) if isinstance(reason, str) and reason in EscalationReason._value2member_map_ else EscalationReason.LOW_CONFIDENCE,
            context=" | ".join(context_parts),
            suggested_action=action,
        )

    # ── T-09-04: Human notification ──────────────────────────────

    def _notify_human(self, ticket: EscalationTicket) -> None:
        """Send Slack notification or email for human review."""
        message = (
            f":warning: *Escalation Ticket* `{ticket.ticket_id}`\n"
            f"*Reason:* {ticket.reason}\n"
            f"*Context:* {ticket.context}\n"
            f"*Action required:* {ticket.suggested_action}"
        )
        if self.slack_webhook:
            try:
                import httpx as _httpx
                _httpx.post(self.slack_webhook, json={"text": message}, timeout=10)
                logger.info("Slack notification sent for ticket %s", ticket.ticket_id)
            except Exception as exc:
                logger.warning("Slack notification failed: %s", exc)
        else:
            logger.warning("ESCALATION TICKET: %s — %s", ticket.ticket_id, ticket.context)

    # ── T-09-05: Audit log ────────────────────────────────────────

    def _write_audit_log(
        self,
        task: AgentTask,
        prospect: Prospect,
        risk: Dict[str, Any],
        violations: List[str],
        compliance: List[str],
    ) -> Dict[str, Any]:
        """Write immutable audit entry to in-memory log (production: write to DB/S3)."""
        entry = {
            "audit_id": str(uuid.uuid4()),
            "timestamp": datetime.utcnow().isoformat(),
            "task_id": task.task_id,
            "prospect_id": prospect.id,
            "prospect_email": prospect.contact.email,
            "risk_level": risk["risk_level"],
            "violations": violations,
            "compliance_issues": compliance,
            "agent_id": self.agent_id,
        }
        self.audit_log.append(entry)
        logger.info("Audit entry written: %s", entry["audit_id"])
        return entry

    # ── T-09-06: Drift detection ──────────────────────────────────

    def _check_for_drift(self, agent_result: Dict[str, Any]) -> List[str]:
        """
        Detect if agent output shows signs of model drift or regression.
        In production this compares against baseline metrics in a vector DB.
        """
        flags: List[str] = []
        confidence = agent_result.get("confidence", 1.0)

        if confidence < 0.30:
            flags.append(f"confidence_collapse: {confidence:.2f} (threshold 0.30)")

        # Check for empty outputs (hallucination indicator)
        data = agent_result.get("data", {})
        if not data:
            flags.append("empty_output: agent returned no data payload")

        return flags

    def get_audit_trail(self, prospect_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return full or filtered audit log."""
        if prospect_id:
            return [e for e in self.audit_log if e["prospect_id"] == prospect_id]
        return list(self.audit_log)
