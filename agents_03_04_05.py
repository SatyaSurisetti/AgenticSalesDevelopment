"""
Agent 03 — Signal Detection Agent
===================================
Continuously monitors buying signals to identify prospects showing intent
and triggers timely outreach windows.

Tasks:
  T-03-01  Monitor job postings for technology and growth signals
  T-03-02  Track executive hires, promotions, and departures
  T-03-03  Detect funding rounds, M&A events, and expansions
  T-03-04  Identify social engagement signals (posts, comments, likes)
  T-03-05  Aggregate G2/Capterra review activity
  T-03-06  Score and rank signal strength — alert Orchestrator
"""

from __future__ import annotations
import logging
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI

from agent_base import AgentBase
from models import (
    AgentResult,
    AgentTask,
    BuyingSignal,
    LeadStatus,
    Prospect,
    SignalType,
)

logger = logging.getLogger("agent.03.signal_detection")


class SignalDetectionAgent(AgentBase):

    agent_id = "03"
    agent_name = "Signal Detection Agent"
    confidence_threshold = 0.60

    # Minimum total signal score before prospect is considered intent-ready
    INTENT_THRESHOLD = 0.35

    SIGNAL_WEIGHTS = {
        SignalType.FUNDING:           0.90,
        SignalType.EXEC_CHANGE:       0.75,
        SignalType.HIRING:            0.65,
        SignalType.TECH_ADOPTION:     0.70,
        SignalType.SOCIAL_ENGAGEMENT: 0.45,
        SignalType.REVIEW_ACTIVITY:   0.50,
        SignalType.NEWS_MENTION:      0.40,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.llm = OpenAI(api_key=(config or {}).get("openai_api_key", ""))
        self.newsapi_key = (config or {}).get("newsapi_key", "")
        self.linkedin_api_key = (config or {}).get("linkedin_api_key", "")
        self.crunchbase_api_key = (config or {}).get("crunchbase_api_key", "")

    def _execute(self, task: AgentTask) -> AgentResult:
        prospect_data = task.payload.get("prospect")
        prospect = Prospect(**prospect_data) if isinstance(prospect_data, dict) else prospect_data

        signals: List[BuyingSignal] = []

        # T-03-01: Job postings
        signals += self._detect_job_signals(prospect)
        # T-03-02: Exec changes
        signals += self._detect_exec_changes(prospect)
        # T-03-03: Funding / M&A
        signals += self._detect_funding_signals(prospect)
        # T-03-04: Social engagement
        signals += self._detect_social_signals(prospect)
        # T-03-05: Review activity
        signals += self._detect_review_signals(prospect)

        # Deduplicate and attach
        prospect.signals = signals
        prospect.status = LeadStatus.SIGNAL_SCORED

        # T-03-06: Composite intent score
        intent_score = self._compute_intent_score(signals)
        if prospect.icp_score:
            prospect.icp_score.intent_score = intent_score * 100
            prospect.icp_score.total_score = min(
                prospect.icp_score.firmographic_score * 0.40
                + prospect.icp_score.technographic_score * 0.35
                + intent_score * 100 * 0.25,
                100,
            )

        confidence = 0.85 if signals else 0.50
        return AgentResult(
            task_id=task.task_id, agent_id=self.agent_id,
            success=True, prospect=prospect, confidence=confidence,
            data={"signal_count": len(signals), "intent_score": round(intent_score, 3)},
        )

    # ── T-03-01: Job postings ─────────────────────────────────────

    def _detect_job_signals(self, prospect: Prospect) -> List[BuyingSignal]:
        """
        Scrape job postings via LinkedIn Jobs API or Indeed RSS.
        Look for roles that indicate digital transformation investment.
        """
        GROWTH_TITLES = [
            "Head of Digital Transformation", "VP of Automation",
            "Chief AI Officer", "Data Engineering Manager",
            "Enterprise Architect", "Director of Operations Technology",
        ]
        signals: List[BuyingSignal] = []

        # LinkedIn Jobs API
        if self.linkedin_api_key:
            try:
                url = "https://api.linkedin.com/v2/jobSearch"
                headers = {"Authorization": f"Bearer {self.linkedin_api_key}"}
                params = {"keywords": prospect.company.name, "count": 10}
                resp = httpx.get(url, headers=headers, params=params, timeout=10)
                jobs = resp.json().get("elements", [])
                for job in jobs:
                    title = job.get("title", "")
                    if any(gt.lower() in title.lower() for gt in GROWTH_TITLES):
                        signals.append(BuyingSignal(
                            signal_type=SignalType.HIRING,
                            description=f"Active hiring: {title}",
                            strength_score=self.SIGNAL_WEIGHTS[SignalType.HIRING],
                        ))
            except Exception as exc:
                logger.warning("LinkedIn jobs signal failed: %s", exc)

        # LLM-based inference from metadata
        if not signals and prospect.metadata.get("recent_news"):
            hiring_news = [
                n for n in prospect.metadata["recent_news"]
                if any(kw in n.get("title", "").lower() for kw in ["hire", "appoint", "expand", "invest"])
            ]
            for item in hiring_news[:2]:
                signals.append(BuyingSignal(
                    signal_type=SignalType.HIRING,
                    description=f"News signal: {item.get('title', '')}",
                    source_url=item.get("url"),
                    strength_score=0.50,
                ))

        return signals

    # ── T-03-02: Exec changes ─────────────────────────────────────

    def _detect_exec_changes(self, prospect: Prospect) -> List[BuyingSignal]:
        """Detect new C-suite or VP-level hires via Apollo or news."""
        signals: List[BuyingSignal] = []
        news = prospect.metadata.get("recent_news", [])
        exec_keywords = ["new cto", "new coo", "appoints vp", "names chief", "joins as", "promoted to"]

        for item in news:
            title_lower = item.get("title", "").lower()
            if any(kw in title_lower for kw in exec_keywords):
                signals.append(BuyingSignal(
                    signal_type=SignalType.EXEC_CHANGE,
                    description=f"Executive change detected: {item['title']}",
                    source_url=item.get("url"),
                    strength_score=self.SIGNAL_WEIGHTS[SignalType.EXEC_CHANGE],
                ))
        return signals[:2]   # cap at 2

    # ── T-03-03: Funding signals ──────────────────────────────────

    def _detect_funding_signals(self, prospect: Prospect) -> List[BuyingSignal]:
        """Check Crunchbase for recent funding events within 90 days."""
        signals: List[BuyingSignal] = []
        cutoff = datetime.utcnow() - timedelta(days=90)

        if self.crunchbase_api_key:
            url = "https://api.crunchbase.com/api/v4/searches/funding_rounds"
            headers = {"X-cb-user-key": self.crunchbase_api_key}
            body = {
                "field_ids": ["identifier", "announced_on", "investment_type", "money_raised"],
                "query": [
                    {"field_id": "funded_organization_identifier", "operator_id": "contains", "values": [prospect.company.name]}
                ],
                "limit": 3,
            }
            try:
                resp = httpx.post(url, json=body, headers=headers, timeout=10)
                entities = resp.json().get("entities", [])
                for entity in entities:
                    props = entity.get("properties", {})
                    announced = props.get("announced_on", "")
                    if announced:
                        try:
                            ann_dt = datetime.fromisoformat(announced)
                            if ann_dt >= cutoff:
                                amount = props.get("money_raised", {}).get("value_usd", 0)
                                signals.append(BuyingSignal(
                                    signal_type=SignalType.FUNDING,
                                    description=f"Recent funding: {props.get('investment_type', 'round')} — ${amount:,}",
                                    strength_score=self.SIGNAL_WEIGHTS[SignalType.FUNDING],
                                    detected_at=ann_dt,
                                ))
                        except ValueError:
                            pass
            except Exception as exc:
                logger.warning("Crunchbase funding signal failed: %s", exc)

        # Fallback: check news metadata
        if not signals:
            for item in prospect.metadata.get("recent_news", []):
                if any(kw in item.get("title", "").lower() for kw in ["raises", "funding", "series", "million", "investment"]):
                    signals.append(BuyingSignal(
                        signal_type=SignalType.FUNDING,
                        description=f"Possible funding news: {item['title']}",
                        source_url=item.get("url"),
                        strength_score=0.65,
                    ))
                    break

        return signals[:1]

    # ── T-03-04: Social signals ───────────────────────────────────

    def _detect_social_signals(self, prospect: Prospect) -> List[BuyingSignal]:
        """Detect LinkedIn engagement on transformation/AI content."""
        signals: List[BuyingSignal] = []
        # Without direct LinkedIn personal API, infer from news metadata
        for item in prospect.metadata.get("recent_news", []):
            if any(kw in item.get("title", "").lower() for kw in ["ai", "automation", "digital", "transform"]):
                signals.append(BuyingSignal(
                    signal_type=SignalType.SOCIAL_ENGAGEMENT,
                    description=f"Company active on AI/automation topic: {item['title']}",
                    source_url=item.get("url"),
                    strength_score=self.SIGNAL_WEIGHTS[SignalType.SOCIAL_ENGAGEMENT],
                ))
        return signals[:1]

    # ── T-03-05: Review signals ───────────────────────────────────

    def _detect_review_signals(self, prospect: Prospect) -> List[BuyingSignal]:
        """
        G2 / Capterra review activity indicates active vendor evaluation.
        Uses G2 public API when available.
        """
        signals: List[BuyingSignal] = []
        g2_api_key = (self.config or {}).get("g2_api_key", "")
        if not g2_api_key:
            return signals

        try:
            url = "https://data.g2.com/api/v1/products"
            headers = {"Authorization": f"Token token={g2_api_key}"}
            params = {"filter[company_name]": prospect.company.name}
            resp = httpx.get(url, headers=headers, params=params, timeout=10)
            products = resp.json().get("data", [])
            if products:
                signals.append(BuyingSignal(
                    signal_type=SignalType.REVIEW_ACTIVITY,
                    description=f"Company has {len(products)} product listings on G2 — actively evaluated",
                    strength_score=self.SIGNAL_WEIGHTS[SignalType.REVIEW_ACTIVITY],
                ))
        except Exception as exc:
            logger.warning("G2 review signal failed: %s", exc)

        return signals

    # ── T-03-06: Intent scoring ───────────────────────────────────

    def _compute_intent_score(self, signals: List[BuyingSignal]) -> float:
        """Aggregate weighted signal strengths into a 0–1 intent score."""
        if not signals:
            return 0.0
        total = sum(s.strength_score for s in signals)
        # Normalise: assume 3 strong signals (3 * 0.9) = perfect
        normalised = min(total / 2.7, 1.0)
        return round(normalised, 3)


# ─────────────────────────────────────────────────────────────────
# Agent 04 — Personalization Agent
# ─────────────────────────────────────────────────────────────────

"""
Agent 04 — Personalization Agent
==================================
Crafts hyper-personalized, contextually relevant outreach messages
tailored to each prospect's unique context, role, and buying signals.

Tasks:
  T-04-01  Analyze prospect's digital footprint, posts, and content
  T-04-02  Identify trigger events to anchor messaging
  T-04-03  Generate role-specific value propositions per persona
  T-04-04  Personalize subject lines using behavioral/firmographic data
  T-04-05  Adapt tone and format by seniority and channel
  T-04-06  A/B variant generation per message for testing
"""

import logging
import json
from typing import Any, Dict, List, Optional

from openai import OpenAI

from agent_base import AgentBase
from models import (
    AgentResult,
    AgentTask,
    ChannelType,
    LeadStatus,
    Prospect,
    SignalType,
)

logger = logging.getLogger("agent.04.personalization")


class PersonalizationAgent(AgentBase):

    agent_id = "04"
    agent_name = "Personalization Agent"
    confidence_threshold = 0.72

    SENIORITY_TONE = {
        "C-Suite": "strategic, board-level, concise, outcome-focused",
        "VP":      "operational, business-outcome-oriented, peer-to-peer",
        "Director":"tactical, team-impact focused, specific to their function",
        "Manager": "practical, implementation-level, tool and process specific",
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.llm = OpenAI(api_key=(config or {}).get("openai_api_key", ""))

    def _execute(self, task: AgentTask) -> AgentResult:
        prospect_data = task.payload.get("prospect")
        prospect = Prospect(**prospect_data) if isinstance(prospect_data, dict) else prospect_data

        # T-04-01: Build context snapshot
        context = self._build_context_snapshot(prospect)

        # T-04-02: Identify best trigger
        trigger = self._identify_trigger(prospect)

        # T-04-03 + T-04-04 + T-04-05: Generate messages per channel
        messages: Dict[str, str] = {}
        variants: Dict[str, List[str]] = {}

        for channel in [ChannelType.EMAIL, ChannelType.LINKEDIN]:
            # T-04-06: Generate 2 A/B variants
            variant_a = self._generate_message(prospect, context, trigger, channel, variant="A")
            variant_b = self._generate_message(prospect, context, trigger, channel, variant="B")
            messages[channel.value] = variant_a  # default to variant A
            variants[channel.value] = [variant_a, variant_b]

        prospect.personalized_messages = messages
        prospect.status = LeadStatus.OUTREACH_READY
        prospect.metadata["message_variants"] = variants
        prospect.metadata["personalization_trigger"] = trigger

        confidence = 0.90 if trigger else 0.70
        return AgentResult(
            task_id=task.task_id, agent_id=self.agent_id,
            success=True, prospect=prospect, confidence=confidence,
            data={"trigger": trigger, "channels_populated": list(messages.keys())},
        )

    # ── T-04-01: Context snapshot ─────────────────────────────────

    def _build_context_snapshot(self, prospect: Prospect) -> str:
        """Consolidate all enrichment data into a text summary for the LLM."""
        news_headlines = "; ".join(
            n.get("title", "") for n in prospect.metadata.get("recent_news", [])[:3]
        )
        signals_desc = "; ".join(s.description for s in prospect.signals[:3])
        tech = ", ".join(prospect.company.tech_stack[:6]) or "unknown"

        return (
            f"Company: {prospect.company.name} ({prospect.company.industry}), "
            f"{prospect.company.employee_count or 'unknown'} employees, "
            f"{prospect.company.hq_location or 'unknown location'}. "
            f"Tech stack: {tech}. "
            f"Recent news: {news_headlines or 'none'}. "
            f"Buying signals: {signals_desc or 'none detected'}. "
            f"ICP score: {prospect.icp_score.total_score if prospect.icp_score else 'n/a'}."
        )

    # ── T-04-02: Trigger identification ──────────────────────────

    def _identify_trigger(self, prospect: Prospect) -> str:
        """Pick the single strongest trigger to anchor outreach messaging."""
        if not prospect.signals:
            return ""

        best_signal = max(prospect.signals, key=lambda s: s.strength_score)

        trigger_map = {
            SignalType.FUNDING:           "recent funding round",
            SignalType.EXEC_CHANGE:       "recent leadership change",
            SignalType.HIRING:            "active hiring for transformation roles",
            SignalType.TECH_ADOPTION:     "recent technology adoption",
            SignalType.SOCIAL_ENGAGEMENT: "activity on digital transformation content",
            SignalType.REVIEW_ACTIVITY:   "active vendor evaluation on G2",
            SignalType.NEWS_MENTION:      "recent company news",
        }
        return trigger_map.get(best_signal.signal_type, best_signal.description)

    # ── T-04-03/04/05/06: Message generation ─────────────────────

    def _generate_message(
        self,
        prospect: Prospect,
        context: str,
        trigger: str,
        channel: ChannelType,
        variant: str = "A",
    ) -> str:
        """Use LLM to generate a channel-specific personalized message."""
        tone = self.SENIORITY_TONE.get(prospect.contact.seniority, "professional and direct")
        name = f"{prospect.contact.first_name} {prospect.contact.last_name}".strip()
        company = prospect.company.name

        if channel == ChannelType.EMAIL:
            format_instructions = (
                "Write a cold outreach email. "
                "Include a compelling subject line on the first line (prefix: 'SUBJECT: '). "
                "Body: 3–4 short paragraphs. First line hooks on the trigger. "
                "Include one specific proof point. End with a single low-friction CTA. "
                "Total body: under 120 words. No fluff, no jargon."
            )
        else:  # LinkedIn
            format_instructions = (
                "Write a LinkedIn connection request note. "
                "Under 280 characters. Reference the trigger. One CTA. No clichés."
            )

        variant_instruction = (
            "Use a direct, insight-led opening."
            if variant == "A"
            else "Use a question-based, curiosity-led opening."
        )

        prompt = f"""
You are an expert B2B sales copywriter. Write a {channel.value} message.

Context: {context}

Recipient: {name}, {prospect.contact.title} at {company}
Tone: {tone}
Trigger to reference: {trigger or 'their industry transformation challenges'}
Variant instruction: {variant_instruction}

Format: {format_instructions}

Write the message only. No explanation. No metadata.
"""
        try:
            resp = self.llm.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=300,
            )
            return resp.choices[0].message.content.strip()
        except Exception as exc:
            logger.warning("LLM message generation failed for %s %s: %s", channel.value, variant, exc)
            return self._fallback_message(prospect, channel, trigger)

    def _fallback_message(
        self, prospect: Prospect, channel: ChannelType, trigger: str
    ) -> str:
        """Simple template fallback when LLM is unavailable."""
        name = prospect.contact.first_name
        company = prospect.company.name
        if channel == ChannelType.EMAIL:
            return (
                f"SUBJECT: Quick question about {company}'s operations\n\n"
                f"Hi {name},\n\n"
                f"I noticed {trigger or 'your company is growing rapidly'} and wanted to reach out.\n\n"
                f"We help companies like {company} transform their core workflows using AI agents "
                f"— reducing operational overhead by 40–60% while improving throughput.\n\n"
                f"Worth a 20-minute conversation to see if there's a fit?\n\n"
                f"Best,\n[Your Name]"
            )
        return f"Hi {name} — saw {trigger or 'your company is growing'} and thought our work might be relevant to you at {company}. Open to a quick chat?"


# ─────────────────────────────────────────────────────────────────
# Agent 05 — Outreach Sequence Agent
# ─────────────────────────────────────────────────────────────────

"""
Agent 05 — Outreach Sequence Agent
=====================================
Executes multi-channel, multi-touch outreach campaigns with precise
timing, sequencing, and follow-up logic.

Tasks:
  T-05-01  Build cadence logic (day 1 email, day 3 LinkedIn, day 5 call, ...)
  T-05-02  Send emails via integrated mail platform (SendGrid / SMTP)
  T-05-03  Post LinkedIn messages and connection requests
  T-05-04  Monitor open, click, reply rates in real time
  T-05-05  Pause, adjust, or escalate sequences based on engagement signals
  T-05-06  Log all touchpoints to CRM automatically
"""

import logging
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import httpx

from agent_base import AgentBase
from models import (
    AgentResult,
    AgentTask,
    ChannelType,
    LeadStatus,
    OutreachSequence,
    OutreachStep,
    Prospect,
)

logger = logging.getLogger("agent.05.outreach_sequence")


class OutreachSequenceAgent(AgentBase):

    agent_id = "05"
    agent_name = "Outreach Sequence Agent"
    confidence_threshold = 0.65

    # Default cadence: (day_offset, channel)
    DEFAULT_CADENCE = [
        (0,  ChannelType.EMAIL),       # Day 0:  Initial email
        (2,  ChannelType.LINKEDIN),    # Day 2:  LinkedIn connect
        (4,  ChannelType.EMAIL),       # Day 4:  Follow-up email
        (7,  ChannelType.LINKEDIN),    # Day 7:  LinkedIn message
        (10, ChannelType.EMAIL),       # Day 10: Break-up email
        (14, ChannelType.PHONE),       # Day 14: Phone call attempt
    ]

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.sendgrid_api_key = (config or {}).get("sendgrid_api_key", "")
        self.linkedin_api_key = (config or {}).get("linkedin_api_key", "")
        self.from_email = (config or {}).get("from_email", "outreach@yourdomain.com")
        self.from_name = (config or {}).get("from_name", "Sales Team")

    def _execute(self, task: AgentTask) -> AgentResult:
        prospect_data = task.payload.get("prospect")
        prospect = Prospect(**prospect_data) if isinstance(prospect_data, dict) else prospect_data

        # T-05-01: Build cadence
        sequence = self._build_sequence(prospect)

        # T-05-02 / T-05-03: Execute step 0 (first touch) immediately
        step_0 = sequence.steps[0]
        send_result = self._send_step(step_0, prospect)

        if send_result.get("sent"):
            sequence.steps[0].sent_at = datetime.utcnow()

        prospect.status = LeadStatus.IN_SEQUENCE
        prospect.metadata["sequence_id"] = sequence.sequence_id

        # Remaining steps are scheduled (would be triggered by a job scheduler in prod)
        prospect.metadata["pending_steps"] = [
            {"day_offset": s.day_offset, "channel": s.channel.value}
            for s in sequence.steps[1:]
        ]

        return AgentResult(
            task_id=task.task_id, agent_id=self.agent_id,
            success=send_result.get("sent", False),
            prospect=prospect, confidence=0.85,
            data={
                "sequence_id": sequence.sequence_id,
                "first_touch_sent": send_result.get("sent"),
                "total_steps": len(sequence.steps),
            },
        )

    # ── T-05-01: Build cadence ────────────────────────────────────

    def _build_sequence(self, prospect: Prospect) -> OutreachSequence:
        """Assemble OutreachSequence from DEFAULT_CADENCE + personalized messages."""
        steps: List[OutreachStep] = []

        for i, (day_offset, channel) in enumerate(self.DEFAULT_CADENCE):
            # Pull personalized message; fall back to generic placeholder
            message_body = prospect.personalized_messages.get(
                channel.value,
                f"Follow-up #{i+1} for {prospect.contact.first_name} at {prospect.company.name}",
            )

            # Extract subject from email messages (prefixed "SUBJECT: ...")
            subject = None
            if channel == ChannelType.EMAIL and message_body.startswith("SUBJECT:"):
                lines = message_body.split("\n", 2)
                subject = lines[0].replace("SUBJECT:", "").strip()
                message_body = "\n".join(lines[2:]).strip() if len(lines) > 2 else message_body

            steps.append(OutreachStep(
                step_number=i + 1,
                day_offset=day_offset,
                channel=channel,
                subject=subject,
                body=message_body,
            ))

        return OutreachSequence(
            sequence_id=str(uuid.uuid4()),
            prospect_id=prospect.id,
            steps=steps,
        )

    # ── T-05-02: Send email ───────────────────────────────────────

    def _send_email(self, step: OutreachStep, prospect: Prospect) -> Dict[str, Any]:
        """Send email via SendGrid API."""
        if not self.sendgrid_api_key or not prospect.contact.email:
            logger.info("[DRY RUN] Would send email to %s: %s", prospect.contact.email, step.subject)
            return {"sent": True, "dry_run": True}

        url = "https://api.sendgrid.com/v3/mail/send"
        headers = {
            "Authorization": f"Bearer {self.sendgrid_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "personalizations": [{"to": [{"email": prospect.contact.email, "name": f"{prospect.contact.first_name} {prospect.contact.last_name}"}]}],
            "from": {"email": self.from_email, "name": self.from_name},
            "subject": step.subject or "Quick note",
            "content": [{"type": "text/plain", "value": step.body}],
            "tracking_settings": {
                "click_tracking": {"enable": True},
                "open_tracking": {"enable": True},
            },
        }
        try:
            resp = httpx.post(url, json=payload, headers=headers, timeout=15)
            resp.raise_for_status()
            return {"sent": True, "message_id": resp.headers.get("X-Message-Id")}
        except Exception as exc:
            logger.error("SendGrid send failed for %s: %s", prospect.contact.email, exc)
            return {"sent": False, "error": str(exc)}

    # ── T-05-03: Send LinkedIn message ────────────────────────────

    def _send_linkedin_message(
        self, step: OutreachStep, prospect: Prospect
    ) -> Dict[str, Any]:
        """Send LinkedIn connection request or message via LinkedIn Messaging API."""
        if not self.linkedin_api_key or not prospect.contact.linkedin_url:
            logger.info("[DRY RUN] Would send LinkedIn message to %s", prospect.contact.linkedin_url)
            return {"sent": True, "dry_run": True}

        # LinkedIn member URN is required — extract from URL or use prospecting API
        url = "https://api.linkedin.com/v2/messages"
        headers = {"Authorization": f"Bearer {self.linkedin_api_key}", "Content-Type": "application/json"}
        payload = {
            "recipients": {"values": [{"person": {"$URN": f"urn:li:person:{prospect.contact.linkedin_url.split('/')[-1]}"}}]},
            "subject": "Connection request",
            "body": step.body[:280],  # LinkedIn note character limit
        }
        try:
            resp = httpx.post(url, json=payload, headers=headers, timeout=15)
            resp.raise_for_status()
            return {"sent": True}
        except Exception as exc:
            logger.warning("LinkedIn message failed for %s: %s", prospect.contact.linkedin_url, exc)
            return {"sent": False, "error": str(exc)}

    # ── T-05-04/05/06: Send dispatcher ───────────────────────────

    def _send_step(self, step: OutreachStep, prospect: Prospect) -> Dict[str, Any]:
        """Route step to correct send method based on channel."""
        if step.channel == ChannelType.EMAIL:
            return self._send_email(step, prospect)
        elif step.channel == ChannelType.LINKEDIN:
            return self._send_linkedin_message(step, prospect)
        elif step.channel == ChannelType.PHONE:
            # Phone calls are flagged for SDR execution
            logger.info("Phone step queued for SDR: %s %s", prospect.contact.first_name, prospect.contact.phone)
            return {"sent": True, "requires_human": True}
        return {"sent": False, "error": f"Unknown channel: {step.channel}"}

    # ── T-05-04: Monitor engagement ──────────────────────────────

    def check_engagement(self, sequence_id: str) -> Dict[str, Any]:
        """
        Poll SendGrid Event Webhook data for opens/clicks/replies.
        In production this is event-driven via webhook, not polling.
        """
        if not self.sendgrid_api_key:
            return {}
        url = f"https://api.sendgrid.com/v3/messages?query=msg_id=={sequence_id}&limit=10"
        headers = {"Authorization": f"Bearer {self.sendgrid_api_key}"}
        try:
            resp = httpx.get(url, headers=headers, timeout=10)
            return resp.json()
        except Exception as exc:
            logger.warning("Engagement check failed: %s", exc)
            return {}

    # ── T-05-05: Pause/adapt sequence ────────────────────────────

    def handle_reply(self, sequence: OutreachSequence, prospect: Prospect) -> OutreachSequence:
        """Pause sequence and update prospect status when a reply is detected."""
        sequence.active = False
        sequence.paused_reason = "prospect_replied"
        prospect.status = LeadStatus.RESPONDED
        logger.info("Sequence paused — reply detected for prospect %s", prospect.id)
        return sequence
