"""
Shared data models for the Agentic Sales Development platform.
All agents share these Pydantic schemas as their input/output contracts.
"""

from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────

class LeadStatus(str, Enum):
    RAW = "raw"
    ENRICHED = "enriched"
    SIGNAL_SCORED = "signal_scored"
    OUTREACH_READY = "outreach_ready"
    IN_SEQUENCE = "in_sequence"
    RESPONDED = "responded"
    QUALIFIED = "qualified"
    DISQUALIFIED = "disqualified"
    MEETING_BOOKED = "meeting_booked"
    SYNCED_TO_CRM = "synced_to_crm"


class QualificationFramework(str, Enum):
    BANT = "bant"
    MEDDIC = "meddic"
    CUSTOM = "custom"


class SignalType(str, Enum):
    FUNDING = "funding"
    HIRING = "hiring"
    EXEC_CHANGE = "exec_change"
    TECH_ADOPTION = "tech_adoption"
    SOCIAL_ENGAGEMENT = "social_engagement"
    REVIEW_ACTIVITY = "review_activity"
    NEWS_MENTION = "news_mention"


class ChannelType(str, Enum):
    EMAIL = "email"
    LINKEDIN = "linkedin"
    PHONE = "phone"


class EscalationReason(str, Enum):
    LOW_CONFIDENCE = "low_confidence"
    COMPLIANCE_FLAG = "compliance_flag"
    HIGH_VALUE_DEAL = "high_value_deal"
    CONTENT_POLICY = "content_policy"
    GDPR_CONCERN = "gdpr_concern"
    MANUAL_REVIEW_REQUESTED = "manual_review_requested"


# ─────────────────────────────────────────────
# Core prospect models
# ─────────────────────────────────────────────

class ContactInfo(BaseModel):
    first_name: str
    last_name: str
    email: Optional[str] = None
    linkedin_url: Optional[str] = None
    phone: Optional[str] = None
    title: str
    seniority: str  # C-Suite, VP, Director, Manager


class CompanyInfo(BaseModel):
    name: str
    domain: str
    industry: str
    employee_count: Optional[int] = None
    revenue_range: Optional[str] = None
    hq_location: Optional[str] = None
    tech_stack: List[str] = Field(default_factory=list)
    funding_stage: Optional[str] = None
    founded_year: Optional[int] = None


class BuyingSignal(BaseModel):
    signal_type: SignalType
    description: str
    source_url: Optional[str] = None
    detected_at: datetime = Field(default_factory=datetime.utcnow)
    strength_score: float = Field(ge=0.0, le=1.0)  # 0–1


class ICPScore(BaseModel):
    total_score: float = Field(ge=0.0, le=100.0)
    firmographic_score: float
    technographic_score: float
    intent_score: float
    rationale: str


# ─────────────────────────────────────────────
# Prospect — the central data object
# ─────────────────────────────────────────────

class Prospect(BaseModel):
    id: str
    contact: ContactInfo
    company: CompanyInfo
    icp_score: Optional[ICPScore] = None
    signals: List[BuyingSignal] = Field(default_factory=list)
    status: LeadStatus = LeadStatus.RAW
    personalized_messages: Dict[str, str] = Field(default_factory=dict)  # channel → message
    qualification_score: Optional[float] = None
    qualification_notes: Optional[str] = None
    meeting_booked_at: Optional[datetime] = None
    crm_record_id: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ─────────────────────────────────────────────
# Agent task / result envelopes
# ─────────────────────────────────────────────

class AgentTask(BaseModel):
    task_id: str
    agent_id: str
    prospect_id: Optional[str] = None
    payload: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    priority: int = Field(default=5, ge=1, le=10)  # 1=lowest, 10=highest


class AgentResult(BaseModel):
    task_id: str
    agent_id: str
    success: bool
    prospect: Optional[Prospect] = None
    data: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    requires_human_review: bool = False
    escalation_reason: Optional[EscalationReason] = None
    completed_at: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────
# Outreach models
# ─────────────────────────────────────────────

class OutreachStep(BaseModel):
    step_number: int
    day_offset: int           # days from sequence start
    channel: ChannelType
    subject: Optional[str] = None
    body: str
    sent_at: Optional[datetime] = None
    opened: bool = False
    clicked: bool = False
    replied: bool = False


class OutreachSequence(BaseModel):
    sequence_id: str
    prospect_id: str
    steps: List[OutreachStep]
    active: bool = True
    paused_reason: Optional[str] = None
    started_at: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────
# Qualification models
# ─────────────────────────────────────────────

class QualificationResult(BaseModel):
    prospect_id: str
    framework: QualificationFramework
    budget_score: float = Field(ge=0, le=25)
    authority_score: float = Field(ge=0, le=25)
    need_score: float = Field(ge=0, le=25)
    timing_score: float = Field(ge=0, le=25)
    total_score: float = Field(ge=0, le=100)
    routing: str  # "hot", "warm", "nurture", "disqualify"
    summary: str
    recommended_ae: Optional[str] = None


# ─────────────────────────────────────────────
# Meeting models
# ─────────────────────────────────────────────

class MeetingSlot(BaseModel):
    start_time: datetime
    end_time: datetime
    ae_name: str
    calendar_link: Optional[str] = None
    meeting_link: Optional[str] = None


class MeetingBooking(BaseModel):
    booking_id: str
    prospect_id: str
    slot: MeetingSlot
    confirmed: bool = False
    confirmation_sent_at: Optional[datetime] = None
    prep_brief_sent: bool = False
    reminder_sent: bool = False


# ─────────────────────────────────────────────
# CRM models
# ─────────────────────────────────────────────

class CRMRecord(BaseModel):
    crm_id: str
    prospect_id: str
    crm_platform: str  # salesforce, hubspot, dynamics
    contact_id: Optional[str] = None
    company_id: Optional[str] = None
    deal_id: Optional[str] = None
    last_synced_at: datetime = Field(default_factory=datetime.utcnow)
    sync_status: str = "synced"


# ─────────────────────────────────────────────
# Escalation / guardrail models
# ─────────────────────────────────────────────

class EscalationTicket(BaseModel):
    ticket_id: str
    agent_id: str
    prospect_id: Optional[str] = None
    reason: EscalationReason
    context: str
    suggested_action: str
    resolved: bool = False
    resolved_by: Optional[str] = None
    resolved_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
