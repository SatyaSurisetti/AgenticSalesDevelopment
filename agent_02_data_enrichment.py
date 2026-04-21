"""
Agent 02 — Data Enrichment Agent
==================================
Deeply enriches every prospect record with real-time firmographic,
technographic, contact, and behavioral data.

Tasks:
  T-02-01  Enrich company data (ARR, headcount, tech stack, funding)
  T-02-02  Validate and supplement contact emails and phone numbers
  T-02-03  Pull recent news, press releases, and financial filings
  T-02-04  Map org chart and identify multi-threaded contacts
  T-02-05  Detect technology signals (tools added/removed recently)
  T-02-06  Store enriched records in knowledge base for all downstream agents
"""

from __future__ import annotations
import logging
import re
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI

from agent_base import AgentBase
from models import (
    AgentResult,
    AgentTask,
    ContactInfo,
    EscalationReason,
    LeadStatus,
    Prospect,
)

logger = logging.getLogger("agent.02.data_enrichment")


class DataEnrichmentAgent(AgentBase):
    """
    Agent 02 — Data Enrichment Agent.

    Input:  Prospect (status=RAW) from Agent 01
    Output: Prospect (status=ENRICHED) with full contact + company data
    """

    agent_id = "02"
    agent_name = "Data Enrichment Agent"
    confidence_threshold = 0.70

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.llm = OpenAI(api_key=(config or {}).get("openai_api_key", ""))
        self.clearbit_api_key = (config or {}).get("clearbit_api_key", "")
        self.apollo_api_key = (config or {}).get("apollo_api_key", "")
        self.hunter_api_key = (config or {}).get("hunter_api_key", "")
        self.builtwith_api_key = (config or {}).get("builtwith_api_key", "")

    # ── AgentBase contract ────────────────────────────────────────

    def _execute(self, task: AgentTask) -> AgentResult:
        prospect_data = task.payload.get("prospect")
        if not prospect_data:
            return AgentResult(
                task_id=task.task_id, agent_id=self.agent_id,
                success=False, error="No prospect in payload",
            )

        prospect = Prospect(**prospect_data) if isinstance(prospect_data, dict) else prospect_data

        # T-02-01: Enrich company data
        prospect = self._enrich_company(prospect)

        # T-02-02: Validate / enrich contact
        prospect = self._enrich_contact(prospect)

        # T-02-03: Pull recent news
        prospect = self._enrich_news(prospect)

        # T-02-04: Map org chart (find additional contacts)
        additional_contacts = self._map_org_chart(prospect)
        prospect.metadata["additional_contacts"] = [c.dict() for c in additional_contacts]

        # T-02-05: Detect tech signals
        tech_changes = self._detect_tech_changes(prospect)
        prospect.metadata["recent_tech_changes"] = tech_changes

        # T-02-06: Mark enriched
        prospect.status = LeadStatus.ENRICHED

        # Confidence: penalise if we could not get an email
        confidence = 0.95 if prospect.contact.email else 0.55
        requires_review = not prospect.contact.email

        return AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=True,
            prospect=prospect,
            confidence=confidence,
            requires_human_review=requires_review,
            escalation_reason=EscalationReason.LOW_CONFIDENCE if requires_review else None,
        )

    # ── T-02-01: Company enrichment ───────────────────────────────

    def _enrich_company(self, prospect: Prospect) -> Prospect:
        """Enrich company via Clearbit Company API or LLM fallback."""
        domain = prospect.company.domain
        if not domain:
            return prospect

        # Clearbit
        if self.clearbit_api_key:
            data = self._clearbit_company_lookup(domain)
            if data:
                prospect.company.employee_count = data.get("metrics", {}).get("employees") or prospect.company.employee_count
                prospect.company.tech_stack = list(set(
                    prospect.company.tech_stack + [t["name"] for t in data.get("tech", [])]
                ))
                prospect.company.revenue_range = data.get("metrics", {}).get("annualRevenue")
                return prospect

        # Apollo fallback
        if self.apollo_api_key:
            data = self._apollo_company_lookup(domain)
            if data:
                prospect.company.employee_count = data.get("num_employees") or prospect.company.employee_count
                return prospect

        # LLM fallback
        enriched = self._llm_company_enrichment(prospect.company.name, domain)
        if enriched:
            prospect.company.tech_stack = list(set(
                prospect.company.tech_stack + enriched.get("tech_stack", [])
            ))
            prospect.company.revenue_range = enriched.get("revenue_range")

        return prospect

    def _clearbit_company_lookup(self, domain: str) -> Optional[Dict[str, Any]]:
        url = f"https://company.clearbit.com/v2/companies/find?domain={domain}"
        headers = {"Authorization": f"Bearer {self.clearbit_api_key}"}
        try:
            resp = httpx.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            logger.warning("Clearbit company lookup failed for %s: %s", domain, exc)
            return None

    def _apollo_company_lookup(self, domain: str) -> Optional[Dict[str, Any]]:
        url = "https://api.apollo.io/api/v1/organizations/search"
        headers = {"Content-Type": "application/json", "Cache-Control": "no-cache"}
        body = {"api_key": self.apollo_api_key, "q_organization_domains": domain, "page": 1, "per_page": 1}
        try:
            resp = httpx.post(url, json=body, timeout=10)
            resp.raise_for_status()
            orgs = resp.json().get("organizations", [])
            return orgs[0] if orgs else None
        except Exception as exc:
            logger.warning("Apollo company lookup failed for %s: %s", domain, exc)
            return None

    def _llm_company_enrichment(self, name: str, domain: str) -> Optional[Dict[str, Any]]:
        if not self.llm:
            return None
        prompt = f"""
Return a JSON object enriching this company. No prose, JSON only.

Company: {name} ({domain})

Required keys:
  revenue_range (string, e.g. "$10M-$50M"),
  tech_stack (list of known tools/platforms),
  primary_use_cases (list of main business functions)
"""
        try:
            resp = self.llm.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            import json
            return json.loads(resp.choices[0].message.content)
        except Exception as exc:
            logger.warning("LLM company enrichment failed: %s", exc)
            return None

    # ── T-02-02: Contact enrichment ───────────────────────────────

    def _enrich_contact(self, prospect: Prospect) -> Prospect:
        """
        Find and validate the primary contact's email.
        Tries: Clearbit Prospector → Apollo People → Hunter.io → LLM guess
        """
        contact = prospect.contact
        domain = prospect.company.domain

        # Skip if already have a valid email
        if contact.email and self._is_valid_email(contact.email):
            return prospect

        # Hunter.io domain search
        if self.hunter_api_key:
            email = self._hunter_find_email(
                domain=domain,
                first_name=contact.first_name,
                last_name=contact.last_name,
            )
            if email:
                prospect.contact.email = email
                return prospect

        # Apollo people search
        if self.apollo_api_key:
            person = self._apollo_people_search(prospect)
            if person:
                prospect.contact.email = person.get("email") or contact.email
                prospect.contact.linkedin_url = person.get("linkedin_url") or contact.linkedin_url
                prospect.contact.phone = person.get("phone_numbers", [{}])[0].get("raw_number") if person.get("phone_numbers") else contact.phone
                return prospect

        # LLM guess (low confidence — flag for review)
        guessed_email = self._llm_guess_email(contact, domain)
        if guessed_email:
            prospect.contact.email = guessed_email
            prospect.metadata["email_confidence"] = "llm_guess"

        return prospect

    def _hunter_find_email(
        self, domain: str, first_name: str, last_name: str
    ) -> Optional[str]:
        url = "https://api.hunter.io/v2/email-finder"
        params = {
            "domain": domain,
            "first_name": first_name,
            "last_name": last_name,
            "api_key": self.hunter_api_key,
        }
        try:
            resp = httpx.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json().get("data", {})
            if data.get("email") and data.get("score", 0) >= 70:
                return data["email"]
        except Exception as exc:
            logger.warning("Hunter email lookup failed: %s", exc)
        return None

    def _apollo_people_search(self, prospect: Prospect) -> Optional[Dict[str, Any]]:
        url = "https://api.apollo.io/api/v1/people/search"
        body = {
            "api_key": self.apollo_api_key,
            "q_organization_domains": prospect.company.domain,
            "person_titles": [prospect.contact.title],
            "page": 1,
            "per_page": 1,
        }
        try:
            resp = httpx.post(url, json=body, timeout=10)
            resp.raise_for_status()
            people = resp.json().get("people", [])
            return people[0] if people else None
        except Exception as exc:
            logger.warning("Apollo people search failed: %s", exc)
            return None

    def _llm_guess_email(self, contact: ContactInfo, domain: str) -> Optional[str]:
        """Use common email patterns to guess the address (low confidence)."""
        if not contact.first_name or not contact.last_name or not domain:
            return None
        first = contact.first_name.lower()
        last = contact.last_name.lower()
        # Most common B2B patterns
        candidates = [
            f"{first}.{last}@{domain}",
            f"{first[0]}{last}@{domain}",
            f"{first}@{domain}",
        ]
        return candidates[0]  # return best guess; Agent 09 will flag for verification

    @staticmethod
    def _is_valid_email(email: str) -> bool:
        pattern = r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
        return bool(re.match(pattern, email))

    # ── T-02-03: News enrichment ──────────────────────────────────

    def _enrich_news(self, prospect: Prospect) -> Prospect:
        """Fetch recent news articles about the company."""
        company_name = prospect.company.name
        news_items: List[Dict[str, Any]] = []

        # NewsAPI
        newsapi_key = (self.config or {}).get("newsapi_key", "")
        if newsapi_key:
            url = "https://newsapi.org/v2/everything"
            params = {
                "q": f'"{company_name}"',
                "sortBy": "publishedAt",
                "pageSize": 5,
                "apiKey": newsapi_key,
            }
            try:
                resp = httpx.get(url, params=params, timeout=10)
                resp.raise_for_status()
                articles = resp.json().get("articles", [])
                news_items = [
                    {"title": a["title"], "url": a["url"], "published": a["publishedAt"]}
                    for a in articles[:5]
                ]
            except Exception as exc:
                logger.warning("NewsAPI lookup failed for %s: %s", company_name, exc)

        prospect.metadata["recent_news"] = news_items
        return prospect

    # ── T-02-04: Org chart mapping ────────────────────────────────

    def _map_org_chart(self, prospect: Prospect) -> List[ContactInfo]:
        """
        Find additional relevant contacts at the company.
        Returns up to 3 additional decision-makers for multi-threading.
        """
        if not self.apollo_api_key:
            return []

        titles_to_find = ["Chief Operating Officer", "VP of Operations", "Head of Digital Transformation"]
        additional: List[ContactInfo] = []

        for title in titles_to_find[:3]:
            url = "https://api.apollo.io/api/v1/people/search"
            body = {
                "api_key": self.apollo_api_key,
                "q_organization_domains": prospect.company.domain,
                "person_titles": [title],
                "page": 1,
                "per_page": 1,
            }
            try:
                resp = httpx.post(url, json=body, timeout=10)
                resp.raise_for_status()
                people = resp.json().get("people", [])
                if people:
                    p = people[0]
                    additional.append(ContactInfo(
                        first_name=p.get("first_name", ""),
                        last_name=p.get("last_name", ""),
                        email=p.get("email"),
                        title=p.get("title", title),
                        seniority="VP" if "VP" in title else "C-Suite",
                        linkedin_url=p.get("linkedin_url"),
                    ))
            except Exception as exc:
                logger.warning("Org chart lookup failed for title %s: %s", title, exc)

        return additional

    # ── T-02-05: Tech signal detection ───────────────────────────

    def _detect_tech_changes(self, prospect: Prospect) -> List[Dict[str, str]]:
        """
        Detect recently added/removed technologies using BuiltWith API.
        Returns list of {tech, action: added|removed, date}.
        """
        if not self.builtwith_api_key:
            return []

        domain = prospect.company.domain
        url = f"https://api.builtwith.com/v20/api.json?KEY={self.builtwith_api_key}&LOOKUP={domain}"
        try:
            resp = httpx.get(url, timeout=15)
            resp.raise_for_status()
            results = resp.json().get("Results", [])
            if not results:
                return []
            # Extract recently added/removed paths
            paths = results[0].get("Result", {}).get("Paths", [])
            changes: List[Dict[str, str]] = []
            for path in paths:
                for tech in path.get("Technologies", []):
                    if tech.get("FirstDetected"):
                        changes.append({
                            "tech": tech.get("Name", ""),
                            "action": "added",
                            "date": str(tech["FirstDetected"]),
                        })
            return changes[:10]  # cap at 10 signals
        except Exception as exc:
            logger.warning("BuiltWith lookup failed for %s: %s", domain, exc)
            return []
