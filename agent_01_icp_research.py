"""
Agent 01 — ICP & Research Agent
=================================
Identifies Ideal Customer Profile (ICP) accounts from target markets
and builds enriched prospect lists at scale.

Tasks:
  T-01-01  Parse ICP criteria (firmographics, technographics, intent signals)
  T-01-02  Query web sources, company databases, and social platforms
  T-01-03  Build structured prospect profiles with contact hierarchy
  T-01-04  Score accounts against ICP fit model (0–100)
  T-01-05  Deduplicate against existing CRM records
  T-01-06  Output prioritized account list to Orchestrator
"""

from __future__ import annotations
import uuid
import logging
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI

from agent_base import AgentBase
from models import (
    AgentResult,
    AgentTask,
    CompanyInfo,
    ContactInfo,
    ICPScore,
    LeadStatus,
    Prospect,
)

logger = logging.getLogger("agent.01.icp_research")


class ICPResearchAgent(AgentBase):
    """
    Agent 01 — ICP & Research Agent.

    Input (task.payload):
        icp_criteria: dict  — firmographic/technographic filters
        target_markets: list[str]  — industry verticals to target
        excluded_domains: list[str]  — already-known CRM accounts to skip

    Output (AgentResult.prospect or AgentResult.data["prospects"]):
        List of Prospect objects scored against the ICP, status=RAW
    """

    agent_id = "01"
    agent_name = "ICP & Research Agent"
    confidence_threshold = 0.65

    # ICP scoring weights (must sum to 100)
    SCORING_WEIGHTS = {
        "firmographic": 40,
        "technographic": 35,
        "intent": 25,
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.llm = OpenAI(api_key=config.get("openai_api_key", "")) if config else None
        self.crunchbase_api_key = (config or {}).get("crunchbase_api_key", "")
        self.linkedin_api_key = (config or {}).get("linkedin_api_key", "")

    # ── AgentBase contract ────────────────────────────────────────

    def _execute(self, task: AgentTask) -> AgentResult:
        icp_criteria: Dict[str, Any] = task.payload.get("icp_criteria", {})
        target_markets: List[str] = task.payload.get("target_markets", [])
        excluded_domains: List[str] = task.payload.get("excluded_domains", [])

        # T-01-01: Parse and validate ICP criteria
        validated_criteria = self._parse_icp_criteria(icp_criteria)

        # T-01-02: Query data sources
        raw_companies = self._search_companies(validated_criteria, target_markets)

        # T-01-03: Build prospect profiles
        prospects = self._build_prospect_profiles(raw_companies)

        # T-01-04: Score against ICP
        scored_prospects = [
            self._score_against_icp(p, validated_criteria) for p in prospects
        ]

        # T-01-05: Deduplicate
        deduplicated = self._deduplicate(scored_prospects, excluded_domains)

        # T-01-06: Sort by ICP score descending
        deduplicated.sort(key=lambda p: p.icp_score.total_score if p.icp_score else 0, reverse=True)

        logger.info(
            "Agent 01 produced %d prospects after dedup (from %d raw)",
            len(deduplicated), len(raw_companies),
        )

        confidence = 1.0 if deduplicated else 0.3
        return AgentResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=bool(deduplicated),
            data={"prospects": [p.dict() for p in deduplicated]},
            confidence=confidence,
        )

    # ── T-01-01: Parse ICP criteria ───────────────────────────────

    def _parse_icp_criteria(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate and normalise ICP criteria.
        Applies defaults for any missing dimension.

        Expected keys:
            industries: list[str]
            employee_min: int
            employee_max: int
            revenue_min_usd: int
            revenue_max_usd: int
            required_tech_stack: list[str]   — must have ALL of these
            desired_tech_stack: list[str]    — bonus points for these
            excluded_tech_stack: list[str]   — disqualify if present
            geo_regions: list[str]
            seniority_targets: list[str]     — e.g. ["VP", "C-Suite", "Director"]
        """
        defaults = {
            "industries": [],
            "employee_min": 50,
            "employee_max": 5000,
            "revenue_min_usd": 0,
            "revenue_max_usd": 999_999_999,
            "required_tech_stack": [],
            "desired_tech_stack": [],
            "excluded_tech_stack": [],
            "geo_regions": [],
            "seniority_targets": ["VP", "C-Suite", "Director"],
        }
        defaults.update(raw)
        return defaults

    # ── T-01-02: Search companies ─────────────────────────────────

    def _search_companies(
        self, criteria: Dict[str, Any], target_markets: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Query Crunchbase, LinkedIn, and public web for matching companies.
        Falls back to a mock dataset when API keys are absent.
        """
        companies: List[Dict[str, Any]] = []

        # --- Crunchbase ---
        if self.crunchbase_api_key:
            companies.extend(self._query_crunchbase(criteria))

        # --- LinkedIn Company Search ---
        if self.linkedin_api_key:
            companies.extend(self._query_linkedin_companies(criteria, target_markets))

        # --- Web search via LLM (fallback / supplemental) ---
        if self.llm:
            companies.extend(self._llm_company_search(criteria, target_markets))

        # Fallback: return illustrative stubs when no API keys are configured
        if not companies:
            companies = self._mock_company_data(criteria, target_markets)

        return companies

    def _query_crunchbase(self, criteria: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Query Crunchbase Organizations API."""
        url = "https://api.crunchbase.com/api/v4/searches/organizations"
        headers = {"X-cb-user-key": self.crunchbase_api_key, "Content-Type": "application/json"}
        body = {
            "field_ids": ["identifier", "short_description", "num_employees_enum", "revenue_range", "location_identifiers", "categories"],
            "predicate": {
                "field_id": "facet_ids",
                "operator_id": "includes",
                "values": ["company"],
            },
            "limit": 25,
        }
        # Add employee filter
        if criteria["employee_min"] or criteria["employee_max"]:
            body["query"] = [
                {
                    "field_id": "num_employees_enum",
                    "operator_id": "includes",
                    "values": self._employee_range_to_crunchbase_enum(
                        criteria["employee_min"], criteria["employee_max"]
                    ),
                }
            ]
        try:
            resp = httpx.post(url, json=body, headers=headers, timeout=15)
            resp.raise_for_status()
            entities = resp.json().get("entities", [])
            return [e.get("properties", {}) for e in entities]
        except Exception as exc:
            logger.warning("Crunchbase query failed: %s", exc)
            return []

    def _query_linkedin_companies(
        self, criteria: Dict[str, Any], markets: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Query LinkedIn Marketing API for company search.
        Requires LinkedIn Marketing Developer Platform access.
        """
        url = "https://api.linkedin.com/v2/search"
        headers = {"Authorization": f"Bearer {self.linkedin_api_key}"}
        params = {
            "q": "companiesV2",
            "industryList": ",".join(markets[:5]),
            "employeeCountRangeList": f"{criteria['employee_min']},{criteria['employee_max']}",
            "count": 25,
        }
        try:
            resp = httpx.get(url, params=params, headers=headers, timeout=15)
            resp.raise_for_status()
            return resp.json().get("elements", [])
        except Exception as exc:
            logger.warning("LinkedIn company search failed: %s", exc)
            return []

    def _llm_company_search(
        self, criteria: Dict[str, Any], markets: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Use LLM to synthesise a list of target companies matching ICP.
        Returns structured JSON list.
        """
        prompt = f"""
You are a B2B sales intelligence agent. Given the following ICP criteria,
generate a JSON list of 10 realistic target companies.

ICP Criteria:
- Industries: {criteria.get('industries', markets)}
- Employee range: {criteria['employee_min']}–{criteria['employee_max']}
- Required tech stack: {criteria['required_tech_stack']}
- Geographies: {criteria['geo_regions']}

Return ONLY a valid JSON array. Each object must have:
  name, domain, industry, employee_count, hq_location, tech_stack (list), funding_stage

No prose. No markdown. JSON only.
"""
        try:
            response = self.llm.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            import json
            raw = response.choices[0].message.content
            parsed = json.loads(raw)
            # Accept either {"companies": [...]} or [...]
            return parsed.get("companies", parsed) if isinstance(parsed, dict) else parsed
        except Exception as exc:
            logger.warning("LLM company search failed: %s", exc)
            return []

    def _mock_company_data(
        self, criteria: Dict[str, Any], markets: List[str]
    ) -> List[Dict[str, Any]]:
        """Return illustrative stub data when no external APIs are configured."""
        return [
            {
                "name": "Acme Financial Services",
                "domain": "acmefinancial.com",
                "industry": "Financial Services",
                "employee_count": 1200,
                "hq_location": "New York, USA",
                "tech_stack": ["Salesforce", "SAP", "Workday"],
                "funding_stage": "Series C",
            },
            {
                "name": "HealthBridge Systems",
                "domain": "healthbridge.io",
                "industry": "Healthcare",
                "employee_count": 450,
                "hq_location": "Austin, TX, USA",
                "tech_stack": ["Epic", "Salesforce", "AWS"],
                "funding_stage": "Series B",
            },
            {
                "name": "RetailEdge Corp",
                "domain": "retailedge.com",
                "industry": "Retail",
                "employee_count": 3200,
                "hq_location": "Chicago, IL, USA",
                "tech_stack": ["SAP", "Shopify", "Azure"],
                "funding_stage": "Public",
            },
        ]

    # ── T-01-03: Build prospect profiles ──────────────────────────

    def _build_prospect_profiles(
        self, raw_companies: List[Dict[str, Any]]
    ) -> List[Prospect]:
        """Convert raw company dicts to Prospect objects with primary contact."""
        prospects: List[Prospect] = []
        for company_data in raw_companies:
            company = CompanyInfo(
                name=company_data.get("name", "Unknown"),
                domain=company_data.get("domain", ""),
                industry=company_data.get("industry", ""),
                employee_count=company_data.get("employee_count"),
                hq_location=company_data.get("hq_location"),
                tech_stack=company_data.get("tech_stack", []),
                funding_stage=company_data.get("funding_stage"),
            )
            # Default primary contact (to be enriched by Agent 02)
            contact = ContactInfo(
                first_name="[To be enriched]",
                last_name="",
                title="Decision Maker",
                seniority="Unknown",
            )
            prospect = Prospect(
                id=str(uuid.uuid4()),
                contact=contact,
                company=company,
                status=LeadStatus.RAW,
            )
            prospects.append(prospect)
        return prospects

    # ── T-01-04: ICP scoring ──────────────────────────────────────

    def _score_against_icp(
        self, prospect: Prospect, criteria: Dict[str, Any]
    ) -> Prospect:
        """
        Score a prospect 0–100 against ICP criteria.
        Three sub-scores:
          firmographic  — industry, size, geography
          technographic — tech stack overlap
          intent        — funding stage, growth signals
        """
        firm_score = self._firmographic_score(prospect, criteria)
        tech_score = self._technographic_score(prospect, criteria)
        intent_score = self._intent_score(prospect, criteria)

        total = (
            firm_score * self.SCORING_WEIGHTS["firmographic"] / 100
            + tech_score * self.SCORING_WEIGHTS["technographic"] / 100
            + intent_score * self.SCORING_WEIGHTS["intent"] / 100
        )

        prospect.icp_score = ICPScore(
            total_score=round(total, 1),
            firmographic_score=firm_score,
            technographic_score=tech_score,
            intent_score=intent_score,
            rationale=(
                f"Firmographic: {firm_score:.0f}/100 | "
                f"Tech stack: {tech_score:.0f}/100 | "
                f"Intent: {intent_score:.0f}/100"
            ),
        )
        return prospect

    def _firmographic_score(
        self, prospect: Prospect, criteria: Dict[str, Any]
    ) -> float:
        score = 0.0
        company = prospect.company

        # Industry match (40 pts)
        if criteria["industries"] and company.industry in criteria["industries"]:
            score += 40
        elif not criteria["industries"]:
            score += 30  # no filter = neutral credit

        # Employee count (30 pts)
        if company.employee_count:
            if criteria["employee_min"] <= company.employee_count <= criteria["employee_max"]:
                score += 30

        # Geography (30 pts)
        if not criteria["geo_regions"] or (
            company.hq_location
            and any(r.lower() in company.hq_location.lower() for r in criteria["geo_regions"])
        ):
            score += 30

        return min(score, 100)

    def _technographic_score(
        self, prospect: Prospect, criteria: Dict[str, Any]
    ) -> float:
        score = 0.0
        tech = set(t.lower() for t in prospect.company.tech_stack)

        # Hard exclusion
        excluded = set(t.lower() for t in criteria["excluded_tech_stack"])
        if tech & excluded:
            return 0.0

        # Required tech (50 pts each, all must match)
        required = [t.lower() for t in criteria["required_tech_stack"]]
        if required:
            matched_required = sum(1 for r in required if r in tech)
            score += 50 * (matched_required / len(required))

        # Desired tech (50 pts, partial credit)
        desired = [t.lower() for t in criteria["desired_tech_stack"]]
        if desired:
            matched_desired = sum(1 for d in desired if d in tech)
            score += 50 * (matched_desired / len(desired))
        else:
            score += 50  # no desired filter = full credit

        return min(score, 100)

    def _intent_score(
        self, prospect: Prospect, criteria: Dict[str, Any]
    ) -> float:
        """Simple proxy intent score based on funding stage and company age."""
        stage_scores = {
            "series a": 60,
            "series b": 75,
            "series c": 85,
            "series d": 80,
            "public": 70,
            "growth": 75,
            "seed": 40,
        }
        stage = (prospect.company.funding_stage or "").lower()
        base = stage_scores.get(stage, 50)

        # Boost for signals (will be enriched by Agent 03)
        if prospect.signals:
            base = min(base + 10 * len(prospect.signals), 100)

        return base

    # ── T-01-05: Deduplication ────────────────────────────────────

    def _deduplicate(
        self,
        prospects: List[Prospect],
        excluded_domains: List[str],
    ) -> List[Prospect]:
        """
        Remove prospects whose domain appears in the CRM exclusion list.
        Also remove internal duplicates by domain.
        """
        seen_domains: set = set()
        excluded_lower = {d.lower() for d in excluded_domains}
        result: List[Prospect] = []

        for p in prospects:
            domain = p.company.domain.lower()
            if domain in excluded_lower:
                logger.debug("Deduplicated (CRM exclusion): %s", domain)
                continue
            if domain in seen_domains:
                logger.debug("Deduplicated (duplicate): %s", domain)
                continue
            seen_domains.add(domain)
            result.append(p)

        return result

    # ── Utility ───────────────────────────────────────────────────

    @staticmethod
    def _employee_range_to_crunchbase_enum(min_emp: int, max_emp: int) -> List[str]:
        """Map integer range to Crunchbase employee count enum values."""
        ranges = {
            "c_00001_00010": (1, 10),
            "c_00011_00050": (11, 50),
            "c_00051_00100": (51, 100),
            "c_00101_00250": (101, 250),
            "c_00251_00500": (251, 500),
            "c_00501_01000": (501, 1000),
            "c_01001_05000": (1001, 5000),
            "c_05001_10000": (5001, 10000),
            "c_10001_max": (10001, 9_999_999),
        }
        return [
            key
            for key, (low, high) in ranges.items()
            if low <= max_emp and high >= min_emp
        ]
