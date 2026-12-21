"""Strict parsing and bounds for model-generated contract risk findings."""
from typing import Dict, List


ALLOWED_LEVELS = {"HIGH", "MEDIUM", "LOW"}
MAX_RISKS = 40


def parse_risks(raw: str) -> List[Dict[str, str]]:
    risks = []
    for line in raw.splitlines():
        if not line.strip().startswith("RISK:"):
            continue
        fields = {}
        for segment in line.strip().split("|", 3):
            key, separator, value = segment.partition(":")
            if separator:
                fields[key.strip().upper()] = value.strip()

        clause_type = fields.get("RISK", "")[:120].strip()
        level = fields.get("LEVEL", "").upper()
        explanation = fields.get("EXPLANATION", "")[:800].strip()
        phrase = fields.get("PHRASE", "N/A")[:500].strip() or "N/A"
        if not clause_type or level not in ALLOWED_LEVELS or not explanation:
            continue
        risks.append({
            "clause_type": clause_type,
            "level": level,
            "explanation": explanation,
            "phrase": phrase,
        })
        if len(risks) >= MAX_RISKS:
            break
    return risks


def deduplicate_risks(risks: List[Dict[str, str]]) -> List[Dict[str, str]]:
    deduped = {}
    for risk in risks:
        key = (risk["clause_type"].casefold(), risk["phrase"].casefold())
        deduped.setdefault(key, risk)
    return list(deduped.values())[:MAX_RISKS]
