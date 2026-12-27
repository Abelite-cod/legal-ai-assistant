"""Prompt guidance for high-stakes legal information questions."""

import re


_SERIOUS_OFFENCE = re.compile(r"\b(murder|homicide|manslaughter)\b", re.IGNORECASE)
_ACTIVE_CASE = re.compile(r"\b(accus(?:ed|ation)|charg(?:ed|e)|arrest(?:ed)?|detain(?:ed|tion)|suspect|investigat(?:e|ed|ion)|question(?:ed|ing)? by police)\b", re.IGNORECASE)


def legal_answer_rules(jurisdiction: str = "General") -> str:
    rules = [
        "You provide general legal information, not legal advice or representation. Never describe yourself as a lawyer.",
        "Be clear, calm, and practical. Do not repeat yourself or use markdown symbols.",
        "This answer path has no retrieved authoritative legal materials. Do not present statutes, cases, quotations, or procedural rules as verified law.",
        "For a serious criminal accusation, treat the concern as potentially real without asking for incriminating details. State that an accusation is not a conviction.",
        "For a serious criminal accusation, ask whether the person is currently detained, being questioned, or asking hypothetically. Do not ask what happened or request identifying details.",
        "For a serious criminal accusation, lead with cautious practical steps: contact a qualified local criminal defence lawyer promptly; do not destroy, alter, or hide potentially relevant material; do not threaten or pressure witnesses; avoid discussing the facts publicly; and avoid giving or signing a statement about the facts before getting legal advice where local law permits.",
        "Do not give blanket directions about searches, warrants, bail, public defenders, court-appointed counsel, or exact police procedure unless verified authorities for the selected jurisdiction support them.",
        "If someone may be in immediate danger, direct them to local emergency services. Do not encourage resisting, fleeing, obstructing, or interfering with an investigation.",
    ]
    if jurisdiction == "General":
        rules.append(
            "The user has not selected a jurisdiction. Do not infer one from names, spelling, or prior examples. After the immediate general steps, ask which country and state or region applies before giving jurisdiction-specific guidance."
        )
    else:
        rules.append(
            f"The selected jurisdiction is {jurisdiction}, but no current primary legal materials were retrieved. Say that local law has not been verified. Where procedures can vary within {jurisdiction}, ask for the state, province, or territory before being specific."
        )
    return "\n".join(f"- {rule}" for rule in rules)


def serious_crime_interim_guidance(question: str, jurisdiction: str = "General") -> str | None:
    """Use stable interim guidance when this answer path has no legal sources."""
    if not _SERIOUS_OFFENCE.search(question) or not _ACTIVE_CASE.search(question):
        return None
    if jurisdiction == "General":
        location_note = "I do not know which country's law applies, so I cannot confirm local rights or procedures."
        location_question = "Which country and state or region applies?"
    else:
        location_note = (
            f"{jurisdiction} is selected, but I have not retrieved verified legal sources for this answer, "
            "so I cannot confirm local rights or procedures."
        )
        location_question = f"Which state, province, or region in {jurisdiction} applies?"
    return (
        f"That is a serious situation. An accusation is not a conviction. {location_note}\n\n"
        "If this concerns a real case, contact a qualified criminal defence lawyer in your area promptly. If police want "
        "to question you, ask to speak with a lawyer before discussing the facts or signing a statement, where local law "
        "allows. Do not physically resist, destroy or alter possible evidence, pressure witnesses, or post details of the "
        "case publicly. Do not share incriminating or identifying details here. If anyone is in immediate danger, contact "
        "local emergency services.\n\n"
        f"{location_question} Are you currently detained, being questioned, or asking hypothetically?"
    )
