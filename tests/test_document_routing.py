from app.services.intent_classifier import classify_intent
from app.services.legal_guidance import legal_answer_rules, serious_crime_interim_guidance


def test_selected_document_routes_implicit_follow_up():
    assert classify_intent("What does this mean for me?", document_selected=True) == "document_query"


def test_selected_document_routes_legal_question_to_document():
    assert classify_intent("Can I terminate early?", document_selected=True) == "document_query"


def test_selected_document_keeps_greeting_conversational():
    assert classify_intent("Hello!", document_selected=True) == "greeting"


def test_general_question_without_selection_remains_general():
    assert classify_intent("Can I terminate early?") == "legal_question"


def test_general_high_stakes_guidance_does_not_assume_a_country():
    rules = legal_answer_rules("General")
    assert "Do not infer one" in rules
    assert "ask which country and state or region" in rules
    assert "public defenders" in rules


def test_selected_jurisdiction_still_discloses_missing_primary_sources():
    rules = legal_answer_rules("Nigeria")
    assert "selected jurisdiction is Nigeria" in rules
    assert "no current primary legal materials were retrieved" in rules


def test_general_murder_accusation_gets_jurisdiction_neutral_interim_guidance():
    answer = serious_crime_interim_guidance("What should I do if accused of murder?")
    assert answer is not None
    assert "Which country and state or region applies" in answer
    assert "public defender" not in answer.lower()
    assert "do not physically resist" in answer.lower()


def test_selected_location_discloses_missing_verified_legal_sources():
    answer = serious_crime_interim_guidance("I am accused of murder", "Nigeria")
    assert answer is not None
    assert "Nigeria is selected" in answer
    assert "verified legal sources" in answer


def test_unrelated_question_does_not_trigger_serious_crime_guidance():
    assert serious_crime_interim_guidance("What is the definition of murder?") is None
