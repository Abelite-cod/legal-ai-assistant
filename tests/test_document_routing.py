from app.services.intent_classifier import classify_intent


def test_selected_document_routes_implicit_follow_up():
    assert classify_intent("What does this mean for me?", document_selected=True) == "document_query"


def test_selected_document_routes_legal_question_to_document():
    assert classify_intent("Can I terminate early?", document_selected=True) == "document_query"


def test_selected_document_keeps_greeting_conversational():
    assert classify_intent("Hello!", document_selected=True) == "greeting"


def test_general_question_without_selection_remains_general():
    assert classify_intent("Can I terminate early?") == "legal_question"
