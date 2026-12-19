import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db import Base
from app.models.db_models import Conversation, Message
from app.models.db_models import User
from app.models.schemas import AskRequest
from app.utils import auth, session_manager


def test_auth_password_hash_and_signed_token(monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "x" * 48)
    stored = auth._password_hash("a-long-password-123")
    assert auth._check_password("a-long-password-123", stored)
    assert not auth._check_password("wrong-password", stored)

    token = auth._issue_token("user-123")
    assert auth._decode_token(token) == "user-123"
    with pytest.raises(Exception):
        auth._decode_token(token + "tampered")


def test_register_and_login_store_only_password_hash(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "s" * 48)
    engine = create_engine(f"sqlite:///{tmp_path / 'users.db'}")
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    monkeypatch.setattr(auth, "SessionLocal", factory)

    created = auth.register_user("lawyer@example.com", "strong-password-123")
    assert created["email"] == "lawyer@example.com"
    assert auth._decode_token(created["access_token"])
    signed_in = auth.login_user("lawyer@example.com", "strong-password-123")
    assert signed_in["email"] == created["email"]

    db = factory()
    try:
        user = db.query(User).filter_by(email="lawyer@example.com").one()
        assert "strong-password-123" not in user.password_hash
    finally:
        db.close()
        engine.dispose()


def test_ask_request_rejects_unsupported_jurisdiction():
    with pytest.raises(ValueError):
        AskRequest(session_id="session-a", question="What does this clause mean?", jurisdiction="Atlantis")


def test_conversation_history_and_delete_are_owner_scoped(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'sessions.db'}")
    Base.metadata.create_all(bind=engine)
    test_session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    monkeypatch.setattr(session_manager, "SessionLocal", test_session_factory)

    session_manager.add_message("shared-id", "owner-a", "user", "private question")
    assert session_manager.get_history("shared-id", "owner-a")[0]["content"] == "private question"
    assert session_manager.get_history("shared-id", "owner-b") == []
    assert session_manager.delete_session("shared-id", "owner-b") is False
    assert session_manager.get_history("shared-id", "owner-a")[0]["content"] == "private question"
    assert session_manager.delete_session("shared-id", "owner-a") is True
    engine.dispose()
