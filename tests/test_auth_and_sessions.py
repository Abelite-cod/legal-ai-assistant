import pytest
import asyncio
import io
import uuid
from fastapi import UploadFile
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

from app.db import Base, initialize_database
from app.models.db_models import Conversation, Message
from app.models.db_models import LegalDocument, User
from app.models.schemas import AskRequest
from app.utils import auth, session_manager
from app.storage import pdf_storage
from app.utils import rate_limit
from app.utils import document_access
from app.utils.upload_limits import UploadBodyLimitMiddleware
from app.services.risk_output import deduplicate_risks, parse_risks
from app.services import retriever
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials


def test_auth_password_hash_and_signed_token(monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "x" * 48)
    stored = auth._password_hash("a-long-password-123")
    assert auth._check_password("a-long-password-123", stored)
    assert not auth._check_password("wrong-password", stored)

    token = auth._issue_token("user-123")
    assert auth._decode_token(token) == "user-123"
    with pytest.raises(Exception):
        auth._decode_token(token + "tampered")


def test_auth_secret_is_created_once_in_persistent_data_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    first = auth._secret()
    second = auth._secret()
    assert len(first) >= 32
    assert first == second
    assert (tmp_path / ".auth_secret_key").exists()
    token = auth._issue_token("persisted-user")
    assert auth._decode_token(token) == "persisted-user"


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
    auth.revoke_token(created["access_token"])
    with pytest.raises(HTTPException) as revoked_error:
        auth.current_user(HTTPAuthorizationCredentials(scheme="Bearer", credentials=created["access_token"]))
    assert revoked_error.value.status_code == 401
    assert auth._decode_token(signed_in["access_token"])  # another login remains valid

    checked_hashes = []
    monkeypatch.setattr(auth, "_check_password", lambda password, encoded: checked_hashes.append(encoded) or False)
    with pytest.raises(HTTPException) as error:
        auth.login_user("unknown@example.com", "wrong-password")
    assert error.value.status_code == 401
    assert checked_hashes == [auth._DUMMY_PASSWORD_HASH]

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


def test_pdf_upload_uses_generated_owner_scoped_path(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_storage, "PDF_DIR", tmp_path / "private-pdfs")
    owner_id = str(uuid.uuid4())
    upload = UploadFile(filename="../../private.pdf", file=io.BytesIO(b"%PDF-1.7\nlegal text"))
    stored = asyncio.run(pdf_storage.store_pdf(upload, owner_id, str(uuid.uuid4())))
    assert stored.exists()
    assert stored.parent.name == uuid.UUID(owner_id).hex
    assert stored.name != "private.pdf"


def test_pdf_upload_rejects_invalid_signature_and_cleans_file(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_storage, "PDF_DIR", tmp_path / "private-pdfs")
    upload = UploadFile(filename="fake.pdf", file=io.BytesIO(b"not a pdf"))
    with pytest.raises(ValueError, match="signature"):
        asyncio.run(pdf_storage.store_pdf(upload, str(uuid.uuid4()), str(uuid.uuid4())))
    assert not list((tmp_path / "private-pdfs").rglob("*.pdf"))


def test_rate_limit_rejects_excess_requests():
    rate_limit.reset_rate_limits()


def test_rate_limit_bounds_distinct_bucket_growth(monkeypatch):
    rate_limit.reset_rate_limits()
    monkeypatch.setattr(rate_limit, "MAX_RATE_LIMIT_BUCKETS", 1)
    rate_limit.enforce_rate_limit("first-key", 5, 60)
    with pytest.raises(HTTPException) as error:
        rate_limit.enforce_rate_limit("attacker-controlled-second-key", 5, 60)
    assert error.value.status_code == 429
    assert len(rate_limit._requests) == 1
    rate_limit.reset_rate_limits()


def test_vector_retrieval_enforces_owner_and_document_scope_if_backend_ignores_filter(monkeypatch):
    class TestDocument:
        def __init__(self, page_content, metadata):
            self.page_content = page_content
            self.metadata = metadata

    class UnreliableVectorStore:
        def similarity_search(self, query, k, filter):
            return [
                TestDocument(page_content="selected contract", metadata={"owner_id": "owner-a", "document_id": "doc-a"}),
                TestDocument(page_content="other contract same owner", metadata={"owner_id": "owner-a", "document_id": "doc-b"}),
                TestDocument(page_content="private to owner-b", metadata={"owner_id": "owner-b", "document_id": "doc-b"}),
                TestDocument(page_content="same doc id different owner", metadata={"owner_id": "owner-b", "document_id": "doc-a"}),
            ]

        def get(self, where):
            return {"documents": [], "metadatas": []}

    monkeypatch.setattr(retriever, "bm25_index", {})
    results = retriever.hybrid_retrieve("contract", UnreliableVectorStore(), owner_id="owner-a", document_id="doc-a")
    assert [doc.page_content for doc in results] == ["selected contract"]
    rate_limit.enforce_rate_limit("test-account", 1, 60)
    with pytest.raises(HTTPException) as error:
        rate_limit.enforce_rate_limit("test-account", 1, 60)
    assert error.value.status_code == 429
    rate_limit.reset_rate_limits()


def test_conversation_history_and_delete_are_owner_scoped(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'sessions.db'}")
    Base.metadata.create_all(bind=engine)
    test_session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    monkeypatch.setattr(session_manager, "SessionLocal", test_session_factory)

    session_manager.add_message("shared-id", "owner-a", "user", "private question")
    session_manager.add_message("shared-id", "owner-a", "assistant", "answer", sources=["Contract.pdf — page 2"])
    assert session_manager.get_history("shared-id", "owner-a")[0]["content"] == "private question"
    assert session_manager.get_history("shared-id", "owner-b") == []
    assert session_manager.get_session_messages("shared-id", "owner-b") is None
    assert session_manager.get_session_messages("shared-id", "owner-a")[1]["sources"] == ["Contract.pdf — page 2"]
    assert session_manager.delete_session("shared-id", "owner-b") is False
    assert session_manager.get_history("shared-id", "owner-a")[0]["content"] == "private question"
    assert session_manager.delete_session("shared-id", "owner-a") is True
    engine.dispose()


def test_document_access_returns_not_found_for_another_owner(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'documents.db'}")
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    monkeypatch.setattr(document_access, "SessionLocal", factory)
    db = factory()
    try:
        db.add(LegalDocument(id="doc-owned-by-a", owner_id="owner-a", filename="contract.pdf",
                             storage_path="private/contract.pdf", status="ready"))
        db.commit()
    finally:
        db.close()

    document_access.ensure_owned_document("doc-owned-by-a", "owner-a")
    with pytest.raises(HTTPException) as error:
        document_access.ensure_owned_document("doc-owned-by-a", "owner-b")
    assert error.value.status_code == 404
    engine.dispose()


def test_upload_body_limit_rejects_chunked_body_before_full_parse():
    async def consume_request(scope, receive, send):
        while True:
            message = await receive()
            if not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def exercise():
        messages = iter([
            {"type": "http.request", "body": b"12345", "more_body": True},
            {"type": "http.request", "body": b"67890", "more_body": False},
        ])
        responses = []
        async def capture(message):
            responses.append(message)

        middleware = UploadBodyLimitMiddleware(consume_request, max_bytes=8)
        await middleware(
            {"type": "http", "path": "/upload_pdf", "method": "POST", "headers": []},
            lambda: asyncio.sleep(0, result=next(messages)),
            capture,
        )
        return responses

    responses = asyncio.run(exercise())
    assert responses[0]["status"] == 413


def test_risk_parser_rejects_malformed_findings_and_bounds_fields():
    raw = "\n".join([
        "RISK: Liability | LEVEL: high | EXPLANATION: Cap is missing. | PHRASE: 'any and all losses | without limit'",
        "RISK: Unknown | LEVEL: CRITICAL | EXPLANATION: Invalid level. | PHRASE: text",
        "RISK: Termination | LEVEL: LOW | EXPLANATION: | PHRASE: text",
        f"RISK: {'x' * 200} | LEVEL: MEDIUM | EXPLANATION: {'y' * 1000} | PHRASE: {'z' * 700}",
    ])
    parsed = parse_risks(raw)
    assert len(parsed) == 2
    assert parsed[0]["level"] == "HIGH"
    assert parsed[0]["phrase"] == "'any and all losses | without limit'"
    assert len(parsed[1]["clause_type"]) == 120
    assert len(parsed[1]["explanation"]) == 800
    assert len(parsed[1]["phrase"]) == 500


def test_risk_deduplication_keeps_a_valid_finding_once():
    finding = {"clause_type": "Liability", "level": "HIGH", "explanation": "No cap.", "phrase": "all losses"}
    same_finding = {**finding, "level": "MEDIUM"}
    assert deduplicate_risks([finding, same_finding]) == [finding]


def test_database_initializer_upgrades_legacy_conversations(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE conversations (id VARCHAR PRIMARY KEY, session_id VARCHAR, created_at DATETIME)"
        )
        connection.exec_driver_sql(
            "CREATE TABLE messages (id VARCHAR PRIMARY KEY, conversation_id VARCHAR, role VARCHAR, content TEXT, created_at DATETIME)"
        )
        connection.exec_driver_sql(
            "INSERT INTO conversations (id, session_id, created_at) VALUES ('legacy', 'legacy-session', CURRENT_TIMESTAMP)"
        )
        connection.exec_driver_sql(
            "INSERT INTO messages (id, conversation_id, role, content, created_at) VALUES ('legacy-message', 'legacy', 'user', 'kept', CURRENT_TIMESTAMP)"
        )
    initialize_database(engine)
    initialize_database(engine)
    inspector = inspect(engine)
    columns = {column["name"] for column in inspector.get_columns("conversations")}
    indexes = {index["name"] for index in inspector.get_indexes("conversations")}
    assert "owner_id" in columns
    assert "ix_conversations_owner_id" in indexes
    with engine.connect() as connection:
        legacy_message = connection.exec_driver_sql("SELECT content, sources FROM messages WHERE id='legacy-message'").one()
        assert legacy_message == ("kept", "[]")
    engine.dispose()
