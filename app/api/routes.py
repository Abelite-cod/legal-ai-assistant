from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from app.models.schemas import (
    AskRequest, AskResponse,
    AnalyseRequest,
    GenerateRequest,
    JURISDICTIONS
)
from app.services.rag_service import GeminiRAGService
from app.services.risk_analyser import analyse_contract_risks
from app.services.doc_generator import generate_legal_document, DOCUMENT_TYPES
from app.utils.session_manager import get_history, get_session_messages, add_message, get_all_sessions, delete_session
from app.utils.auth import bearer, current_user, register_user, login_user, revoke_token
from app.utils.document_access import ensure_owned_document
from app.utils.rate_limit import enforce_rate_limit
from app.models.db_models import User
from app.models.db_models import LegalDocument
from app.db import SessionLocal
from pathlib import Path
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials
import json
import hashlib

router = APIRouter()
rag_service = GeminiRAGService()


class AuthPayload(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=1024)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value):
        value = value.strip()
        if "@" not in value or value.startswith("@") or value.endswith("@"):
            raise ValueError("A valid email address is required.")
        return value


@router.post("/auth/register")
async def auth_register(payload: AuthPayload):
    key = hashlib.sha256(payload.email.casefold().encode()).hexdigest()
    enforce_rate_limit(f"register:{key}", 3, 60 * 60)
    return await run_in_threadpool(register_user, payload.email, payload.password)


@router.post("/auth/login")
async def auth_login(payload: AuthPayload):
    key = hashlib.sha256(payload.email.casefold().encode()).hexdigest()
    enforce_rate_limit(f"login:{key}", 5, 15 * 60)
    return await run_in_threadpool(login_user, payload.email, payload.password)


@router.post("/auth/logout")
async def auth_logout(
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
    user: User = Depends(current_user)
):
    await run_in_threadpool(revoke_token, credentials.credentials)
    return {"status": "signed_out"}


def get_rag_service():
    return rag_service


@router.get("/documents")
async def list_documents(user: User = Depends(current_user)):
    db = SessionLocal()
    try:
        rows = db.query(LegalDocument).filter_by(owner_id=user.id).order_by(LegalDocument.created_at.desc()).all()
        return {"documents": [{"id": d.id, "filename": d.filename, "status": d.status,
                               "created_at": d.created_at.isoformat()} for d in rows]}
    finally:
        db.close()


@router.delete("/documents/{document_id}")
async def remove_document(document_id: str, user: User = Depends(current_user)):
    db = SessionLocal()
    try:
        doc = db.query(LegalDocument).filter_by(id=document_id, owner_id=user.id).first()
        if doc is None:
            raise HTTPException(404, "Document not found.")
        await run_in_threadpool(rag_service.delete_document_chunks, doc.id, user.id)
        Path(doc.storage_path).unlink(missing_ok=True)
        db.delete(doc)
        db.commit()
        rag_service.cache.clear()
        from app.services.retriever import reset_bm25
        reset_bm25()
        return {"status": "deleted", "document_id": document_id}
    finally:
        db.close()


# ─────────────────────────────────────────
# HEALTH CHECK
# ─────────────────────────────────────────
@router.get("/health")
async def health_check():
    return {"status": "ok"}


# ─────────────────────────────────────────
# JURISDICTIONS LIST
# ─────────────────────────────────────────
@router.get("/jurisdictions")
async def list_jurisdictions():
    return {"jurisdictions": JURISDICTIONS}


# ─────────────────────────────────────────
# DOCUMENT TYPES LIST
# ─────────────────────────────────────────
@router.get("/document_types")
async def list_document_types():
    return {"document_types": DOCUMENT_TYPES}


# ─────────────────────────────────────────
# PDF UPLOAD
# ─────────────────────────────────────────
@router.post("/upload_pdf")
async def upload_pdf(
    file: UploadFile = File(...),
    rag_service: GeminiRAGService = Depends(get_rag_service),
    user: User = Depends(current_user)
):
    enforce_rate_limit(f"{user.id}:upload", 8, 60 * 60)
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        indexed = await rag_service.upload_pdf(file, user.id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "status": "success",
        "document_id": indexed["id"],
        "filename": indexed["filename"],
        "message": "Document indexed. You can now ask questions, analyse risks, or generate documents."
    }


# ─────────────────────────────────────────
# ASK (non-streaming fallback)
# ─────────────────────────────────────────
@router.post("/ask", response_model=AskResponse)
async def ask_endpoint(
    request: AskRequest,
    rag_service: GeminiRAGService = Depends(get_rag_service),
    user: User = Depends(current_user)
):
    enforce_rate_limit(f"{user.id}:ask", 30, 60)
    session_id = request.session_id
    question = request.question.strip()
    jurisdiction = request.jurisdiction or "General"

    if not session_id or not question:
        raise HTTPException(status_code=400, detail="Missing session_id or question.")
    await run_in_threadpool(ensure_owned_document, request.document_id, user.id)

    history = (await run_in_threadpool(get_history, session_id, user.id))[-6:]
    await run_in_threadpool(add_message, session_id, user.id, "user", question)

    try:
        result = await run_in_threadpool(
            rag_service.ask_question,
            question=question,
            history=history,
            jurisdiction=jurisdiction,
            owner_id=user.id,
            document_id=request.document_id
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        err_str = str(e)
        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
            raise HTTPException(status_code=429, detail="Rate limited. Please wait and try again.")
        raise HTTPException(status_code=500, detail="An unexpected error occurred.")

    await run_in_threadpool(add_message, session_id, user.id, "assistant", result["answer"], sources=result.get("sources", []))
    return result


# ─────────────────────────────────────────
# STREAMING ASK
# ─────────────────────────────────────────
@router.post("/ask/stream")
async def ask_stream(
    request: AskRequest,
    rag_service: GeminiRAGService = Depends(get_rag_service),
    user: User = Depends(current_user)
):
    enforce_rate_limit(f"{user.id}:stream", 30, 60)
    session_id = request.session_id
    question = request.question.strip()
    jurisdiction = request.jurisdiction or "General"

    if not session_id or not question:
        raise HTTPException(status_code=400, detail="Missing session_id or question.")
    await run_in_threadpool(ensure_owned_document, request.document_id, user.id)

    history = (await run_in_threadpool(get_history, session_id, user.id))[-6:]
    await run_in_threadpool(add_message, session_id, user.id, "user", question)

    async def event_stream():
        full_answer = ""
        sources = []
        try:
            async for chunk in iterate_in_threadpool(rag_service.ask_question_stream(
                question=question,
                history=history,
                jurisdiction=jurisdiction,
                owner_id=user.id,
                document_id=request.document_id
            )):
                if chunk.startswith("\n\nSource references: "):
                    sources = json.loads(chunk.split(": ", 1)[1])
                    continue
                if chunk.startswith("\n\nSources: "):
                    sources = [item.strip() for item in chunk.split(": ", 1)[1].split("; ") if item.strip()]
                    continue
                full_answer += chunk
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"

            yield f"data: {json.dumps({'done': True, 'sources': sources})}\n\n"
            await run_in_threadpool(add_message, session_id, user.id, "assistant", full_answer, sources=sources)

        except Exception as e:
            err = str(e)
            if "429" in err or "RESOURCE_EXHAUSTED" in err:
                yield f"data: {json.dumps({'error': 'Rate limited. Please wait and try again.'})}\n\n"
            else:
                yield f"data: {json.dumps({'error': 'An error occurred. Please try again.'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


# ─────────────────────────────────────────
# CONTRACT RISK ANALYSER
# ─────────────────────────────────────────
@router.post("/analyse")
async def analyse_contract(
    request: AnalyseRequest,
    rag_service: GeminiRAGService = Depends(get_rag_service),
    user: User = Depends(current_user)
):
    enforce_rate_limit(f"{user.id}:analyse", 5, 60 * 60)
    """Analyse the uploaded document for risky clauses."""
    if not request.document_id:
        raise HTTPException(status_code=400, detail="Select a document before running risk analysis.")
    try:
        # Never combine separate uploads in a single contract risk report.
        await run_in_threadpool(ensure_owned_document, request.document_id, user.id)
        scope = {"$and": [{"owner_id": user.id}, {"document_id": request.document_id}]}
        data = await run_in_threadpool(rag_service.get_document_chunks, scope)
        if not data.get("documents"):
            raise HTTPException(status_code=400, detail="Document is empty or could not be read.")

        # Bound cost while scanning multiple windows across the selected document.
        full_text = "\n".join(data["documents"])

        result = await run_in_threadpool(
            analyse_contract_risks,
            llm=await run_in_threadpool(lambda: rag_service.llm),
            context=full_text,
            jurisdiction=request.jurisdiction or "General"
        )

        # Post result as a chat message
        risk_count = len(result["risks"])
        high_risks = [r for r in result["risks"] if r["level"] == "HIGH"]
        status_label = "complete" if result.get("analysis_status") == "complete" else "incomplete; manual review required"
        summary_msg = f"Contract Risk Analysis {status_label}. Found {risk_count} structured issue(s)"
        if high_risks:
            summary_msg += f" including {len(high_risks)} HIGH risk clause(s)"
        summary_msg += f". Jurisdiction: {result['jurisdiction']}."
        if result.get("coverage", {}).get("truncated"):
            summary_msg += " Only part of the indexed text was analysed. Review the remainder manually."
        await run_in_threadpool(add_message, request.session_id, user.id, "assistant", summary_msg)

        return result

    except HTTPException:
        raise
    except Exception as e:
        err = str(e)
        if "429" in err or "RESOURCE_EXHAUSTED" in err:
            raise HTTPException(status_code=429, detail="Rate limited. Please wait and try again.")
        raise HTTPException(status_code=500, detail="Analysis failed unexpectedly. Please try again.")


# ─────────────────────────────────────────
# LEGAL DOCUMENT GENERATOR
# ─────────────────────────────────────────
@router.post("/generate")
async def generate_document(
    request: GenerateRequest,
    rag_service: GeminiRAGService = Depends(get_rag_service),
    user: User = Depends(current_user)
):
    enforce_rate_limit(f"{user.id}:generate", 10, 60 * 60)
    """Generate a legal document from a template."""
    if not request.document_type or not request.details:
        raise HTTPException(status_code=400, detail="document_type and details are required.")
    if request.document_type not in DOCUMENT_TYPES:
        raise HTTPException(status_code=422, detail="Unsupported document type.")
    if request.jurisdiction not in JURISDICTIONS:
        raise HTTPException(status_code=422, detail="Unsupported jurisdiction.")

    try:
        document = await run_in_threadpool(
            generate_legal_document,
            llm=await run_in_threadpool(lambda: rag_service.llm),
            document_type=request.document_type,
            details=request.details,
            jurisdiction=request.jurisdiction or "General"
        )

        await run_in_threadpool(
            add_message,
            request.session_id, user.id, "assistant",
            f"Generated {request.document_type} ({request.jurisdiction}). Document is ready to copy or download."
        )

        return {
            "document": document,
            "document_type": request.document_type,
            "jurisdiction": request.jurisdiction or "General"
        }

    except Exception as e:
        err = str(e)
        if "429" in err or "RESOURCE_EXHAUSTED" in err:
            raise HTTPException(status_code=429, detail="Rate limited. Please wait and try again.")
        raise HTTPException(status_code=500, detail="Generation failed unexpectedly. Please try again.")


# ─────────────────────────────────────────
# SESSIONS
# ─────────────────────────────────────────
@router.get("/sessions")
async def list_sessions(user: User = Depends(current_user)):
    sessions = await run_in_threadpool(get_all_sessions, user.id)
    return {"sessions": sessions, "total": len(sessions)}


@router.get("/sessions/{session_id}")
async def read_session(session_id: str, user: User = Depends(current_user)):
    messages = await run_in_threadpool(get_session_messages, session_id, user.id)
    if messages is None:
        raise HTTPException(404, "Session not found.")
    return {"session_id": session_id, "messages": messages}


@router.delete("/sessions/{session_id}")
async def remove_session(session_id: str, user: User = Depends(current_user)):
    deleted = await run_in_threadpool(delete_session, session_id, user.id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return {"status": "deleted", "session_id": session_id}
