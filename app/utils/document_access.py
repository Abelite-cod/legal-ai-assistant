from fastapi import HTTPException

from app.db import SessionLocal
from app.models.db_models import LegalDocument


def ensure_owned_document(document_id: str | None, user_id: str):
    if not document_id:
        return
    db = SessionLocal()
    try:
        if not db.query(LegalDocument.id).filter_by(id=document_id, owner_id=user_id).first():
            raise HTTPException(404, "Document not found.")
    finally:
        db.close()
