"""Minimal token authentication using only the Python standard library."""
import base64
import hashlib
import hmac
import os
import secrets
import time
import uuid

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.exc import IntegrityError

from app.db import SessionLocal
from app.models.db_models import User

bearer = HTTPBearer(auto_error=False)
TOKEN_TTL_SECONDS = 60 * 60 * 12


def _secret():
    value = os.getenv("AUTH_SECRET_KEY")
    if not value or len(value.encode()) < 32:
        raise HTTPException(503, "Authentication requires an AUTH_SECRET_KEY of at least 32 bytes.")
    return value.encode()


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


def _password_hash(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    derived = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{_b64(salt)}.{_b64(derived)}"


def _check_password(password: str, encoded: str) -> bool:
    try:
        salt_s, expected = encoded.split(".", 1)
        actual = _password_hash(password, base64.urlsafe_b64decode(salt_s + "==")).split(".", 1)[1]
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def _issue_token(user_id: str) -> str:
    payload = f"{user_id}:{int(time.time()) + TOKEN_TTL_SECONDS}".encode()
    body = _b64(payload)
    signature = _b64(hmac.new(_secret(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{signature}"


def _decode_token(token: str) -> str:
    try:
        body, signature = token.split(".", 1)
        expected = _b64(hmac.new(_secret(), body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            raise ValueError
        user_id, expiry = base64.urlsafe_b64decode(body + "==").decode().split(":", 1)
        if int(expiry) < int(time.time()):
            raise ValueError
        return user_id
    except Exception as exc:
        raise HTTPException(401, "Invalid or expired authentication token.") from exc


def register_user(email: str, password: str):
    normalized = email.strip().lower()
    if len(password) < 12:
        raise HTTPException(422, "Password must contain at least 12 characters.")
    db = SessionLocal()
    try:
        user = User(id=str(uuid.uuid4()), email=normalized, password_hash=_password_hash(password))
        db.add(user)
        db.commit()
        db.refresh(user)
        return {"access_token": _issue_token(user.id), "token_type": "bearer", "email": user.email}
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "An account with that email already exists.") from exc
    finally:
        db.close()


def login_user(email: str, password: str):
    db = SessionLocal()
    try:
        user = db.query(User).filter_by(email=email.strip().lower()).first()
        if not user or not _check_password(password, user.password_hash):
            raise HTTPException(401, "Email or password is incorrect.")
        return {"access_token": _issue_token(user.id), "token_type": "bearer", "email": user.email}
    finally:
        db.close()


def current_user(credentials: HTTPAuthorizationCredentials = Depends(bearer)):
    if credentials is None:
        raise HTTPException(401, "Authentication required.", headers={"WWW-Authenticate": "Bearer"})
    user_id = _decode_token(credentials.credentials)
    db = SessionLocal()
    try:
        user = db.query(User).filter_by(id=user_id).first()
        if user is None:
            raise HTTPException(401, "Account no longer exists.")
        return user
    finally:
        db.close()
