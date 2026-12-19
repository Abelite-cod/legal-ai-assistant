from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi import HTTPException, Request
from sqlalchemy import text
import logging
import time
import uuid
import os

from app.api import routes
from app.db import engine, Base
from app.models.db_models import Conversation, Message, User

# Create DB tables
Base.metadata.create_all(bind=engine)

# Minimal additive migration for installations created before account ownership.
with engine.begin() as connection:
    if engine.dialect.name == "sqlite":
        columns = {row[1] for row in connection.exec_driver_sql("PRAGMA table_info(conversations)")}
        if "owner_id" not in columns:
            connection.exec_driver_sql("ALTER TABLE conversations ADD COLUMN owner_id VARCHAR")
            connection.exec_driver_sql("CREATE INDEX IF NOT EXISTS ix_conversations_owner_id ON conversations (owner_id)")

# Initialize app
app = FastAPI(
    title="Legal AI Assistant",
    description="Conversational Legal Assistant with RAG + Gemini",
    version="1.0.0"
)

_audit_logger = logging.getLogger("legal_ai.http")


@app.middleware("http")
async def request_observability(request: Request, call_next):
    request_id = uuid.uuid4().hex
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        route = request.scope.get("route")
        route_template = getattr(route, "path", "unmatched")
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        _audit_logger.info(
            "http_request request_id=%s method=%s route=%s status=%s duration_ms=%s",
            request_id, request.method, route_template, status_code, elapsed_ms
        )

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(routes.router)


@app.get("/ready", include_in_schema=False)
async def readiness_check():
    if len(os.getenv("AUTH_SECRET_KEY", "").encode()) < 32:
        raise HTTPException(status_code=503, detail="Authentication is not configured.")
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database is unavailable.") from exc
    return {"status": "ready"}

# Serve static files (PWA manifest, service worker, icons)
_static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")

# Serve service worker at root scope (required for PWA)
@app.get("/sw.js", include_in_schema=False)
async def serve_sw():
    return FileResponse(
        os.path.join(os.path.dirname(__file__), "static", "sw.js"),
        media_type="application/javascript"
    )

# Serve the frontend HTML at root
@app.get("/", include_in_schema=False)
async def serve_frontend():
    return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"))
