from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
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
