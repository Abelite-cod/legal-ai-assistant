from sqlalchemy import create_engine, inspect, Index
from sqlalchemy.orm import sessionmaker, declarative_base
import os

# Fallback to SQLite so the app never crashes on missing DATABASE_URL
DATA_DIR = os.getenv("DATA_DIR", "data")
os.makedirs(DATA_DIR, exist_ok=True)
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{os.path.join(DATA_DIR, 'legal_ai.db')}")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def initialize_database(target_engine=None):
    """Create current tables and apply the additive ownership migration."""
    target_engine = target_engine or engine
    # Import to register all declarative models before create_all.
    from app.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=target_engine)
    inspector = inspect(target_engine)
    column_names = {column["name"] for column in inspector.get_columns("conversations")}
    if "owner_id" not in column_names:
        with target_engine.begin() as connection:
            connection.exec_driver_sql("ALTER TABLE conversations ADD COLUMN owner_id VARCHAR")
    Index("ix_conversations_owner_id", db_models.Conversation.__table__.c.owner_id).create(
        bind=target_engine, checkfirst=True
    )
    message_columns = {column["name"] for column in inspect(target_engine).get_columns("messages")}
    if "sources" not in message_columns:
        with target_engine.begin() as connection:
            connection.exec_driver_sql("ALTER TABLE messages ADD COLUMN sources TEXT NOT NULL DEFAULT '[]'")
