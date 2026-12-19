import os
import uuid
from pathlib import Path
from fastapi import UploadFile

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
PDF_DIR = DATA_DIR / "pdfs"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
PDF_DIR.mkdir(parents=True, exist_ok=True)

async def store_pdf(file: UploadFile, owner_id: str, document_id: str):
    safe_owner = uuid.UUID(owner_id).hex
    owner_dir = PDF_DIR / safe_owner
    owner_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(owner_dir, 0o700)
    except OSError:
        pass
    path = owner_dir / f"{uuid.UUID(document_id).hex}.pdf"
    size = 0
    try:
        with path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise ValueError("PDF exceeds the 20 MB limit.")
                if size == len(chunk) and not chunk.startswith(b"%PDF-"):
                    raise ValueError("File does not have a valid PDF signature.")
                out.write(chunk)
        if size == 0:
            raise ValueError("PDF is empty.")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return path
    except Exception:
        path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
