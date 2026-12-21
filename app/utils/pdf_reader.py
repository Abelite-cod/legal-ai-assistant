"""Bounded, direct PDF text extraction without optional loader integrations."""
from pathlib import Path

from pypdf import PdfReader

MAX_PDF_PAGES = 500


def load_pdf_pages(file_path: str | Path, max_pages: int = MAX_PDF_PAGES) -> list[tuple[int, str]]:
    try:
        reader = PdfReader(str(file_path), strict=True)
        page_count = len(reader.pages)
        if page_count > max_pages:
            raise ValueError(f"PDF exceeds the {max_pages}-page limit.")
        return [(index, page.extract_text() or "") for index, page in enumerate(reader.pages)]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("PDF could not be read. Upload a valid, unencrypted PDF.") from exc
