from pypdf import PdfWriter
import pytest

from app.utils.pdf_reader import load_pdf_pages


def test_load_pdf_pages_rejects_page_limit(tmp_path):
    pdf_path = tmp_path / "two-pages.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.add_blank_page(width=72, height=72)
    with pdf_path.open("wb") as pdf_file:
        writer.write(pdf_file)

    with pytest.raises(ValueError, match="1-page limit"):
        load_pdf_pages(pdf_path, max_pages=1)


def test_load_pdf_pages_rejects_invalid_pdf(tmp_path):
    pdf_path = tmp_path / "invalid.pdf"
    pdf_path.write_bytes(b"not a PDF")

    with pytest.raises(ValueError, match="valid, unencrypted PDF"):
        load_pdf_pages(pdf_path)
