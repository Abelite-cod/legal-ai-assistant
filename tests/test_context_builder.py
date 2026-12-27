from types import SimpleNamespace

from app.services.context_builder import build_context


def test_context_builder_returns_page_aware_source_reference():
    document = SimpleNamespace(
        page_content="The payment is due within thirty days.",
        metadata={
            "source_name": "sample-contract.pdf",
            "document_id": "document-123",
            "page": 2,
        },
    )

    context, sources = build_context([document])

    assert "The payment is due within thirty days." in context
    assert sources == [{
        "label": "sample-contract.pdf — page 3",
        "document_id": "document-123",
        "page": 3,
        "excerpt": "The payment is due within thirty days.",
    }]
