def build_context(docs, max_chars=2000):
    context = ""
    sources = []

    for doc in docs:
        text = doc.page_content

        if len(context) + len(text) > max_chars:
            break

        context += text + "\n\n"

        meta = doc.metadata or {}
        page = meta.get("page", "Unknown")
        name = meta.get("source_name", "Uploaded document")
        label = f"{name} — page {int(page) + 1 if isinstance(page, int) else page}"
        reference = {"label": label, "document_id": meta.get("document_id"),
                     "page": page + 1 if isinstance(page, int) else None, "excerpt": text}
        if not any(source["label"] == label and source["document_id"] == reference["document_id"] for source in sources):
            sources.append(reference)
        context += f"[Source: {label}]\n"

    return context.strip(), sources
