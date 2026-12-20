from threading import RLock

bm25_index = {}
_reranker = None  # lazy-loaded — avoids slow startup
_index_lock = RLock()


def _get_reranker():
    global _reranker
    if _reranker is None:
        from app.services.reranker import Reranker
        _reranker = Reranker()
    return _reranker


def reset_bm25():
    global bm25_index
    with _index_lock:
        bm25_index = {}


def hybrid_retrieve(query, vectorstore, k=3, owner_id="", document_id=None):
    global bm25_index

    if vectorstore is None:
        return []

    # Vector search
    scope = {"owner_id": owner_id} if owner_id else None
    if document_id:
        scope = {"$and": [{"owner_id": owner_id}, {"document_id": document_id}]} if owner_id else {"document_id": document_id}
    vector_results = vectorstore.similarity_search(query, k=3, filter=scope)
    # Enforce the tenant boundary again in application code. Vector stores should
    # apply `filter`, but a backend/version mismatch must fail closed.
    if owner_id:
        vector_results = [d for d in vector_results if (d.metadata or {}).get("owner_id") == owner_id]
    if document_id:
        vector_results = [d for d in vector_results if (d.metadata or {}).get("document_id") == document_id]

    # Lazy BM25 init
    index_key = f"{owner_id}:{document_id or '*'}" or "__legacy__"
    with _index_lock:
        if index_key not in bm25_index:
            data = vectorstore.get(where=scope) if scope else vectorstore.get()
            if data["documents"]:
                from langchain_core.documents import Document
                from app.services.bm25_index import BM25Index
                docs = [
                    Document(page_content=doc, metadata=meta)
                    for doc, meta in zip(data["documents"], data["metadatas"])
                ]
                bm25_index[index_key] = BM25Index(docs)
            else:
                bm25_index[index_key] = None
        current_index = bm25_index[index_key]

    bm25_results = current_index.search(query, k=2) if current_index else []
    if owner_id:
        bm25_results = [d for d in bm25_results if (d.metadata or {}).get("owner_id") == owner_id]
    if document_id:
        bm25_results = [d for d in bm25_results if (d.metadata or {}).get("document_id") == document_id]

    # Dedupe
    seen = set()
    combined = []
    for doc in vector_results + bm25_results:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            combined.append(doc)

    # Only rerank if we have more than 3 results
    if len(combined) > 3:
        combined = _get_reranker().rerank(query, combined, top_k=3)

    return combined[:3]
