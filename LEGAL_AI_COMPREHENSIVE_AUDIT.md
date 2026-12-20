# Legal AI Assistant — Comprehensive Audit

## Follow-up implementation (2026-12-19)

After the initial audit, the code now includes basic email/password registration and login, signed expiring bearer tokens, owner-scoped conversation storage and retrieval, owner metadata filters in Chroma/BM25, generated per-owner PDF paths with a size/signature check, narrower CORS defaults, configurable persistent data paths, request field limits, safer source labels, reduced legal-answer confidence, citation non-fabrication instructions, a visible legal-information disclaimer, and a frontend sign-in/create-account flow. Render config now points its persistent disk at the application data paths. The README no longer describes the project as production-ready.

Direct legal answers now carry a deterministic statement that no authoritative legal source was checked. Generated documents append a fixed lawyer-review notice, and the risk-analysis screen warns that automated issue spotting may miss clauses.

The first pass was not runtime/security tested. The follow-up unit suite covers token/password behavior, account storage, schema jurisdiction validation, owner-scoped session history/deletion, generated upload paths, invalid PDF cleanup, and per-process rate limits. Nine unit tests pass. This does not establish production-grade authentication or isolation. Legacy vectors without owner metadata become inaccessible (fail closed); old conversations with null owner remain orphaned; and browser chat copies in LocalStorage are account-keyed but not encrypted server storage. The app accepts an environment `AUTH_SECRET_KEY` or creates one in `DATA_DIR`; production requires that directory to persist across restarts.

### Remaining gaps after the first implementation pass

- **P0:** No automated tests or adversarial security review; no login throttling, account recovery, email verification, session revocation, MFA, or independent token rotation. The custom auth implementation needs expert review before sensitive use.
- **P0:** No authoritative Nigerian or other jurisdiction legal corpus, no source authenticity/version checks, and no citation verification. LLM legal answers remain ungrounded; prompt instructions do not guarantee factual accuracy.
- **P0:** No threat-tested tenant isolation; a single shared Chroma store relies on metadata filters and needs isolation tests across retrieval, analysis, uploads, and concurrent operations. Existing unowned PDFs/vector chunks need a safe migration or deletion plan.
- **P1:** No document catalog, document-specific analysis selection, document list/delete/retention flow, upload processing status, OCR, malware scanning, or robust malformed-PDF/page-count limits.
- **P1:** Streaming and ordinary chat still use separate execution paths; SSE completion still supplies an empty source list, and document source text is appended into the answer. General legal mode still answers from the LLM alone.
- **P1:** Risk analysis still truncates to the first 6,000 characters, parses free-form output, and can mix a user's multiple PDFs. Generator templates are LLM-generated and not lawyer reviewed.
- **P1:** No migration framework; only an additive SQLite ownership-column migration was added. PostgreSQL driver/deployment support remains unproven.
- **P2:** No rate limiting, quotas, distributed job queue, nonblocking model execution, logging/metrics/tracing, dependency vulnerability scan, CI/CD, backup/restore proof, load testing, or measured SLO/cost profile.
- **P2:** Data at rest encryption, explicit retention/deletion policy, privacy disclosures for Gemini processing, and incident response are not implemented.
- **P3:** Multi-jurisdiction research workflows, authority conflict analysis, collaboration, billing/admin, feedback queues, and mature accessibility remain out of scope.

### Document workspace implementation (continued)

Uploads now create a per-user `LegalDocument` record with generated document ID, sanitized display name, processing state, and private storage path. Chunk metadata includes owner/document IDs. The authenticated API provides `GET /documents` and `DELETE /documents/{document_id}`; retrieval and risk analysis can be scoped to an owned document. The drawer lists documents, allows selection and deletion, and the current selection is sent with chat and risk-analysis requests. Uploads also reject over 500 extracted pages, and stored files/directories receive restrictive POSIX permissions where supported. Risk review now analyzes up to 60,000 extracted characters in windows and deduplicates parsed findings.

Streaming document Q&A now sends source labels in the SSE completion event, and the browser renders them with safe text nodes. New local `data/` content is excluded from Git and Docker build contexts.

The app also emits privacy-minimized request logs (request ID, route template, method, status, duration; no body, query, or client IP) and has a `/ready` endpoint checking required auth configuration and database connectivity. Docker, Render, and Railway health checks now use readiness. These checks are code-reviewed only; actual deployment health and logs were not exercised.

Authenticated chat, uploads, analysis, generation, and account creation/login now have process-local sliding-window limits. Non-streaming model work and PDF indexing are dispatched through the thread pool to avoid blocking the ASGI event loop; streaming model iteration remains synchronous and can still occupy the event loop. These in-memory limits do not coordinate across multiple worker processes or replicas.

Vectorstore and BM25 lazy initialization/index updates now use process-local locks. Persisted Chroma is loaded on document questions after process restart. Shared-store concurrency and restart behavior still need integration tests with the deployed Chroma version.

The startup schema initializer now applies the ownership-column/index migration through SQLAlchemy inspection and DDL for SQLite and other SQLAlchemy dialects, and an idempotent legacy-SQLite migration test passes. This is still a small hand-written migration, not a full Alembic history or a tested PostgreSQL migration.

The authenticated API now exposes an owner-checked session detail route. The browser merges server sessions into the drawer and fetches their messages on selection. Source labels are stored alongside assistant messages and restored with server history. The startup migration adds this source field to old message tables while retaining existing content; its legacy-data path is covered by a test.

Password hashing, login/account DB work, conversation persistence/listing/deletion, and document-ownership checks are dispatched through the thread pool. Full API integration and browser tests remain unavailable in this local environment because the LangChain, Chroma, sentence-transformers, and PDF runtime dependencies are not installed; the focused test suite uses the installed minimal dependencies.

These flows remain untested. Residual document limitations include no OCR for scanned PDFs, no antivirus scanner, ingestion occurs synchronously, and only the first 60,000 characters are included in risk review. Chroma deletion/cache invalidation and multi-user concurrency need integration tests. Document versioning, downloads, extraction previews, and retention policies remain absent.

The initial feature table and security/deployment sections below describe the state at the time of the original static audit. Read follow-up sections as the subsequent implementation delta. Nine unit tests have passed; no end-to-end, live Gemini, browser, deployment, load, or independent security tests have been run.

**Audit date:** 2026-12-19
**Scope:** Repository contents available at `C:\Users\USER\Desktop\legal-ai-assistant`. This is a static code/configuration audit plus safe, read-only checks. No application code or data was modified. No live deployment, external Gemini account, hosted database, or cloud dashboard was accessed.

## 1. Executive summary

This repository contains a single-process FastAPI application that serves a vanilla HTML/CSS/JS chat UI, accepts PDFs, stores conversations in SQLite, and calls Gemini through LangChain. It has a real document RAG path using Chroma, local sentence embeddings, vector search, BM25, and a cross-encoder reranker. Separate routes generate contract risk summaries and draft documents.

The README describes a broader, production-ready system than the code supports. The most serious gap is security: there is no user authentication or ownership model, session IDs are caller-selected, and session listing/deletion are global. Uploaded documents and the shared vector collection have no tenant isolation. CORS allows all origins with credentials. This is unsafe for confidential legal material.

Legal questions classified as ordinary legal questions bypass retrieval and go straight to Gemini with no verified authorities or citations. The RAG path is document-grounded in intent, but its answer citations are only deduplicated page labels, and streaming returns no sources. The system therefore does not provide verifiable legal research.

**Stage: Proof of Concept**, with some MVP-shaped features. It is not a production candidate. The central workflows exist, but trust, privacy, user isolation, verification, durability, and tests are not established.

## 2. Technology stack actually present

- Python 3.11 container; FastAPI 0.115.5, Uvicorn, Pydantic 2, SQLAlchemy 2.
- LangChain 0.3.x packages; Gemini through `langchain-google-genai`, model string `gemini-flash-lite-latest`.
- ChromaDB and `langchain-chroma`; local Hugging Face `all-MiniLM-L6-v2` embeddings.
- `rank-bm25` keyword retrieval and lazy `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking.
- PyPDFLoader/`pypdf`; RecursiveCharacterTextSplitter.
- SQLite by default; optional SQLAlchemy database URL shown in config.
- Single-file vanilla HTML/CSS/JS frontend; LocalStorage chat cache; PWA manifest and service worker.
- Docker deployment configs for Render and Railway. No frontend build system, migrations, CI workflow, or automated tests were found.

No LangGraph implementation was found. LangGraph is not listed in dependencies. README claims hybrid retrieval/reranking; those components do exist, but runtime quality and correctness are not demonstrated.

## 3. Architecture and application workflow

`app/main.py` constructs the FastAPI app, runs `Base.metadata.create_all` at import, configures permissive CORS, mounts static files, and serves `app/index.html`. `app/api/routes.py` creates one global `GeminiRAGService` instance.

- Chat UI sends to `POST /ask/stream` (or `/ask`) with a browser-generated session ID and selected jurisdiction.
- Route loads history from SQLAlchemy through `app/utils/session_manager.py`, saves the user message, then invokes the service.
- `app/services/intent_classifier.py` picks a rule-based route. Greetings return fixed text. General legal questions call Gemini directly. Document queries rewrite a query, retrieve from shared Chroma + BM25, optionally rerank, build a context, then call Gemini.
- `POST /upload_pdf` saves a file under `pdfs/`, loads pages, splits to 400-character chunks with 100 overlap, and adds chunks to the shared `chroma_db`.
- `POST /analyse` reads all Chroma documents and analyzes at most the first 6,000 characters. `POST /generate` asks Gemini to draft from caller details.
- SQLite stores conversations/messages. The browser also stores chat data in LocalStorage.
- Docker installs Python requirements and downloads embedding/reranker models at image build time, then starts Uvicorn.

## 4. Feature inventory

| Feature | Classification | Evidence / limits |
|---|---|---|
| Static chat UI and API | IMPLEMENTED BUT NOT VERIFIED | `app/index.html`, `app/main.py`; no browser/e2e check |
| Legal question generation | IMPLEMENTED BUT NOT VERIFIED | `rag_service.py`; direct Gemini generation, no authority retrieval |
| PDF upload and indexing | IMPLEMENTED BUT NOT VERIFIED | `routes.py`, `pdf_storage.py`, `rag_service.py`; unsafe filename/storage, no size/page validation |
| Document Q&A RAG | IMPLEMENTED BUT NOT VERIFIED | `retriever.py`, `context_builder.py`; no quality benchmark, shared corpus |
| Hybrid vector + BM25 retrieval | IMPLEMENTED BUT NOT VERIFIED | `retriever.py`; global in-memory BM25 cache, no proven persistence consistency |
| Cross-encoder reranking | IMPLEMENTED BUT NOT VERIFIED | `reranker.py`; lazy load, no evaluation |
| Streaming chat | PARTIALLY IMPLEMENTED | `/ask/stream`; SSE done event always contains empty sources |
| Conversation persistence | PARTIALLY IMPLEMENTED | SQLite history exists, but session IDs are unauthenticated and client-controlled |
| Conversation list/delete | PARTIALLY IMPLEMENTED | Global `/sessions` list/delete, no user access control |
| Contract risk analysis | PARTIALLY IMPLEMENTED | `risk_analyser.py`, route analyzes only first 6,000 chars; output parsed from free-form text |
| Legal document drafting | IMPLEMENTED BUT NOT VERIFIED | `doc_generator.py`; unrestricted document type/details and no legal review |
| User registration/login/logout/profile | NOT IMPLEMENTED | No user model, auth routes, password/JWT/OAuth |
| Document library/ownership/deletion | NOT IMPLEMENTED | No document records or management endpoints |
| Legal authority database/search | NOT IMPLEMENTED | No legislation/case-law ingestion or sources |
| Citation verification | NOT IMPLEMENTED | RAG sources are page labels; law-generation answers have no citations |
| Feedback/reporting/admin/usage tracking | NOT IMPLEMENTED | No implementation found |
| PWA shell | IMPLEMENTED BUT NOT VERIFIED | `static/manifest.json`, `static/sw.js`; offline and install behavior not exercised |

## 5. AI and RAG audit

### Verified implementation

PDF pages are parsed with PyPDFLoader, split to 400 characters with 100 overlap, embedded using MiniLM, and inserted into Chroma. Retrieval combines top 3 vector results and top 2 BM25 results, deduplicates by text, reranks only when there are more than three results, and returns up to three. Query rewriting is attempted. Context construction caps at 2,000 characters (the later 12,000-character trim does not expand that). Metadata supplies page numbers. Gemini receives a prompt instructing it to use only provided document context.

### Material weaknesses

- Intent classification controls grounding. Legal questions route directly to Gemini; wording must trigger document-query rules for the legal-document corpus to be used.
- No legal corpus of official legislation or case law is provisioned. Uploaded documents are user-provided and not authenticity-checked.
- No source document ID, title, filename, jurisdiction, version/effective date, or stable chunk ID is surfaced in citations. Page numbers alone are ambiguous.
- No citation-to-claim verification, entailment check, retrieval threshold, confidence calibration, or abstention test. “High” confidence is hard-coded for generated answers.
- The non-streaming answer cache key is MD5 of question/history and jurisdiction; it omits corpus/index version and user/document scope. It is process-local and has no invalidation except capacity eviction.
- Streaming duplicates a separate pipeline; it does not return sources and does not use the same cache. Its exceptions are handled only after the response starts.
- BM25 cache is global and reset after upload; concurrent upload/query behavior and multiple workers are unsafe. Chroma collection is global to the process/deployment.
- No validation of extracted text quality, scanned PDF OCR, page bounds, file size, malware, or prompt injection. Document text is untrusted prompt content.
- Risk analysis may omit most of a long contract and relies on free-form parsing; malformed or unexpected output silently loses risks.
- Conversation history is supplied to direct legal reasoning, but document Q&A context does not include conversation history.
- No LangGraph workflows exist. LangChain is used for model/document abstractions.

**Conclusion:** There is a functioning RAG-shaped implementation for uploaded documents, but it is not a verified legal research engine and cannot substantiate the README's claim of legal citations.

## 6. Legal intelligence and Nigerian law

Jurisdiction is a prompt string selected from a hard-coded list (`schemas.py`). For ordinary legal questions Gemini is asked to apply that jurisdiction and cite legislation, but the application has no legal sources to retrieve or validate those claims. Nigeria-specific legal authority coverage, source authenticity, amendments, commencement, repeals, court hierarchy, and conflict handling are absent. A model answer cannot be treated as current Nigerian legal research merely because the prompt names Nigeria.

Required for dependable research: ingest official Nigerian primary sources with provenance and effective dates; preserve source/version metadata; retrieval constrained by jurisdiction and date; provide links/sections; verify each cited proposition against retrieved text; detect conflicting/outdated authority; abstain when coverage is inadequate; maintain a lawyer-reviewed evaluation set; clearly distinguish general information from individualized advice.

## 7. Frontend and UX

The single-file UI includes chat, local session drawer, jurisdiction selection, upload, risk analysis, document generation, streaming, and PWA affordances (`app/index.html`). It has useful visible interaction paths but no frontend framework or test suite.

Risks and gaps: LocalStorage is not server-synchronized; session drawer fetches global session data; generated UI uses dynamic content and source labels; no authenticated user boundary; no dedicated document library, source viewer, citation interaction, feedback, or profile. Streaming source list is empty. Accessibility, keyboard/screen-reader behavior, mobile breakpoints, and actual PWA installation/offline behavior were not exercised. A single HTML file makes component-level maintenance and testing difficult. Visual/functional UI verification was not performed in a browser.

## 8. Backend and database

Endpoints in `app/api/routes.py`: `GET /health`, `GET /jurisdictions`, `GET /document_types`, `POST /upload_pdf`, `POST /ask`, `POST /ask/stream`, `POST /analyse`, `POST /generate`, `GET /sessions`, `DELETE /sessions/{session_id}`.

Schemas are basic Pydantic request models; there are no length/format limits or ownership checks. Error mapping is inconsistent; some raw exception fragments are returned by analysis/generation. The DB has Conversation and Message with UUID primary keys, but session_id is not unique, messages have no cascade configured at ORM level, and there are no users/documents/tenants or migrations. Tables are created at import time. SQLite with `check_same_thread=False` is the default; a DB URL example exists, but PostgreSQL driver is not in requirements. There is no dependency-injected DB transaction lifecycle for routes.

The app is single-process oriented: global service/vectorstore and local BM25 cache. Multi-user and multi-worker production operation is not safe.

## 9. Security and privacy

**Critical findings**

1. No authentication or authorization. Any caller can select another session ID, read its history through the ask flow, list all session IDs, and delete sessions.
2. All uploads enter one shared vector index. Any user can query material uploaded by another user; risk analysis reads the whole collection. This is cross-user confidentiality leakage by design.
3. Upload uses raw filename joined to a relative path (`pdf_storage.py`) without generated names, path containment, byte limit, MIME/signature validation, or cleanup. Path traversal/overwrite and resource exhaustion should be addressed.
4. CORS uses `allow_origins=["*"]` with credentials enabled (`main.py`). Restrict to trusted origins and avoid credentials wildcard configuration.
5. Prompt injection and retrieval poisoning are unmitigated; uploaded PDFs are untrusted model instructions/content.
6. No rate limiting, quotas, abuse controls, or upload throttles; API/model cost exposure.
7. Sensitive prompts and legal documents are sent to an external Gemini service; no disclosed retention/consent policy or configurable redaction is present in code.
8. Health endpoint reports whether a key is configured (not its value); avoid exposing operational details publicly or gate appropriately. Avoid leaking raw exception details in analysis/generation responses.

No secret values were printed. The repository contains `.env.example`, not a reviewed real `.env`. Dependency vulnerabilities were not scanned. No backup/recovery implementation or logging policy was found.

## 10. Tests and QA

No test files, test runner config, CI workflow, or test infrastructure were found. No tests were run: safe automated tests are unavailable in the repository, and importing the app creates tables and can initialize directories. No live Gemini calls were made.

Recommended test layers: unit tests for parsing, routing, persistence, upload validation; API tests with temporary DB/vector store and mocked Gemini; tenant isolation and adversarial upload/prompt tests; RAG gold-set retrieval and citation checks; frontend accessibility/e2e; deployment smoke tests. Suggested gates: Recall@5 ≥0.90 on curated document questions; citation precision ≥0.98 and every citation resolves to an immutable source/page; groundedness ≥0.95 by reviewed rubric; unsupported-answer rate ≤1% on answerable benchmark and correct abstention ≥0.95 on unanswerable set; API success and latency SLOs defined from measured baseline before release. These are proposed targets, not measured results.

## 11. Deployment, performance, scalability

Docker installs pinned Python packages and downloads Hugging Face models during build. Render config mounts a disk at `/app/data`, but application paths are relative `pdfs/`, `chroma_db/`, and `legal_ai.db` under `/app`; this does not match the configured mount path. On ephemeral storage, persistence is not assured. Render config uses SQLite and free plan. Railway config exists but no evidence of an active deployment was verified. README's live demo URL is documentation only and was not checked.

No CI/CD, migration command, object storage, external vector service, centralized logs, metrics, tracing, backup, or alert configuration was found. Docker health check probes `/health`. Startup-time model downloads/build size and first-request model loading can be substantial. All PDF parsing, embedding, retrieval, reranking, and LLM calls occur in request handlers; async route methods call synchronous work, which can block the event loop. No throughput/latency/load measurements were taken. No performance numbers are claimed.

## 12. Technical debt and architectural issues

- README overstates production readiness and legal citations.
- Duplicate streaming/non-streaming orchestration can diverge.
- Global singleton service and shared vector store prevent tenant-safe scaling.
- Synchronous heavyweight tasks in async handlers.
- Import-time table creation and filesystem side effects.
- No explicit document/entity lifecycle or source provenance.
- Basic schema constraints and no database migration system.
- Duplicate database files at repository root (`app.db`, `legal_ai.db`) indicate local artifacts/config ambiguity; contents were not inspected.
- `app/services/MyCV.html` appears unrelated to application runtime and should be confirmed as intentional before cleanup.
- Broad exception handling, silent persist failure, hard-coded confidence, naive intent regex, and free-text LLM parsing reduce observability/reliability.

## 13. Priority recommendations

### P0 — Critical

| Finding / work | Affected modules | Dependency / complexity | Acceptance criteria |
|---|---|---|---|
| Add authenticated identities and enforce owner checks on every conversation/document operation; remove global list/delete access | `routes.py`, `session_manager.py`, `db_models.py`, `schemas.py`, frontend | Identity provider or secure auth; High | Automated tests prove user A cannot read/delete user B data by guessed IDs |
| Isolate documents and vector retrieval by tenant/document; make risk analysis scoped | `rag_service.py`, `retriever.py`, storage, routes | Tenant-aware vector design; High | Cross-tenant retrieval tests return zero foreign chunks |
| Harden upload: generated storage keys, path-safe storage, max bytes/pages, content signature, PDF parsing limits, cleanup/quarantine | `pdf_storage.py`, `routes.py` | Object storage/scanning choice; Medium | Traversal, spoofed type, oversized and malformed PDFs rejected safely |
| Restrict CORS; add throttles/quotas; sanitize errors; defend against prompt injection and retrieval poisoning | `main.py`, routes, RAG prompts | Trusted origin list; Medium | Security tests and rate-limit tests pass; no raw internals in responses |
| Correct persistence path and define durable DB/vector/file storage | Docker/Render config, DB/storage modules | Hosting choice; Medium | Restart/redeploy retains verified data; backup restore demonstrated |

### P1 — Essential MVP

| Work | Modules | Complexity | Acceptance criteria |
|---|---|---|---|
| Add official, versioned Nigerian legal sources with provenance and jurisdiction/date filters | new ingestion/repository + RAG | High | Curated questions retrieve correct in-force source and expose section/version |
| Provide grounded legal Q&A and citation validation/abstention; remove hard-coded confidence | `rag_service.py`, retrieval/context/schemas | High | Every factual legal claim is supported or explicitly abstained; benchmark gates pass |
| Make streaming and non-streaming share one pipeline and return sources/errors consistently | routes, RAG, UI | Medium | Same query produces same source set and semantics in both modes |
| Document library and source viewer with ownership, delete, status, processing errors | routes, models, UI, storage | Medium | Upload/manage/view lifecycle works for a user and is isolated |
| Make risk analysis cover long documents via page/chunk workflow and structured schema validation | risk analyser/routes | Medium | Long-contract benchmark recall and schema validity meet agreed gates |
| Validate inputs and constrain document types/jurisdictions; improve API contracts | schemas/routes | Low-Medium | Invalid/oversized inputs fail deterministically with safe messages |

### P2 — Production readiness

| Work | Modules/infra | Complexity | Acceptance criteria |
|---|---|---|---|
| Add migration framework, PostgreSQL driver, indexed/unique constraints, transaction handling | DB/models/dependencies | Medium | Reproducible upgrade from empty and existing DB |
| Add test suite, CI, security/dependency scans, evaluation dataset | repository-wide | Medium-High | CI gates all required unit/integration/security/RAG checks |
| Move parsing/embedding/reranking into bounded background jobs; define concurrency limits | API/services/new worker | High | Load tests meet declared SLO without blocking request loop |
| Add observability, redacted logs, metrics/traces, alerts, health/readiness separation | app/deploy | Medium | Operational dashboards and alert drill verified |
| Add encryption, retention/deletion policy, backup/restore, incident process | infra/product | Medium-High | Restore and deletion exercises pass; privacy controls documented |
| Establish latency/cost baseline, caching policy with tenant/index version keys | RAG/infra | Medium | Measured budgets and safe cache isolation |

### P3 — Advanced

- Lawyer-reviewed workflows, matter workspaces, collaboration and permissions (High).
- Multi-jurisdiction authoritative source connectors and update monitoring (High).
- Compare authorities, conflicting-source analysis, research trails, exportable memos (High).
- Human feedback and expert review queue, audit trail, usage/billing administration (Medium-High).
- Additional languages/OCR and accessibility refinements (Medium).

## 14. Recommended target architecture

Keep FastAPI, SQLAlchemy, LangChain abstractions, Gemini, Chroma-compatible retrieval, and the lightweight UI where they remain useful. Add clear service boundaries:

- Frontend uses authenticated API calls, server-backed conversations/documents, accessible citation/source panels, and explicit privacy controls.
- FastAPI routes validate inputs and delegate to services; auth dependencies supply tenant identity; no route trusts client-provided ownership.
- PostgreSQL for users, conversations, messages, documents, jobs, audit metadata; migrations for schema changes.
- Object storage for originals and extracted artifacts, encrypted and keyed by tenant/document. A relational document catalog records checksum, uploader, jurisdiction, provenance, processing status, and retention.
- Background worker queue for parsing, OCR, chunking, embeddings, and long analyses. Retryable jobs and idempotent ingestion.
- RAG stages: query normalization/rewrite; jurisdiction/date filter; hybrid retrieval; rerank; context with provenance; generation constrained to evidence; claim/citation validation; calibrated abstention.
- Vector collections/namespaces or metadata filters enforce tenant and corpus boundaries; test isolation regardless of chosen mechanism.
- Official authority ingestion has source/version/effective dates and update review. User-uploaded documents remain separate from authoritative law.
- Centralized secrets, least-privilege service credentials, restricted CORS, rate limits, encryption, retention controls, redacted telemetry.
- Container deployment with durable managed DB/object storage/vector persistence, migration step, readiness/liveness probes, CI/CD, monitoring, backups and restore tests.

## 15. Sequential implementation roadmap and preliminary effort

Engineering-day estimates are team estimates, excluding legal-content licensing/review and external procurement.

| Phase | Objectives and deliverables | Complexity / estimate | Completion gate |
|---|---|---|---|
| 0. Contain exposure | Disable public sensitive-data workflows or restrict access; fix CORS, upload path/limits, global session access; map persistence | Medium, 3–6 days | Security review confirms no unauthenticated access and safe upload |
| 1. Secure MVP foundation | Auth, ownership, tenant-scoped documents/conversations; migrations; durable DB and storage | High, 10–18 days | Cross-user isolation, migration and restore tests pass |
| 2. Reliable document product | Document library, processing status, background ingestion, safe parsing, consistent stream/non-stream API | High, 8–15 days | Upload-to-source-view workflow is observable and robust |
| 3. Legal research grounding | Nigerian authoritative corpus, metadata/versioning, retrieval filters, citations, abstention and lawyer-reviewed evaluation | Very high, 20–40+ days | Agreed retrieval/citation/groundedness gates pass |
| 4. Quality and operations | Unit/integration/e2e/security tests, CI, metrics, alerts, load/cost baseline, backups and runbooks | High, 10–18 days | Release gates and restore/incident exercises pass |
| 5. Beta readiness | UX/accessibility, privacy/retention controls, feedback, user documentation, limited beta and remediation | Medium-High, 8–15 days | Beta acceptance, support and legal review sign-off |

**Indicative remaining effort:** roughly 59–112+ engineering days for a responsibly scoped production candidate, plus ongoing legal source acquisition, lawyer review, and operational work. The range is preliminary; an authenticated product and curated legal corpus materially affect scope.

## 16. Direct answers

1. **What exactly is built?** A single-process FastAPI/Gemini assistant with basic chat, PDF upload and RAG, risk summary, document drafting, SQLite session storage, and a simple PWA-style web UI.
2. **How much is genuinely functional?** The code paths are implemented, but they were not exercised end-to-end in this audit. Grounded document Q&A is real; authority-backed legal research, reliable citations, and safe multi-user operation are not.
3. **Current stage?** Proof of Concept.
4. **Biggest weaknesses?** No authentication/ownership, shared document index, unsafe upload handling, unsupported legal claims/citations, and no tests or operational verification.
5. **Important missing features?** User accounts and isolation, managed document lifecycle, legal authority corpus, verifiable citations, source viewer, feedback/admin/privacy controls, migrations, monitoring, and tests.
6. **Fix immediately?** Prevent public access to confidential workflows until auth and tenant isolation are implemented; fix upload handling, CORS, persistence mount mismatch, and global session endpoints.
7. **Add next?** Secure MVP foundation, then document management and a measured Nigerian legal-source retrieval/citation pipeline.
8. **Target architecture?** Authenticated multi-tenant FastAPI + PostgreSQL/migrations + object storage + queued ingestion + scoped hybrid retrieval + evidence-validated generation + observable managed deployment.
9. **How much work remains?** Preliminary estimate 59–112+ engineering days, excluding legal-source acquisition/review.
10. **Before production?** Pass tenant isolation/security tests, demonstrate durable storage and restore, validate legal citations against authoritative current sources, meet measured quality/latency/cost targets, and operate with monitoring, backups, incident procedures, and reviewed user-facing legal/privacy language.

## Limitations

This report is based on repository inspection only. No live deployment, actual cloud configuration, active secrets, external API behavior, legal corpus, browser behavior, dependency vulnerability database, or load performance was verified. The two SQLite files were identified by name/size only; their contents were not examined. Feature labels distinguish code presence from runtime verification.

