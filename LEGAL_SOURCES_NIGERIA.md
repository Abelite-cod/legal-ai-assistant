# Nigeria Constitution source status

**Reviewed:** 2026-12-27

**Scope:** Federal Constitution text only. This is a source inventory, not a legal opinion.

## Current finding

The repository does not yet contain a verified current Constitution corpus. Do not describe the 2020 Ministry PDF as the current consolidated text: the Federal Ministry of Justice page identifies it as the Constitution with the First, Second and Third Alterations, and the page dates it 3 September 2020.

The State House reports that the Sixth Alteration was signed on 8 December 2026, and the Federal Ministry of Information reports that 28 state assemblies approved the bill before transmission for assent. However, the National Assembly's process page describes constitutional alteration as taking effect after state approval and Gazette publication, and says presidential assent is not part of that process. These official descriptions do not align. The available third-party text identifies itself as a transcription of the bill. The enacted and gazetted text, its effective date, and the controlling process record still need confirmation before the app can treat it as authoritative current law. Do not merge a third-party transcription into an “official current Constitution.”

## Sources checked

| Source | What it provides | Reuse / currency decision |
| --- | --- | --- |
| [Federal Ministry of Justice: Nigerian Constitution](https://www.justice.gov.ng/nigerian-constitution/) | Government-hosted 1999 Constitution with the First, Second and Third Alterations; page dated 3 September 2020. | Official government source, but incomplete for later alterations. Keep as historical/base material only and label its coverage explicitly. |
| [National Assembly: Legislative Publications & Acts](https://www.nass.gov.ng/documents/magazine) | Official National Assembly publication/download page for Acts and legislative publications. | Preferred place to verify individual enacted alterations and gazetted materials. A complete current consolidated file was not verified in this review. |
| [State House: Sixth Alteration signing announcement](https://statehouse.gov.ng/president-tinubu-signs-into-law-the-state-police-bill/) | Official announcement says the Sixth Alteration was signed on 8 December 2026. | Confirms the announced event, not the complete authenticated text. |
| [Federal Ministry of Information: Sixth Alteration transmission](https://fmino.gov.ng/state-police-nass-to-transmit-constitutional-amendment-bill-to-tinubu-as-28-states-endorse-proposal/) | Reports that 28 State Houses approved the bill and that the National Assembly was preparing transmission for assent. | Official process update. The final enacted text and Gazette publication still need to be located. |
| [National Assembly: Constitution alteration process](https://www.nass.gov.ng/themes/newnass/legislative-process.html) | Describes the 24-state threshold and Gazette publication, and says presidential assent is not a step. | Official process page that conflicts with the State House and Federal Ministry descriptions above. Resolve against the authenticated Act and Gazette before ingestion. |
| [SabiLaw: Sixth Alteration text](https://sabilaw.org/state-police-service-act-2026/) | Third-party copy based on the bill transmitted to state assemblies. | Its own notice says it is not the official gazetted text. Do not ingest as current authoritative text. |
| [PRAI: Sixth Alteration source note](https://prai.ng/policies/constitution-sixth-alteration-2026) | Third-party transcription and source note for the Sixth Alteration bill. | Useful for locating text and tracking provenance; not the enacted primary text. |
| [PLAC 2023 consolidated Constitution](https://placng.org/i/wp-content/uploads/2023/05/Constitution-of-the-Federal-Republic-of-Nigeria-2023.pdf) | Consolidation through the Fifth Alteration (2023). | No reuse permission for this app's AI/RAG use was verified. Do not copy it into the corpus until the applicable license/permission is confirmed. |

## Ingestion gate

Before enabling Constitution-grounded answers, record for each source:

- the exact source URL and publishing authority;
- document title, version date, alteration number, assent/publication details, and Gazette reference where available;
- permission or license for storage, retrieval, and display in this product;
- downloaded-file SHA-256, retrieval date, and reviewer sign-off;
- a reconciliation check that the consolidated text includes every verified alteration through the selected cutoff date.

Until these checks pass, the legal-answer path must say that it did not check authoritative legal materials. Uploaded user documents remain separate from this Constitution source set.
