# ARTICLE122-R1 — verification and delivery assessment

**Publication author: Rakovskyi Dmytro.** Author attribution was supplied explicitly by the user and applied to both main articles, both supplements and their publication/source metadata. This authorship-only revision does not change mathematical claims. Immutable source exports and historical receipts retain their original content.

## Overall status

**SUBSTANTIAL_BILINGUAL_RECONSTRUCTION_DELIVERED; EXHAUSTIVE_SEMANTIC_RECONSTRUCTION_NOT_CERTIFIED; PHYSICAL_SM_UNRESOLVED.**

This is a source-grounded article edition, not a claim that every mathematical operation has been independently reconstructed or that the physical Standard Model has been derived. The narrower deliverable is complete as a set of readable bilingual documents and supporting source/evidence files. The assignment's stronger exhaustive mathematical-success criterion is not fully met; source-recovery gaps, unproved bridges and unavailable runtimes remain explicit.

## Source and isolation

- Remote: `https://github.com/rakovpublic/algebraphysicsflows.git`
- Research branch: `ccdr-derivation-audit`
- Exact source HEAD: `b5a6450dc4cd123c876fe92e3cc0b2163e0c4711`
- Parent: `d1dd91b36927ae159f0ba1cca4fdd12b22aef04c`
- Remote advancement from user reference: none observed at initial pin.
- Article-only branch: `article/ccdr-nine-path-jordan-derivation`.
- Article commit: see `DELIVERY_RECEIPT.json` (created after commit to avoid circular commit/hash claims).
- Source extraction: Git objects at the pinned tree; article source-view index clean after repairing an interrupted initial checkout. Omitted files marked skip-worktree. A later pre-commit scan found one zero-byte audit-JSON artifact left by the interrupted checkout; only that empty article-owned file was restored from the exact pinned Git object before the clean-status check. The unrelated older session101 worktree was not used; its full status scan timed out, so it is **not** declared clean.
- Production Java and derivation code: unchanged. Article commit is restricted to `docs/articles/ARTICLE122-R1/`.
- Additional historical commits mixed into the source: none. Historical receipts embedded in the pinned tree retain their own epochs and hashes.

## Delivered document scope

| Document | Language | Final PDF pages | Native format |
|---|---|---:|---|
| Main article | English | 37 | DOCX, PDF, Markdown, TeX source, self-contained HTML/MathML |
| Main article | Ukrainian | 38 | DOCX, PDF, Markdown, TeX source, self-contained HTML/MathML |
| Mathematical supplement | English | 172 | DOCX, PDF, Markdown, TeX source, self-contained HTML/MathML |
| Mathematical supplement | Ukrainian | 173 | DOCX, PDF, Markdown, TeX source, self-contained HTML/MathML |

The main documents each have 40 numbered sections and nine independent path sections. Supplements each contain A–I. Ukrainian narrative is translated; identifiers, pinned original contracts, gate rows and author decisions are explicitly identified as verbatim primary-source excerpts. Display equations agree across languages after whitespace/terminal-punctuation normalization. Contract blocks are not misrepresented as independently proved mathematics.

- Selected mathematical source-object records: **435**.
- Curated scoped theorem/identity/construction records: **30**, including **8** in the separate Jordan register. This is not a count of 30 newly proved universal theorems.
- Recent S105–S122 mathematical class contracts: **91**.
- Main/test Java files hashed: **1,195 / 439**. Hashing establishes identity, not semantic review of every file.
- Unique pinned source line ranges checked for existence/bounds: **182**. Individual URLs were not all fetched over the network.

## Nine-path coverage and mathematical status

| Path | Source / foundation | Reconstructed scope | Physical status |
|---|---|---|---|
| P1 | CDT / DA/O | actual-face coupling, field/colour module bridge, earlier kinetic/refinement restrictions | unresolved |
| P2 | CST / DA/O | finite incidence carrier; scoped radical-square obstruction | unresolved / faithful-map obstruction |
| P3 | CFS / DA/O | Pauli algebra embedding; nonunique selection and spin-form limitations | unresolved |
| P4 | CDT / Two-Tier | coefficient/operator carriers and selector; full embedding and vector-like scoped obstructions | unresolved |
| P5 | CST / Two-Tier | finite encodings/window controls; unresolved general intertwiner | unresolved |
| P6 | CFS / Two-Tier | exact Pauli nucleus/operator map; boundary/fold nonuniqueness | frozen historical path; unresolved |
| P7 | CDT / EJP | Albert/bi-Cayley, source module/action, conditional local SM, finite S122 | conditional local result; physical terminal open |
| P8 | CST / EJP | independent Albert fibres and causal maps; selector/spatial-map limitations | unresolved |
| P9 | CFS / EJP | actual Jordan embeddings and finite invariant/variational controls | unresolved |

Each dossier includes exact historical Session70 gate rows and an explicit epoch warning. Later P7 text copied into other path ledgers is not treated as a theorem of those paths. The 14-feature matrix is in `NINE_PATH_COMPARISON.md`. A shared factor or comparison is not credited as a full source-equivalence theorem.

## Jordan and selected proved consequences

The reconstruction includes the actual 27-coordinate rational Albert product, trace/norm/adjoint, primitive (1,16,10) Peirce proof/projectors, separate bi-Cayley (1,10,5) data, correct row/column parentheses, pair identity/exhaustion logic, conditional TKK closure/Jacobi, derived quadratic operator, and the actual annihilator/Witt/Clifford bridge. A universal Albert cubic or pair identity is not declared newly verified merely because a residual/checker exists. Automorphism/real-form labels require their structural certificates.

Explicit arguments establish, within their hypotheses: restriction versus compression; the S120 Grassmann factor; local anomaly tensor invariance; weighted spectral-sign uniqueness; finite Ginsparg–Wilson, normality and index identities; graph positivity/kernel/forest/holonomy and commutant characterizations; native phase/Hom trace laws; and the central-moment representation-inequivalence criterion. Conditional local SM content is retained over the actual selected edge/orientation data, not silently promoted to native unmarked physical fields.

## Fresh independent Python verification

| Replay | Status | Matrix equalities | Entries | Assertions | Rejected corruptions |
|---|---|---:|---:|---:|---:|
| S122 overlap | PASS | 287 | 25,760 | 585 | 14 (separate adversarial run) |
| S122 connection/Wilson | PASS | 967 | 19,232 | 1,442 | 17 (separate adversarial run) |
| S122 native isotropy | PASS | 1,781 | 74,111 | 34,764 | 9 (same verifier) |

**Do not add these counts.** The verifiers share arithmetic and reuse some controls. They independently reconstruct finite mathematics from committed primitive exports, not from a freshly executed Java build. The export is a shared premise/schema, so this is not an independent proof that physical CCDR uniquely supplies it. Full fresh JSON receipts and exact sparse exports are in `evidence/`; scripts copied unchanged from the pinned tree are in `reproduction/`.

Export SHA256:

- overlap: `24a34314895ec990a8ef3e0bc7b4bb43dc49af870d7ff9d50dad58800e18e38f`
- connection: `717d6aa535050cf6f27762d4193390bc9a2cd608feff293f775d72e6ac541da6`
- native isotropy: `1ed18fe55e75021e6bc86155c8842af22b1d7a7ff18c286438cf7c470348a042`

The actual CX-LINE4 point/ray/span dimensions are 11/12/15, and first-edge raw/orthogonal/marked dimensions are 12/13/12 with intersection 11. The unequal 7/48 and 19/120 central moments obstruct equivalence of these represented candidates, not every revised physical theory.

## Historical evidence versus unexecuted checks

Committed histories report focused main-overlap/regression passes, continuation1's 29 and continuation2's 18 tests. Their suites overlap and their epochs precede the article run. No sum or new Java pass is claimed. The full-module 1,800-second attempt reached 434 tests/46 classes before timing out; an older Java heap failure remains historical failure evidence. An isolated focused pass does not make the module pass.

| Check | Current article-run status | Reason / boundary |
|---|---|---|
| Java/Maven focused tests | NOT_RUN_TOOL_UNAVAILABLE | `java` and `mvn` absent |
| Full module | NOT_RUN_TOOL_UNAVAILABLE; FULL_MODULE_NOT_VERIFIED | no runtime; prior timeout not upgraded |
| CI | CI_NOT_RUN | no CI dispatched |
| Lean certificates | NOT_RUN_TOOL_UNAVAILABLE | no Lean checking executed |
| Java8 runtime | NOT_RUN_TOOL_UNAVAILABLE | no Java8 runtime |
| Independent Python replay | PASS_SCOPED_FINITE | the three committed exports, not fresh Java output |
| TeX compilation | NOT_RUN_TOOL_UNAVAILABLE | no xelatex/pdflatex/lualatex |
| DOCX OOXML validation | PASS, 4/4 | native editable OMML, valid PNG declarations and matrix-property order |
| PDF generation | PASS via Chromium MathML | real pages with visible/searchable equation glyphs |
| JSON/CSV | PASS | all delivered JSON parsed; 30 CSV rows round-tripped |

The initial LibreOffice conversion was **rejected** because the installed Writer omitted OMML equations, including inline symbols. Final PDFs were overwritten from native MathML HTML through preinstalled Chromium headless. No deficient or placeholder PDF is delivered as a final document. Final HTML has no JavaScript or network resource dependency; images/styles are embedded. DOCX retains native Word equation objects. The generated TeX sources have not been compiled and their compilation is not certified.

## Remaining boundaries

Physical source geometry/domain, canonical link/Wilson/J data, Lorentz-compatible field functor, three generations, full Higgs potential/vacuum, Yukawa/flavour, physical gauge connection/action, global bundles/anomalies and continuum QFT remain open. Scoped label-edge fold-transport no-go retained. AD-150, AD-229 and completed-S-only equipment elimination remain unclosed. AD-224–237 are copied exactly from the committed S120 mandate; AD238 is unallocated there.

CCDR v7.10 and Synthesis v3.9 were recovered from actual supplied DOCX. Companion SM/gaps/TeX primary files were not recovered this run; their existence is not denied. No stronger contents are adopted from filenames or the prompt alone. Bibliographic metadata for Baez, Jacobson, Loos, Ginsparg–Wilson and Neuberger were checked against public scholarly/publisher records; no guessed DOI is included.

## Publication readiness

This is **not certified venue-ready**. It supplies a substantial reconstruction, selected proofs and a wide source index. A complete operation-by-operation semantic extraction, additional primary-document recovery, a fresh Java/full-module epoch, TeX compilation and independent mathematical/translation review remain required for the stronger exhaustive/publication claim. The limitations are in both main-language editions, not hidden only in this report.
