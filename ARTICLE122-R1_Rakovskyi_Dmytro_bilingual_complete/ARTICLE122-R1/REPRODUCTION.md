# Reproduction and source identity

**Publication author: Rakovskyi Dmytro.** The ZIP was produced with `git archive` from the updated article-only commit; the external delivery receipt is included as ZIP metadata without a circular self-hash.

## Source pin

```sh
git ls-remote https://github.com/rakovpublic/algebraphysicsflows.git refs/heads/ccdr-derivation-audit
# observed: b5a6450dc4cd123c876fe92e3cc0b2163e0c4711
```

Use the pinned source even if the branch later advances. Existing project and article-only branch are recorded in `SOURCE_MANIFEST.json` and `DELIVERY_RECEIPT.json`. The source view is deliberately sparse/object-pinned; do not interpret omitted skip-worktree files as source deletions. Article changes are only below `docs/articles/ARTICLE122-R1/`. No production edits, remote push or new physical authority were made.

Source extraction in this run used `git archive <SHA> <paths> | tar -x -C /tmp`, including all main/test Java, mathematics, derivation ledgers, S103/S105–S122 audit records and S120/S122 tools. The parent-to-head source change was inspected; unrelated worktrees were not combined. An interrupted owned checkout was repaired using `git read-tree HEAD`, then tracked source paths were marked skip-worktree. The unrelated session101 status scan timed out and was not used to claim cleanliness.

## Exact finite replay without Java

Run from this delivery folder, with Python 3. The scripts use the Python standard library and exact rational complex arithmetic. Output receipts below are new run paths; the delivered accepted receipts stay in `evidence/`.

```sh
python3 reproduction/independent122.py --export evidence/S122_OVERLAPS.json --receipt /tmp/article122-overlap-new.json
python3 reproduction/adversarial122.py --export evidence/S122_OVERLAPS.json --receipt /tmp/article122-overlap-negative-new.json
python3 reproduction/independent122_c1.py --export evidence/S122_CONNECTIONS.json --receipt /tmp/article122-connection-new.json
python3 reproduction/independent122_c1.py --adversarial --export evidence/S122_CONNECTIONS.json --receipt /tmp/article122-connection-negative-new.json
python3 reproduction/independent122_c2.py --export evidence/S122_NATIVE_ISOTROPY.json --receipt /tmp/article122-isotropy-new.json
```

Expected accepted counts are in the verification report and receipts. The native-isotropy script includes its nine corruption checks. The continuation1 verifier reuses `independent122` arithmetic and finite overlap proof. These are not three statistically or logically disjoint suites. Scripts in `reproduction/` are exact copies of pinned public source files, and the manifest records hashes.

## Java export generation / module checks

Not executed here: Java and Maven are absent. On a suitable complete checkout, use the pinned `tools/session122/verify122*.py` wrappers with a **new evidence directory**, a suitable Maven local repository and the exact focused test list. See the pinned `docs/audit/session122/REPRODUCE.md` and continuation reproduce documents; do not substitute historical receipt PASS for a fresh run. The previous full module did not complete. CI, Lean and Java8 checks were not executed.

## Document generation

Runtime actually used: Python 3.14.4; pandoc 3.7.0.2; docx-js reference styles; preinstalled Chromium headless-shell 1255. LibreOffice 26.2.7.3 was detected but rejected as the final renderer because this installation drops Word OMML math. No system packages were installed.

For editable DOCX, generate a reference document from `reproduction/reference-styles.cjs` (its scratch output path is `/tmp/article122-reference.docx`) and run, for each document stem:

```sh
node reproduction/reference-styles.cjs
pandoc MAIN_ARTICLE.md --standalone --toc --toc-depth=2 --resource-path=. --reference-doc=/tmp/article122-reference.docx -o MAIN_ARTICLE.docx
```

Pandoc's matrix OMML emitted `m:mcJc` before `m:count`; schema order was repaired to `count,mcJc`. A default `png` content-type declaration was added alongside existing per-image overrides. These packaging fixes do not alter mathematical expressions. All four final DOCX pass the supplied OOXML validator. `evidence/document-validation.json` records native equation/image counts and fixes.

For equation-preserving, self-contained HTML:

```sh
pandoc MAIN_ARTICLE.md --standalone --toc --toc-depth=2 --resource-path=. --mathml --embed-resources --css=reproduction/article.css -M toc-title=Contents -o MAIN_ARTICLE.html
```

Repeat for English/Ukrainian main and supplement, with `toc-title=Зміст` for Ukrainian. Chromium's `--headless`/headless-shell, `--no-sandbox`, `--no-pdf-header-footer`, `--print-to-pdf=<output>` and a local `file://` HTML URL produce the final PDFs. The exact actual commands, version-specific executable path and return codes are in `evidence/conversion.json`. HTML is fully usable without JavaScript; it embeds figures and CSS. Final PDFs contain equations; the failed LibreOffice editions were overwritten.

For TeX source:

```sh
pandoc MAIN_ARTICLE.md --standalone --toc --toc-depth=2 --pdf-engine=xelatex -V documentclass=article -V fontsize=12pt -V geometry:margin=25mm -V 'mainfont=DejaVu Serif' -V 'sansfont=DejaVu Sans' -V 'monofont=DejaVu Sans Mono' -V colorlinks=true -o MAIN_ARTICLE.tex
# On a suitable TeX installation, from this folder:
xelatex MAIN_ARTICLE.tex
xelatex MAIN_ARTICLE.tex
```

TeX compilation above was **not run**. No xelatex, pdflatex or lualatex is present. Generated TeX source is not a substitute for a compilation receipt. The bibliography is supplied separately; the current article uses explicit bibliography identifiers rather than fabricating a successful BibTeX run.

## Validation scope

- Main numbered headings 1–40 in each language, with P1–P9 sections 13–21.
- Supplement parts A–I in each language.
- Eight Jordan records and 30 total scoped records; CSV 30 rows with escaped fields.
- 182 unique implementation line ranges checked against pinned extracted files.
- Display-equation strings match across languages apart from whitespace/punctuation.
- All JSON parsed; final DOCX OOXML validates; PDF metadata and MathML counts recorded.
- Not a complete proof audit, full translation review or full semantic validation of every source object.

`SOURCE_MANIFEST.json` is exhaustive for extracted main/test Java identities, not a claim that every method was read and proved. The catalogue's documented package/name filter selects 435 objects. Contract extraction and test mentions are mechanical provenance, not success assertions. A missing per-theorem typed-graph/export certificate is declared, not invented.
