# Nine-path comparison

**Publication author: Rakovskyi Dmytro.**

Source: `b5a6450dc4cd123c876fe92e3cc0b2163e0c4711`. Statuses are scoped to the feature named, not whole-path success. `FINITE_EXACT` is an exact finite carrier/construction; `CONDITIONAL_PROVED` requires the hypotheses in its dossier; `IMPORTED_PROVED_MAP` means only the indicated preserved algebraic factor; `IMPORTED_CONDITIONAL_MAP` retains an unclosed transfer hypothesis; `DECLARED_INPUT`, `UNAVAILABLE`, `OBSTRUCTED`, `UNDERDETERMINED`, `NOT_ADEQUATELY_INVESTIGATED` are not successes. General proved statements are individually registered rather than assigned to entire geometries.

| Feature | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 |
|---|---|---|---|---|---|---|---|---|---|
| Jordan foundation | FINITE_EXACT | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | FINITE_EXACT | FINITE_EXACT | FINITE_EXACT |
| Source geometry | FINITE_EXACT | FINITE_EXACT | FINITE_EXACT | FINITE_EXACT | FINITE_EXACT | FINITE_EXACT | FINITE_EXACT | FINITE_EXACT | FINITE_EXACT |
| Exceptional realization | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | FINITE_EXACT | FINITE_EXACT | FINITE_EXACT |
| Clifford/spinor realization | FINITE_EXACT | FINITE_CONTROL | FINITE_CONTROL | FINITE_EXACT | FINITE_CONTROL | FINITE_CONTROL | CONDITIONAL_PROVED | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP |
| Local SM algebra | CONDITIONAL_PROVED | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP | CONDITIONAL_PROVED | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP |
| Representation / fermion module | CONDITIONAL_PROVED | IMPORTED_CONDITIONAL_MAP | FINITE_EXACT | FINITE_EXACT | DECLARED_INPUT | FINITE_EXACT | CONDITIONAL_PROVED | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP |
| Lorentz structure | CONDITIONAL_PROVED | NOT_ADEQUATELY_INVESTIGATED | OBSTRUCTED | NOT_ADEQUATELY_INVESTIGATED | NOT_ADEQUATELY_INVESTIGATED | NOT_ADEQUATELY_INVESTIGATED | DECLARED_INPUT | UNAVAILABLE | UNAVAILABLE |
| Physical family origin | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED |
| Scalar / Higgs representation | OBSTRUCTED | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | CONDITIONAL_PROVED | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP |
| Physical gauge dynamics | DECLARED_INPUT | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | DECLARED_INPUT | DECLARED_INPUT | DECLARED_INPUT |
| Anomaly conditions | CONDITIONAL_PROVED | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP | CONDITIONAL_PROVED | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP | CONDITIONAL_PROVED | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP |
| Global group / lattice comparison | CONDITIONAL_PROVED | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP | CONDITIONAL_PROVED | IMPORTED_CONDITIONAL_MAP | IMPORTED_CONDITIONAL_MAP |
| Physical interpretation | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED |
| Unresolved obligations | OBSTRUCTED | OBSTRUCTED | OBSTRUCTED | OBSTRUCTED | OBSTRUCTED | OBSTRUCTED | UNDERDETERMINED | UNDERDETERMINED | UNDERDETERMINED |


## P1 — CDT / DA/O

Terminal: `FINITE_EXACT + CONDITIONAL_PROVED; PHYSICAL_UNRESOLVED`.

The starting geometry is an actual face between glued CDT four-simplices, not an arbitrary matrix labelled “geometry”. The face and free coupling $\alpha$ determine Gram forms, slice normals, $\gamma=g(n,n)$ and the Cayley–Dickson carrier $\mathbb O_\gamma$. The doubling unit obeys $e_4^2=\gamma$; $J=L_{e_4}$ and the colour stabilizer are then computed. The field $L=\mathbb Q(\sqrt{-\gamma})$ and the colour/module bridge are explicit. The `fromSlabFace` route exposes a restriction-of-scalars $32\times32$ rational map when its witness exists; the legacy arbitrary-matrix constructor deliberately does not. [CDTToDAO_Coupling:10–46](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CDTToDAO_Coupling.java#L10-L46)

This is a geometry-sensitive algebraic bridge with externally supplied CDT coupling and DA/O target. Earlier cochain, Kähler–Dirac, taste and refinement calculations belong to this path. The path ledger records positivity and refinement restrictions and multiple scalar copies; its historical no-go statements are scoped to their action/measure classes. Jordan structures are not native merely because the coefficient algebra includes octonions. A P7 Albert result is not imported here.

The terminal is not a complete SM derivation. Physical continuum dynamics, a selected chiral module, compatible global fields and realistic Higgs/flavour dynamics remain separate. The local map proves only the structures its intertwining equations preserve. Tests mentioning the concrete coupling and original session derivations are indexed in the catalogue; they were not rerun in Java in this edition.

Exact historical gate rows (Session70; not a fresh S122 decision):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P1.N1 | chiral fermion carrier | BLOCKED | CONDITIONAL |
| P1.N2 | gauge group, global form, hypercharge | BLOCKED | CONDITIONAL |
| P1.N3 | index / three families | BLOCKED | CONDITIONAL |
| P1.N4 | one Higgs doublet / EWSB | BLOCKED | BLOCKED |
| P1.N5 | Yukawa / masses | BLOCKED | CONDITIONAL |
| P1.N6 | gauge kinetic action / couplings | BLOCKED | BLOCKED |


Historical path record in the pinned tree: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CDT_DAO/PATH_STATUS.md

## P2 — CST / DA/O

Terminal: `FINITE_EXACT; OBSTRUCTED[faithful incidence map]; PHYSICAL_UNRESOLVED`.

A finite causal order $C$ supplies its incidence algebra $I(C)$ and radical $N=\operatorname{span}\{e_{xy}:x<y\}$. The implemented radical data include dimensions of $N,N^2$ and nilpotency index. In the specified DA/O colour/$J$ commutant, every admissible homomorphism kills $N^2$. A three-element chain therefore prevents faithfulness. The empty `constructMap` output is a mathematical obstruction, not evidence that a map was successfully derived. [CSTToDAO_Coupling:9–16](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CSTToDAO_Coupling.java#L9-L16) [CSTToDAO_Coupling:34–54](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CSTToDAO_Coupling.java#L34-L54)

Finite posets, links, interval statistics and dimension estimators are exact or explicitly numerical constructions. Their order automorphism groups do not automatically yield the internal gauge algebra. A shared internal-algebra identity is an actual map of that factor only. The historical retarded-operator and symmetric-spectrum obstructions concern their stated candidates, not every possible CST completion.

No source-native Jordan object or source-selected 16-state physical field module is established here. Gauge/hypercharge imports remain conditional on the additional internal choices and a regulator-compatible matter map. A continuum causal-set dynamics, physical chirality, three generations, scalar potential and gauge kinetic limit are open. The executable coupling and causal-path certificate are primary; the dated path ledger is supporting historical evidence. No equivalence with P1 is inferred from a common DA/O target.

Exact historical gate rows (Session70; not a fresh S122 decision):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P2.N1 | chiral fermion carrier | BLOCKED | BLOCKED |
| P2.N2 | gauge group, global form, hypercharge | BLOCKED | CONDITIONAL |
| P2.N3 | three families | BLOCKED | BLOCKED |
| P2.N4 | one Higgs doublet | BLOCKED | BLOCKED |
| P2.N5 | Yukawa / masses | BLOCKED | BLOCKED |
| P2.N6 | gauge kinetic / couplings | BLOCKED | BLOCKED |


Historical path record in the pinned tree: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CST_DAO/PATH_STATUS.md

## P3 — CFS / DA/O

Terminal: `FINITE_EXACT[Pauli map]; UNDERDETERMINED[selection]; PHYSICAL_UNRESOLVED`.

The finite source is a CFS operator presentation, not a continuum fermion system. For the three-point Pauli presentation the source algebra has rational dimension eight and centre $K$. The code derives matrix units inside the Dixon colour/$J$ commutant and gives an injective algebra homomorphism with $i\mapsto J_D$. Cyclic relabelling covariance and Pauli relations are checked. The map is only unique up to commutant conjugation and the sign of $i$; the CFS action and weights do not select it. [CFSToDAO_Coupling:9–17](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CFSToDAO_Coupling.java#L9-L17) [CFSToDAO_Coupling:35–52](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CFSToDAO_Coupling.java#L35-L52)

This positive result must coexist with a different obstruction: the ordinary octonion left action on $\mathbb R^8\simeq\mathbb C^4$ cannot simply be identified with a CFS spin-form module of signature $(2,2)$ in the specified class. A Pauli subalgebra embedding does not prove that full octonionic compatibility.

Finite minimizing-measure, rank-one and spin-dimension-two bounds are mathematical results on their declared measure spaces. They do not produce a preferred chirality or a physical family number. No native Jordan interpretation is added to P3; the explicit CFS-to-Albert embedding belongs to P9. Physical noncommuting minimizing measures, an eligible matter action and continuum dynamics remain open. A result native to this Pauli presentation is not transferred to arbitrary CFS data.

Exact historical gate rows (Session70; not a fresh S122 decision):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P3.N1 | chiral fermion carrier | BLOCKED | BLOCKED |
| P3.N2 | gauge group, global form, hypercharge | BLOCKED | CONDITIONAL |
| P3.N3 | three families | BLOCKED | BLOCKED |
| P3.N4 | one Higgs doublet | BLOCKED | BLOCKED |
| P3.N5 | Yukawa / masses | BLOCKED | BLOCKED |
| P3.N6 | gauge kinetic / couplings | BLOCKED | BLOCKED |


Historical path record in the pinned tree: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CFS_DAO/PATH_STATUS.md

## P4 — CDT / Two-Tier

Terminal: `FINITE_EXACT[operator/selector]; OBSTRUCTED[full embedding]; PHYSICAL_UNRESOLVED`.

The finite CDT base is coupled to the actual 128-rational-dimensional Two-Tier carrier. Its products, involution and left/right actions are distinct from a faithful multiplicative embedding into an associative target. The latter is excluded by the associator argument of §11. Early four-valued bridge signatures are historical controls, not the strongest available construction. [CdtTwoTierDerivation:1–100](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/bridges/CdtTwoTierDerivation.java#L1-L100) [TwoTierNativeChirality:10–22](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/representation/TwoTierNativeChirality.java#L10-L22)

The native-chirality calculation finds a central symmetric involution in the full left-action commutant, represented up to sign by the tier swap $R_u$. Its two idempotent images have rational rank 64. A specific tier-diagonal colour lift is compatible with a weak action supported on one half. The other colour lift does not share that compatibility. These explicit choices and the later restricted vector-like obstruction must be kept distinct; the word “chirality” does not make all representations in the path physically Weyl.

P4 therefore contains real operator-envelope and selector mathematics, with no need to borrow the P7 Albert pair. It does not establish realistic anomaly-free charges, a unique physical chiral module, source dynamics or the continuum limit. The six-gate historical physical terminal remains blocked; no currently inspected theorem closes all those gates. Tests of a restricted bridge do not validate the falsified full Tier-1-to-Tier-2 embedding.

Exact historical gate rows (Session70; not a fresh S122 decision):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P4.N1 | chiral fermion carrier | BLOCKED | BLOCKED |
| P4.N2 | gauge group, global form, hypercharge | BLOCKED | CONDITIONAL |
| P4.N3 | three families | BLOCKED | BLOCKED |
| P4.N4 | one Higgs doublet | BLOCKED | BLOCKED |
| P4.N5 | Yukawa / masses | BLOCKED | BLOCKED |
| P4.N6 | gauge kinetic / couplings | BLOCKED | BLOCKED |


Historical path record in the pinned tree: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CDT_TWOTIER/PATH_STATUS.md

## P5 — CST / Two-Tier

Terminal: `FINITE_CONTROL + DECLARED_INPUT; OBSTRUCTED[full embedding]; PHYSICAL_UNRESOLVED`.

The base data are causal-order invariants and explicit finite incidence/window constructions. The generic `CSTTwoTierConstruction` accepts an optional linear encoding. Without one it throws `UNRESOLVED`; linear injectivity alone does not establish representation faithfulness. Relabelling invariance, fold compatibility and induced symmetry require their actual actions and intertwiner. [CSTTwoTierConstruction:9–32](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CSTTwoTierConstruction.java#L9-L32)

The historical ledger contains a single finite-window homomorphism and diamond reflections for specified small orders. Their $\mathbb Z_2$ symmetry map is real mathematics but not a complete causal-set representation or an internal Standard Model derivation. The earlier modular four-valued bridge is explicitly non-faithful. Higher incidence-module maps remain an obligation, not a licence to use P1 cochain results.

The shared Two-Tier associator obstruction applies to the full proposed multiplicative embedding, whereas a supplied finite linear map is not contradicted by that theorem. Jordan objects are not established on this path. The external internal-algebra comparison does not supply Lorentz fields, physical generations, a Higgs potential or gauge kinetics. P5 is included independently precisely because a shared foundation does not erase its source-map problem. No full equivalence with P4, P2 or P8 is available.

Exact historical gate rows (Session70; not a fresh S122 decision):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P5.N1 | chiral fermion carrier | BLOCKED | BLOCKED |
| P5.N2 | gauge group, global form, hypercharge | BLOCKED | CONDITIONAL |
| P5.N3 | three families | BLOCKED | BLOCKED |
| P5.N4 | one Higgs doublet | BLOCKED | BLOCKED |
| P5.N5 | Yukawa / masses | BLOCKED | BLOCKED |
| P5.N6 | gauge kinetic / couplings | BLOCKED | BLOCKED |


Historical path record in the pinned tree: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CST_TWOTIER/PATH_STATUS.md

## P6 — CFS / Two-Tier

Terminal: `FINITE_EXACT[Pauli operator map]; FROZEN/HISTORICAL; PHYSICAL_UNRESOLVED`.

The three-point Pauli presentation maps $s_k$ to $i\otimes q_k\otimes1$ in the actual Two-Tier coefficient algebra, and $i$ to its complex unit. These images lie in the left nucleus, so their left-multiplication matrices genuinely represent this associative source subalgebra on the 128-dimensional rational carrier. General unstructured operator data do not receive the same map automatically. [CFSToTwoTierOperatorMap:9–31](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CFSToTwoTierOperatorMap.java#L9-L31)

This positive operator result does not derive a boundary map, fold intertwiner or selected vacuum: the corresponding methods explicitly remain unresolved. The path ledger records that unitary-orbit-invariant CFS functionals cannot select the non-invariant boundary state in the stated class. Its large intertwiner spaces establish nonuniqueness rather than a canonical fold. The full Two-Tier multiplicative embedding is still obstructed.

P6's historical frozen status is an allocation decision, not a mathematical absence theorem and not permission to omit the path. Its finite operator content survives. No own Jordan pair, physical Weyl field functor, three-family selector, Higgs vacuum or continuum dynamics has been established. Shared CFS measure bounds can be used only with their actual measure hypotheses; they transfer no DA/O or Two-Tier matter interpretation.

Exact historical gate rows (Session70; not a fresh S122 decision):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P6.N1 | chiral fermion carrier | BLOCKED | BLOCKED |
| P6.N2 | gauge group, global form, hypercharge | BLOCKED | CONDITIONAL |
| P6.N3 | three families | BLOCKED | BLOCKED |
| P6.N4 | one Higgs doublet | BLOCKED | BLOCKED |
| P6.N5 | Yukawa / masses | BLOCKED | BLOCKED |
| P6.N6 | gauge kinetic / couplings | BLOCKED | BLOCKED |


Historical path record in the pinned tree: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CFS_TWOTIER/PATH_STATUS.md

## P7 — CDT / EJP

Terminal: `FINITE_EXACT + CONDITIONAL_PROVED; LOCAL_SM_DERIVED_OVER[B89_scoped + e_A1 + o]; PHYSICAL_UNRESOLVED`.

P7 places the actual Albert pair fibrewise over a finite causal triangulation. The section triple is pointwise; base incidence, reversal, averaging and refinement maps are separately tested for preservation. A base permutation is not the antilinear pair exchange $\kappa$. Averaging does not generally preserve the product. The selected Albert Peirce-half carrier is bi-Cayley, and the local marked-pair chain can then construct the represented SM algebra. [Session69CausalJordanPaths:12–18](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session69CausalJordanPaths.java#L12-L18) [Session69CausalJordanPaths:64–108](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session69CausalJordanPaths.java#L64-L108)

The recent P7 development uses native pure-spinor source configurations, Clifford/polarization maps, actual source incidence and generated modules. The S118 cyclic carrier is not selected by a requested rank-three input. S120–S122 retain all coefficients and make operator leakage, sign-certificate conditions and raw-versus-marked isotropy explicit. These are positive source-dependent advances, but a physical source geometry, canonical connection, field/domain/$J$ identification and all-P7 arrows are not thereby supplied.

The local terminal and global physical terminal are different. STRICT remains `SM_STRUCT_CONDITIONAL_GRAPH_ONLY[P*]`; the source-edge/orientation local result is scoped separately. Jordan rank $3\to2$ still needs an independently proved spatial-dimension bridge before it can mean geometric dimension reduction. AD-150 and AD-229 remain unclosed. The substantial P7 narrative is not used to fill P8/P9 gaps by analogy.

Exact historical gate rows (Session70; not a fresh S122 decision):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P7.N1 | chiral fermion carrier | BLOCKED | CONDITIONAL |
| P7.N2 | gauge group | BLOCKED | CONDITIONAL |
| P7.N3 | three families | BLOCKED | BLOCKED |
| P7.N4 | Higgs / EWSB | BLOCKED | BLOCKED |
| P7.N5 | Yukawa | BLOCKED | CONDITIONAL |
| P7.N6 | gauge kinetic (continuum) | BLOCKED | BLOCKED |


Historical path record in the pinned tree: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CDT_EJP/PATH_STATUS.md

## P8 — CST / EJP

Terminal: `FINITE_EXACT[fibres/maps]; UNDERDETERMINED[selector]; PHYSICAL_UNRESOLVED`.

P8 attaches the Albert pair to elements of a finite causal set independently of P2, P5 and P7. Restriction to an induced subposet is a pair homomorphism. Order automorphisms act by fibre permutation. By contrast a summed link operator must satisfy the full coefficient homomorphism criterion; the diamond gives failures that a chain need not have. A causal Green operator is not converted to a Jordan automorphism merely by existing as a matrix. [Session69CausalJordanPaths:1–224](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session69CausalJordanPaths.java#L1-L224) [Session70CausalEJP:1–243](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session70CausalEJP.java#L1-L243)

The order alone does not select a unique tripotent. The original controls exhibit distinct invariant diagonal selections on the same poset. Later invariant-function minimizers retain exceptional/frame degeneracies. Conditional selected-vertex bi-Cayley representation results are available only after this gap is declared, not as native order-derived Standard Model fields.

No structure-preserving CST-to-CDT equivalence is established. Ordering-fraction estimates and constant fibre Jordan rank are different quantities. Lorentz/spin fields, physical three families, Higgs vacuum and continuum gauge action remain unproved here. The terminal is a finite exact fibre/map programme with an underdetermined source selector and blocked physical gates. Recent P7 source-action theorems may be compared as mathematics but are not credited to P8 without the missing map.

Exact historical gate rows (Session70; not a fresh S122 decision):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P8.N1 | chiral fermion carrier | BLOCKED | CONDITIONAL |
| P8.N2 | gauge group | BLOCKED | CONDITIONAL |
| P8.N3 | three families | BLOCKED | BLOCKED |
| P8.N4 | Higgs / EWSB | BLOCKED | BLOCKED |
| P8.N5 | Yukawa | BLOCKED | CONDITIONAL |
| P8.N6 | gauge kinetic (continuum) | BLOCKED | BLOCKED |


Historical path record in the pinned tree: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CST_EJP/PATH_STATUS.md

## P9 — CFS / EJP

Terminal: `FINITE_EXACT[Jordan embeddings]; UNDERDETERMINED[unit/minimizer]; PHYSICAL_UNRESOLVED`.

The source is a finite Hermitian-operator model. Choosing an octonion unit $e_k$ embeds the complex Hermitian $3\times3$ carrier into the rational Albert construction. The embedding preserves the Jordan product; different units give different images. The source action does not thereby select the unit. Trace/norm identities can agree under this map without all spectral absolute-value functionals becoming polynomial Jordan invariants. [Session69CausalJordanPaths:1–224](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session69CausalJordanPaths.java#L1-L224) [Session70CausalEJP:1–243](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session70CausalEJP.java#L1-L243)

The distinction between $L_x$ and $[L_x,L_y]$ is essential: Jordan multiplication operators need not be derivations, while the appropriate commutators are inner derivations. Finite idempotent minimizers can remain degenerate under the exceptional symmetry. A Peirce-zero corner can have lower algebraic rank without providing a physical two-dimensional boundary carrier or an independently defined spatial map.

Thus P9 has an actual Jordan embedding and finite invariant/variational content, not merely a comparison by names. It has no proved source-selected tripotent, physical 16-state field identification, generation-three theorem or continuum dynamics. Conditional shared exceptional representation results enter only through the selected algebraic fibre and their own real-form hypotheses. P3's Pauli map and P6's nucleus representation are different constructions and are not substituted for this one.

Exact historical gate rows (Session70; not a fresh S122 decision):

| Gate | Scope | Author | All extensions |
|---|---|---|---|
| P9.N1 | chiral fermion carrier | BLOCKED | CONDITIONAL |
| P9.N2 | gauge group | BLOCKED | CONDITIONAL |
| P9.N3 | three families | BLOCKED | BLOCKED |
| P9.N4 | Higgs / EWSB | BLOCKED | BLOCKED |
| P9.N5 | Yukawa | BLOCKED | CONDITIONAL |
| P9.N6 | gauge kinetic (continuum) | BLOCKED | BLOCKED |


Historical path record in the pinned tree: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CFS_EJP/PATH_STATUS.md