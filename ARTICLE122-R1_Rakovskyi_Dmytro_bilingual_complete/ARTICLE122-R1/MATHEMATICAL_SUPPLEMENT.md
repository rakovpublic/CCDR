---
title: "Mathematical Supplement — ARTICLE122-R1"
subtitle: "Jordan foundations and the nine CCDR paths"
author: "Rakovskyi Dmytro"
lang: en-GB
---

This is a separate supplement to the bilingual article. Proofs establish only their explicit hypotheses. The contract inventory in Part I is a source index, not an independent proof of every class. Source identifiers and verbatim contracts retain their original language.


# A. Jordan algebra, exact conventions and proofs

## A.1 — J01: Actual rational Albert carrier and product

`FINITE_EXACT`; Paths: P7, P8, P9.

**Statement.** The stored 27 coordinates are a Hermitian octonion matrix, with product A∘B=(AB+BA)/2.

**Hypotheses.** Native division-octonion multiplication/conjugation table; rational arithmetic without overflow.

**Proof / reconstruction.** This is an executable definition, not a new abstract theorem. Conjugation reverses each two-factor octonion product. Swapping matrix indices therefore sends AB to BA under adjoint, so the symmetrized matrix is Hermitian. The diagonal is rational and the six off-diagonal entries are determined by three octonions: 3+3·8=27. Commutativity follows by swapping A and B. The Jordan identity requires the additional standard Albert identity or its full coefficient certificate; it does not follow from commutativity alone.

**Source.** [AlbertJordanElement.jordan](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/linear/AlbertJordanElement.java#L21-L35). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** No physical meaning is implied by 27 coordinates. General identity proof not replaced by a few examples.

## A.2 — J02: Primitive Albert Peirce dimensions and projectors

`GENERAL_PROVED + FINITE_EXACT`; Paths: P7, P8, P9.

**Statement.** For e=diag(1,0,0), L_e has eigenvalue multiplicities (1,16,10) at (1,1/2,0). P₁=2L_e²−L_e, P½=4(L_e−L_e²), P₀=I−3L_e+2L_e².

**Hypotheses.** The specific rational carrier and displayed primitive diagonal idempotent; characteristic not 2.

**Proof / reconstruction.** Direct multiplication gives L_e(a,b,c,x,y,z)=(a,0,0,x/2,y/2,0). Thus a is the 1-space, x,y give sixteen half-eigenvectors, and b,c,z give ten zero-eigenvectors. Substituting each eigenvalue into the three interpolation polynomials gives 1 on its own space and 0 on the others; their sum is I and their products vanish pairwise. This is a full coordinate proof for this carrier, not a random test.

**Source.** [AlbertJordanElement.jordan](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/linear/AlbertJordanElement.java#L21-L35). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** These are not the bi-Cayley (1,10,5) dimensions and not spatial dimensions.

## A.3 — J03: Conditional cubic adjoint inverse

`CONDITIONAL_PROVED`; Paths: P7, P8, P9.

**Statement.** If the implemented cubic residual vanishes and N(A)≠0, then A∘(A#/N(A))=1.

**Hypotheses.** A#=A²−t(A)A+s(A)1; A³=A∘A²; the stated zero residual.

**Proof / reconstruction.** Bilinearity gives A∘A#=A³−t(A)A²+s(A)A. The zero residual says this equals N(A)1. Divide by nonzero N(A). This proves the implication and does not silently certify the cubic identity for every input. The native conventional Albert theorem supplies that stronger identity when its standard hypotheses are invoked.

**Source.** [AlbertJordanElement.inverse](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/linear/AlbertJordanElement.java#L29-L35). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** N=0 is rejected. Existence of residual() is not a universal certificate.

## A.4 — J04: Multilinear pair-identity exhaustion

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7, P8, P9.

**Statement.** For fixed structure tensors, a successful exact zero check on every basis five-tuple proves the multilinear Jordan-pair identity on the full carrier.

**Hypotheses.** Both signs and all basis five-tuples checked; common denominators handled exactly; no unchecked overflow.

**Proof / reconstruction.** Let F(a,b,c,d,e) be the difference of the two sides of the pair identity. Each structure-tensor contraction is linear in each of its five arguments. Expand a=Σa_i e_i and similarly the other arguments. F is the sum of the coefficient products times F(e_i,e_j,e_k,e_l,e_m). If every latter value is zero, every F is zero. The checked integer implementation must retain exact scaling and reject overflow. A constructor not running this loop supplies no such certificate.

**Source.** [JordanPairStructure.pairIdentity](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/JordanPairStructure.java#L125-L150). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** This is a theorem about successful exhaustion, not a fresh run of the full Albert certificate in this edition.

## A.5 — J05: Inner-operator closure from the pair identity

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7, P8, P9.

**Statement.** [D(a,b),D(c,d)]=D(D(a,b)c,d)−D(c,D(b,a)d); δ(a,b)=(D(a,b),−D(b,a)) closes under commutator.

**Hypotheses.** A certified Jordan pair over a characteristic-zero field; D(a,b)z={a,b,z}.

**Proof / reconstruction.** Apply the pair identity to z and move D(c,d)D(a,b)z to the left. Equality on every z proves the operator identity. Apply the same identity to the opposite sign to obtain closure simultaneously on V−. Bilinearity then gives the displayed span closure. The TKK Lie algebra uses V+⊕g₀⊕V− with same-grade brackets zero, [x+,y−]=δ(x,y), and the indicated actions. Jacobi with one zero-grade entry follows from the operator identity; Jacobi with two positive and one negative follows from symmetry of the outer triple slots, and the other signs follow similarly. This proves the algebraic construction under the pair hypotheses, not the name of a real form.

**Source.** [JordanPairStructure.innerDerivations](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/JordanPairStructure.java#L176-L201). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Exceptional type and real form require additional structural certificates, not dimension alone.

## A.6 — J06: Quadratic representation is an explicit Jordan operator

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7, P8, P9.

**Statement.** U_x=2L_x²−L_{x²} is quadratic in x; U_1=I and U_e=L_e(2L_e−I)=P₁ for the displayed Albert idempotent.

**Hypotheses.** Unital Jordan product; this is a mathematical reconstruction from native multiplication, not a separately certified registry operation.

**Proof / reconstruction.** L_x is linear in x, while x² is quadratic. Thus the displayed formula is quadratic. L_1=I yields U_1=2I−I. For e²=e, U_e=2L_e²−L_e, the first Peirce projector by J02. No universal automorphism-group assertion is inferred from this calculation.

**Source.** [AlbertJordanElement.jordan](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/linear/AlbertJordanElement.java#L21-L35). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** No separate U_x registration was established; this record is a derived operator formula, not invented executable provenance.

Trace, norm and matrix-parenthesis conventions are given in main §§6–9. Bi-Cayley row and column products have different parentheses; the failing literal column convention is a retained control. No dimension coincidence proves a pair identity.

[ExceptionalJordanPairs:137–188](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/ExceptionalJordanPairs.java#L137-L188)

## A.7. Explicit bi-Cayley triple products

Let V⁺ be rows and V⁻ columns over O⊗K. For x,z∈V⁺ and y∈V⁻,

$$\{x,y,z\}_{+,j}=\frac12\sum_{i=0}^1\bigl(x_i(y_i z_j)+z_i(y_i x_j)\bigr).$$

For x,z∈V⁻ and y∈V⁺:

$$\{x,y,z\}_{-,i}=\frac12\sum_{k=0}^1\bigl((x_i y_k)z_k+(z_i y_k)x_k\bigr).$$

Parentheses in every summand are mandatory. No extra complex conjugation is inserted between the independent grades; conjugation belongs to the separate κ. The column w=(w₀,w₁) embeds in the half-Peirce space of diag(0,0,1) by A₀₂=w₀, A₁₂=w₁ with all other independent coordinates zero. This is an explicit linear embedding; preservation of a particular triple product requires its certificate, not only the coordinate formula. The minimal seed uses (1+i e₁)/2.

[ExceptionalJordanPairs:130–196](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/ExceptionalJordanPairs.java#L130-L189)


# B. Nine-path mathematical inventory

## B.P1 — CDT / DA/O

`FINITE_EXACT + CONDITIONAL_PROVED; PHYSICAL_UNRESOLVED`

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


Historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CDT_DAO/PATH_STATUS.md

## B.P2 — CST / DA/O

`FINITE_EXACT; OBSTRUCTED[faithful incidence map]; PHYSICAL_UNRESOLVED`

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


Historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CST_DAO/PATH_STATUS.md

## B.P3 — CFS / DA/O

`FINITE_EXACT[Pauli map]; UNDERDETERMINED[selection]; PHYSICAL_UNRESOLVED`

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


Historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CFS_DAO/PATH_STATUS.md

## B.P4 — CDT / Two-Tier

`FINITE_EXACT[operator/selector]; OBSTRUCTED[full embedding]; PHYSICAL_UNRESOLVED`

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


Historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CDT_TWOTIER/PATH_STATUS.md

## B.P5 — CST / Two-Tier

`FINITE_CONTROL + DECLARED_INPUT; OBSTRUCTED[full embedding]; PHYSICAL_UNRESOLVED`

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


Historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CST_TWOTIER/PATH_STATUS.md

## B.P6 — CFS / Two-Tier

`FINITE_EXACT[Pauli operator map]; FROZEN/HISTORICAL; PHYSICAL_UNRESOLVED`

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


Historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CFS_TWOTIER/PATH_STATUS.md

## B.P7 — CDT / EJP

`FINITE_EXACT + CONDITIONAL_PROVED; LOCAL_SM_DERIVED_OVER[B89_scoped + e_A1 + o]; PHYSICAL_UNRESOLVED`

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


Historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CDT_EJP/PATH_STATUS.md

## B.P8 — CST / EJP

`FINITE_EXACT[fibres/maps]; UNDERDETERMINED[selector]; PHYSICAL_UNRESOLVED`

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


Historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CST_EJP/PATH_STATUS.md

## B.P9 — CFS / EJP

`FINITE_EXACT[Jordan embeddings]; UNDERDETERMINED[unit/minimizer]; PHYSICAL_UNRESOLVED`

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


Historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CFS_EJP/PATH_STATUS.md

Methods, registration sites and mentioning test files are in the catalogue under each source class. Empty fields mean no established link, not an invented certificate.


# C. DA/O, Two-Tier and EJP foundations

## C.1 — T01: Associator obstruction to faithful multiplicative embedding

`GENERAL_PROVED + OBSTRUCTED`; Paths: P4, P5, P6.

**Statement.** A nonassociative algebra with a nonzero associator has no injective multiplicative map into an associative algebra.

**Hypotheses.** Multiplicative map preserves both products with their parentheses.

**Proof / reconstruction.** f((ab)c−a(bc))=(f(a)f(b))f(c)−f(a)(f(b)f(c))=0 by associativity of the target. Injectivity would force the associator to vanish, contradiction. Operator representations of associative subalgebras and merely linear embeddings are not excluded.

**Source.** [TwoTierAssociatorOperatorAlgebra.getAssociatorBasis](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/TwoTierAssociatorOperatorAlgebra.java#L134-L159). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Scoped to full multiplicative embeddings; not a no-go for every Two-Tier revision.

The code uses K=Q(i), two 32-coordinate blocks and (a+bu)(c+du)=(ac+bα(d))+(ad+bα(c))u. DA/O and Two-Tier are not thereby identical research paths: coefficient carriers may overlap while operator targets, boundary conditions and admissible morphisms differ.

[RationalDixonZ2:130–177](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/RationalDixonZ2.java#L130-L177)


# D. Clifford, Fock, spinorial and equipped results

## D.1 — J07: Actual annihilator/Fock intertwining criterion

`CONDITIONAL_PROVED + FINITE_EXACT`; Paths: P7.

**Statement.** An invertible parity-split creation-monomial map intertwining every Clifford generator intertwines the full represented Clifford algebra; its even part identifies the 16-dimensional chiral carriers.

**Hypotheses.** Actual pure vacuum, five-dimensional isotropic annihilator L, normalized Witt dual R, LᵀFR=I, RᵀFR=0; each generator identity checked.

**Proof / reconstruction.** If Tρ(g_j)=σ(g_j)T for every generator, repeatedly substitute to get Tρ(g_i…g_k)=σ(g_i…g_k)T. Linear extension proves the identity for the generated algebra. Rank sixteen in each parity block makes the relevant maps isomorphisms. The source code constructs T from ordered creation monomials, rather than selecting an arbitrary equal-dimensional map. Opposite grades use the bilinear trace dual, not an antilinear κ.

**Source.** [Session110JordanBridge.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110JordanBridge.java#L29-L30). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Vacuum, determinant and frame choices are retained; no global physical field functor is inferred.

## D.2 — T08: Ordinary-kinetic covariance is equipped

`CONDITIONAL_PROVED`; Paths: P7.

**Statement.** The pointwise first-jet kinetic construction transforms covariantly with its supplied gauge/spin connection and frame.

**Hypotheses.** Actual local field, Clifford matrices, J, connection and derivative slots; no global domain is asserted.

**Proof / reconstruction.** This is a reconstruction of the source contract and its finite identities, not an independent existence proof for the connection. Matrix conjugation of the operator together with congruence of the pairing preserves the represented bilinear. Omitting derivatives of a moving frame would invalidate the covariant derivative law; the source first-jet machinery retains these data. Full global functional-analytic claims are outside this record.

**Source.** [Session117OrdinaryKinetics.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session117OrdinaryKinetics.java#L58-L59). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Supplied connection and local jet data are not source-derived physics.


# E. Source geometry and local reduction

## E.1 — J08: Fibre-pair coefficient criterion

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7, P8, P9.

**Statement.** For pointwise triple sections, a base pair map (A,B) preserves the product iff A_xv B_xw A_xu=δ_v=w=u A_xv (and the opposite-sign condition), provided the triple is nonzero.

**Hypotheses.** A,B act only on base coefficients, with identity on the fixed nonzero fibre pair.

**Proof / reconstruction.** Choose three sections supported separately at v,w,u. The triple after mapping has coefficient A_xv B_xw A_xu multiplying their fibre triple. Mapping the original pointwise triple gives zero unless all three vertices coincide, then coefficient A_xv. This proves necessity by choosing a nonzero fibre triple. Expand arbitrary sections to obtain sufficiency. Thus permutation and restriction maps can pass, but unnormalized averaging or a multi-link sum generally cannot.

**Source.** [Session69CausalJordanPaths.homomorphismDefects](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session69CausalJordanPaths.java#L24-L49). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** No arbitrary causal propagator or averaging map is a Jordan-pair morphism.

## E.2 — T02: Cyclic source module and source-label rank

`CONDITIONAL_PROVED + FINITE_EXACT`; Paths: P7.

**Statement.** The module generated by the source-label tuple under the full endomorphism action on S+ identifies with Hom(W,S+), W=span{p_v}. Its dimension is 16·dim W.

**Hypotheses.** The actual 16-state carrier and generated full endomorphism action used by the construction; actual linear source relations.

**Proof / reconstruction.** Evaluation sends F∈Hom(W,S+) to (F(p_v))_v. It is injective because the p_v span W. Every F extends to an endomorphism of S+ after choosing a complement to W, so its tuple lies in the cyclic End(S+) orbit span. Conversely any endomorphism tuple respects every relation among the p_v and hence defines F. Rank r is read from the actual seed matrix, not imposed as a target family count. The theorem needs the full generated endomorphism action; a smaller algebra could yield a smaller orbit.

**Source.** [Session118GeneratedSource.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session118GeneratedSource.java#L76-L77). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Not a theorem that physical generations equal r or that r=3.

## E.3 — T03: Restriction versus compression

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** For RI=1, D preserves im I iff (1−IR)DI=0; then the represented restriction is RDI.

**Hypotheses.** Finite linear spaces and an actual inclusion/retraction pair.

**Proof / reconstruction.** If DI=IE, applying R gives E=RDI and applying 1−IR gives zero. Conversely zero leakage says DI=IRDI=I(RDI). Compression always exists but without this equation is not restriction.

**Source.** [Session119SourceDomain.restrict](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session119SourceDomain.java#L114-L139). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Leakage is computed rather than projected away.


# F. Fermion actions, symmetries and local anomalies

## F.1 — T04: Grassmann Hessian and exact action normalization

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** B_vw=M_v†G_vD_vw, H=α(B−Bᵀ), and ½ψᵀHψ=αψᵀBψ for independent odd generators.

**Hypotheses.** The exact caller-supplied local J, pairing, frames and full D of the same parent action; characteristic zero.

**Proof / reconstruction.** Relabel i↔j in Σψ_i B_ji ψ_j and use ψ_jψ_i=−ψ_iψ_j. The diagonal squares vanish, so ψᵀBᵀψ=−ψᵀBψ. Multiplication by α/2 gives the equality. The ordinary transpose belongs to this algebraic antisymmetrization; complex conjugation is already encoded in M†G. A degenerate G does not invalidate this identity. Pullback ψ=Iξ gives H_red=IᵀHI, regardless of D-invariance of im I.

**Source.** [Session120SourceFermionAction.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120SourceFermionAction.java#L122-L123). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Not a physical on-shell reduction; local data and α remain supplied.

## F.2 — T05: Strict versus action-only infinitesimal symmetry

`CONDITIONAL_PROVED`; Paths: P7.

**Statement.** The strict solution space is a subspace of the full action-only stabilizer; Hessian invariance does not imply separate D,J,G preservation.

**Hypotheses.** Same represented affine action, full scalar polynomial and caller field/kinetic data.

**Proof / reconstruction.** Differentiate a linear change ψ↦(1+tX)ψ: δH=XᵀH+HX. For each scalar coefficient add the induced scalar mixing term. These, the scalar kinetic and potential coefficient equations define the action-only kernel. Strict preservation appends [D,X]=0, M Xbar−XM=0, X†G+GX=0 and profile conditions, hence gives a subspace. Stabilizers of the full polynomial representation close under commutator because the derivative action is a Lie representation. Nondegeneracy/positivity of any computed invariant trace form is an additional test, not an input replacement.

**Source.** [Session121ActionSymmetry.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session121ActionSymmetry.java#L88-L89). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** No complete disconnected finite-group or physical gauging conclusion.

## F.3 — T06: Graded local anomaly tensor

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** ℓ(X)=Tr ΓX and A(X,Y,Z)=Tr ΓX{Y,Z} are invariant linear and symmetric cubic tensors when Γ commutes with the represented Lie algebra.

**Hypotheses.** Γ²=I, complex-linearity and [Γ,X]=0 for every generator; finite represented matrices.

**Proof / reconstruction.** Cyclicity and Γ-commutation give Tr ΓXYZ=Tr ΓYZX=Tr ΓZXY. Adding the reversed term proves full symmetry of A. Summing insertion of [T,·] in each argument equals Tr Γ[T,X{Y,Z}]=0; this is the Ward identity. Likewise ℓ([T,X])=0. These identities justify invariant local diagnostics. Their vanishing is a separate computed property, not a consequence of invariance.

**Source.** [Session121GradedAnomalies.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session121GradedAnomalies.java#L42-L43). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** No integrated/global anomaly cancellation follows.

## F.4 — T07: Local hypercharge trace control

`FINITE_EXACT`; Paths: P7, P8, P9.

**Statement.** For dimensions (6,3,3,2,1,1) and integer 6Y=(1,−4,2,−3,6,0), Tr Y=Tr Y³=0.

**Hypotheses.** The selected represented local module and its orientation convention; not all unmarked sources.

**Proof / reconstruction.** For 6Y the linear sum is 6−12+6−6+6=0; the cubic sum is 6−192+24−54+216=0. Dividing by 6 or 216 gives the displayed traces. Mixed nonabelian tensors require the actual nonabelian matrices. The numerical table does not independently prove that source fields possess these charges.

**Source.** [BiCayleyStandardModelChain.get](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/BiCayleyStandardModelChain.java#L34-L59). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Physical interpretation and global charge lattice remain separate.


# G. Overlap, Wilson, holonomy and native isotropy

## G.1 — T13: Unique weighted spectral sign certificate

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** If G>0, H#=H, ε²=I, ε#=ε, [H,ε]=0 and GHε>0, then H is invertible and ε is its unique spectral sign.

**Hypotheses.** # denotes G-adjoint; finite matrices; ε=p(H) is a rational certificate when available.

**Proof / reconstruction.** Conjugate by G½ to turn H and ε into commuting Hermitian matrices. Simultaneously diagonalize: h_j∈R, e_j∈{−1,1}. Positive GHε is equivalent by congruence to h_j e_j>0. Thus h_j≠0 and e_j=sign(h_j). This determines ε uniquely even on repeated eigenspaces. Polynomial commutation is automatic but is still verified in the implementation. Failure of a chosen rational p does not contradict existence of the spectral sign over R or C.

**Source.** [Session122OverlapSource.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122OverlapSource.java#L82-L97). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Strict positivity is essential; indefinite/degenerate G from S120 is insufficient.

## G.2 — T14: Ginsparg–Wilson and modified grading identities

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** D=(I+γε)/a, γ²=ε²=I, γ#=γ, ε#=ε imply γD+Dγ=aDγD, D#=γDγ, γhat=−ε, γhat²=I and Dγhat=−γD.

**Hypotheses.** Finite carrier with G>0, real a>0; no assumption [γ,ε]=0.

**Proof / reconstruction.** Expand a²DγD=(I+γε)γ(I+γε)=2γ+ε+γεγ. This is a(γD+Dγ). Taking weighted adjoints gives D#=(I+εγ)/a=γDγ. Also γ(I−aD)=−ε and D(−ε)=−(ε+γ)/a=−γD. Only involution squares were used. Thus ordinary anticommutation is not valid in general.

**Source.** [Session122OverlapSource.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122OverlapSource.java#L82-L97). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Domain and codomain gradings differ; no continuum chirality theorem.

## G.3 — T15: Normality and finite index

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** D is G-normal and index=(Trγ−Trε)/2=Tr γ(I−aD/2)=Tr(γ|ker D).

**Hypotheses.** The finite positive-metric hypotheses and identities of T14.

**Proof / reconstruction.** V=γε is G-unitary, V#=εγ=V⁻¹, so D=(I+V)/a is normal. The middle trace equals ½Tr(γ−ε) directly. Work in a G-orthonormal basis. γVγ=V† pairs every nonreal eigenvalue z of V with zbar, and γ has zero diagonal trace between the distinct paired eigenspaces. On V=+1, I−aD/2=0. On V=−1, D=0 and the trace contribution is γ. These exhaust the unitary spectrum, proving the kernel formula and integrality as a difference of ±1 chiral kernel dimensions.

**Source.** [Session122OverlapSource.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122OverlapSource.java#L82-L97). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Index is not number of physical generations; full off-shell fields remain.

## G.4 — T16: Weighted graph Laplacian positivity

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** For actual links U:t→s and W_e=w_eG_s>0, L=G⁻¹B†WB has L#=L and ker L=ker B.

**Hypotheses.** G_v>0; w_e>0; (Bψ)_e=ψ_s−U_eψ_t; finite graph.

**Proof / reconstruction.** GL=B†WB is Hermitian, proving weighted self-adjointness. The quadratic form is ψ†GLψ=(Bψ)†W(Bψ)≥0. It vanishes exactly for Bψ=0 by strict positivity of W. If Lψ=0 it vanishes; if Bψ=0 then Lψ=0. No commutation with an odd kinetic operator was needed.

**Source.** [Session122ConnectionWilson.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L121-L127). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Weights and links are supplied, not derived physical geometry.

## G.5 — T17: Odd edge operator and Wilson Hermiticity

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** With Q_st+=wCU and Q_ts+=−(wCU)#, Q#=−Q and γQ=−Qγ. For D_W=Q+rL, D_W#=γD_Wγ.

**Hypotheses.** U†G_sU=G_t, γ_sU=Uγ_t; C#=C and {C,γ_s}=0; γ_v self-adjoint involutions.

**Proof / reconstruction.** The reverse block is defined as the negative endpoint-metric adjoint, so skew-adjointness holds edge by edge and survives summation. γ_sCU=−CUγ_t proves oddness, including reverse blocks. The incidence relation Bγ=γ_edge B gives [L,γ]=0 because links intertwine the gradings. Hence D_W#=−Q+rL=γ(Q+rL)γ. This is a construction theorem conditional on the given equipment.

**Source.** [Session122ConnectionWilson.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L121-L127). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** J/link compatibility can have a nonzero defect; it is not silently imposed.

## G.6 — T18: Noncommuting Wilson square

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** For R=rL−mI, H=γ(Q+R) obeys H²=R²−Q²+[R,Q].

**Hypotheses.** [R,γ]=0, {Q,γ}=0, γ²=I.

**Proof / reconstruction.** H²=γ(Q+R)γ(Q+R)=(R−Q)(R+Q)=R²−Q²+RQ−QR. The commutator is r[L,Q] and does not vanish for generic equipped graph data. Dropping it changes the operator and its sign problem.

**Source.** [Session122ConnectionWilson.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L121-L127). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Commuting toy controls do not justify general commutation.

## G.7 — T19: Forest and holonomy characterization of parallel sections

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** Choose one root per component and tree transports F_v. E embeds root variables as ψ_v=F_v z_root; cycle equations Zz=0 give ker B=E ker Z.

**Hypotheses.** Invertible finite links, a spanning forest, the actual edge orientation U:t→s.

**Proof / reconstruction.** The tree equations uniquely propagate root values using U or U⁻¹. Substituting ψ_v=F_vz into every remaining edge gives (F_s⁻¹U_eF_t−I)z=0. Stack these into Z. Every parallel section is uniquely obtained this way, and every root vector in ker Z solves all edges. E is injective because its root blocks are identity. Combining T16 proves ker L=ker B=E ker Z. Different forests change root coordinates, not the actual subspace.

**Source.** [Session122ConnectionWilson.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L121-L127). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Parallel-section dimension is not family number.

## G.12 — T20: Parallel endomorphisms as a simultaneous commutant

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** Parallel vertex endomorphisms correspond to root endomorphisms commuting with all based holonomies.

**Hypotheses.** Same equipped connection as T19 and endomorphism transport T_sU=UT_t.

**Proof / reconstruction.** Tree equations give T_v=F_v A F_v⁻¹. A non-tree edge then gives A(F_s⁻¹UF_t)=(F_s⁻¹UF_t)A. Conversely any simultaneous commutant element defines a parallel endomorphism. Addition and composition agree, giving an algebra isomorphism componentwise. Its skew-adjoint part is a compact infinitesimal symmetry only relative to the supplied positive metric.

**Source.** [Session122ConnectionWilson.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L121-L127). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Not automatically the physical gauge algebra.

## G.8 — T09: Native isotropy kernel definitions

`FINITE_EXACT`; Paths: P7.

**Statement.** Point, ray and span stabilizers are full rational kernels in the 45-dimensional native D5 generator coordinates.

**Hypotheses.** Actual pure source spinors and compact real represented D5; no ambient iI adjoined.

**Proof / reconstruction.** The point conditions are the real and imaginary coefficients of Xp_v=0. A ray condition eliminates its scalar using projection or proportionality equations. A span condition projects XW to the quotient S+/W. All are linear in the 45 generator coefficients, so exact rational kernel solving gives their complete finite solution spaces. Lie closure follows because annihilating points, preserving rays or preserving W is closed under brackets.

**Source.** [Session122NativeIsotropy.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java#L51-L76). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Not a physical gauge selection. Independently reconstructed in C2.

## G.9 — T10: Native phase characters and Gram constraint

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** For skew-Hermitian X preserving each source ray, Xp_v=iλ_v p_v with real λ_v; nonorthogonal labels have equal λ_v. The character kernel is the point stabilizer.

**Hypotheses.** Nonzero spinors, positive Hermitian carrier and compact skew-Hermitian native action.

**Proof / reconstruction.** Skew-Hermiticity forces each eigenvalue on a preserved line to be imaginary. Differentiating ⟨p_v,p_w⟩ under X gives i(λ_w−λ_v)⟨p_v,p_w⟩=0. Hence λ is constant on connected components of the graph of nonzero Gram entries. Ray characters vanish exactly when all Xp_v vanish. Since commutators act trivially on a one-dimensional representation, λ([X,Y])=0. The number of independent characters is bounded by the number of Gram components, not graph-edge components.

**Source.** [Session122NativeIsotropy.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java#L51-L76). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Phase rank is not family count or physical hypercharge by itself.

## G.10 — T11: Hom action and trace

`GENERAL_PROVED + CONDITIONAL_PROVED`; Paths: P7.

**Statement.** On Hom(W,S+), L_X(C)=XC−CX_W and Tr L_X=r Tr_S X−16 Tr_W X_W=−16 Tr_W X_W for native traceless D5.

**Hypotheses.** W invariant under X; dim S+=16, dim W=r; natural source-and-target action, not left-only action.

**Proof / reconstruction.** Differentiate the natural action C↦g C (g|W)⁻¹. In a matrix-unit basis, left multiplication has trace r Tr_S X and right multiplication has trace 16 Tr_W X_W. Subtract. The tensor-product description S+⊗W* also proves the Lie representation identity. Equality of carrier dimensions with the older left-only representation does not remove the second term.

**Source.** [Session122NativeIsotropy.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java#L51-L76). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** No physical family or gauge identification follows.

## G.11 — T12: Scale-invariant central moment obstruction

`GENERAL_PROVED + FINITE_EXACT`; Paths: P7.

**Statement.** For a represented one-dimensional centre with Tr Z²≠0, μ=Tr Z⁴/(Tr Z²)² is invariant under conjugacy and nonzero central rescaling. CX-LINE4 raw and marked values 7/48 and 19/120 obstruct representation equivalence.

**Hypotheses.** Compared finite represented algebras have one-dimensional centres; an equivalence must map centre to centre.

**Proof / reconstruction.** Trace of powers is invariant under similarity. Replacing Z by cZ multiplies numerator and denominator by c⁴, leaving μ unchanged. Any Lie-algebra isomorphism underlying a representation equivalence sends a nonzero generator of a one-dimensional centre to cZ′. Unequal moments therefore contradict equivalence. The rational values themselves are exact finite replay data, not inferred from the equal dimensions 12 and 12.

**Source.** [Session122NativeIsotropy.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java#L51-L76). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** The obstruction concerns these representations, not every revised source model.

## G.13 — T21: Same-parent action and coordinate naturality

`CONDITIONAL_PROVED + FINITE_EXACT`; Paths: P7.

**Statement.** The overlap action uses the same parent M,G,α and replacement D; transporting all matrices under an invertible frame preserves the action by congruence.

**Hypotheses.** Actual source/action parent identity, not merely equal dimensions; all local equipment transformed.

**Proof / reconstruction.** If ψ=Fξ, the bilinear transforms as B′=FᵀBF and H′=FᵀHF, and ½ψᵀHψ=½ξᵀH′ξ. The antilinear real structure transforms as M′=F⁻¹M Fbar, the pairing as G′=F†GF and D′=F⁻¹DF; these give M′†G′D′=FᵀM†GDF. Positivity and sign conditions are invariant under the corresponding similarity/congruence. Transforming D alone would not suffice.

**Source.** [Session122OverlapSource.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122OverlapSource.java#L82-L97). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Naturality does not derive the physical frame, domain or real structure.


# H. Comparison, inequivalence and non-transfer

The full 14-feature, nine-column matrix is in `NINE_PATH_COMPARISON.md`; a transposed readable version follows. Statuses concern scoped constructions, not physical completion.

## H.P1

| Feature | Status |
|---|---|
| Jordan foundation | `FINITE_EXACT` |
| Source geometry | `FINITE_EXACT` |
| Exceptional realization | `UNAVAILABLE` |
| Clifford/spinor realization | `FINITE_EXACT` |
| Local SM algebra | `CONDITIONAL_PROVED` |
| Representation / fermion module | `CONDITIONAL_PROVED` |
| Lorentz structure | `CONDITIONAL_PROVED` |
| Physical family origin | `UNDERDETERMINED` |
| Scalar / Higgs representation | `OBSTRUCTED` |
| Physical gauge dynamics | `DECLARED_INPUT` |
| Anomaly conditions | `CONDITIONAL_PROVED` |
| Global group / lattice comparison | `CONDITIONAL_PROVED` |
| Physical interpretation | `UNDERDETERMINED` |
| Unresolved obligations | `OBSTRUCTED` |

## H.P2

| Feature | Status |
|---|---|
| Jordan foundation | `UNAVAILABLE` |
| Source geometry | `FINITE_EXACT` |
| Exceptional realization | `UNAVAILABLE` |
| Clifford/spinor realization | `FINITE_CONTROL` |
| Local SM algebra | `IMPORTED_CONDITIONAL_MAP` |
| Representation / fermion module | `IMPORTED_CONDITIONAL_MAP` |
| Lorentz structure | `NOT_ADEQUATELY_INVESTIGATED` |
| Physical family origin | `UNDERDETERMINED` |
| Scalar / Higgs representation | `UNAVAILABLE` |
| Physical gauge dynamics | `UNAVAILABLE` |
| Anomaly conditions | `IMPORTED_CONDITIONAL_MAP` |
| Global group / lattice comparison | `IMPORTED_CONDITIONAL_MAP` |
| Physical interpretation | `UNDERDETERMINED` |
| Unresolved obligations | `OBSTRUCTED` |

## H.P3

| Feature | Status |
|---|---|
| Jordan foundation | `UNAVAILABLE` |
| Source geometry | `FINITE_EXACT` |
| Exceptional realization | `UNAVAILABLE` |
| Clifford/spinor realization | `FINITE_CONTROL` |
| Local SM algebra | `IMPORTED_CONDITIONAL_MAP` |
| Representation / fermion module | `FINITE_EXACT` |
| Lorentz structure | `OBSTRUCTED` |
| Physical family origin | `UNDERDETERMINED` |
| Scalar / Higgs representation | `UNAVAILABLE` |
| Physical gauge dynamics | `UNAVAILABLE` |
| Anomaly conditions | `IMPORTED_CONDITIONAL_MAP` |
| Global group / lattice comparison | `IMPORTED_CONDITIONAL_MAP` |
| Physical interpretation | `UNDERDETERMINED` |
| Unresolved obligations | `OBSTRUCTED` |

## H.P4

| Feature | Status |
|---|---|
| Jordan foundation | `UNAVAILABLE` |
| Source geometry | `FINITE_EXACT` |
| Exceptional realization | `UNAVAILABLE` |
| Clifford/spinor realization | `FINITE_EXACT` |
| Local SM algebra | `IMPORTED_CONDITIONAL_MAP` |
| Representation / fermion module | `FINITE_EXACT` |
| Lorentz structure | `NOT_ADEQUATELY_INVESTIGATED` |
| Physical family origin | `UNDERDETERMINED` |
| Scalar / Higgs representation | `UNAVAILABLE` |
| Physical gauge dynamics | `UNAVAILABLE` |
| Anomaly conditions | `CONDITIONAL_PROVED` |
| Global group / lattice comparison | `IMPORTED_CONDITIONAL_MAP` |
| Physical interpretation | `UNDERDETERMINED` |
| Unresolved obligations | `OBSTRUCTED` |

## H.P5

| Feature | Status |
|---|---|
| Jordan foundation | `UNAVAILABLE` |
| Source geometry | `FINITE_EXACT` |
| Exceptional realization | `UNAVAILABLE` |
| Clifford/spinor realization | `FINITE_CONTROL` |
| Local SM algebra | `IMPORTED_CONDITIONAL_MAP` |
| Representation / fermion module | `DECLARED_INPUT` |
| Lorentz structure | `NOT_ADEQUATELY_INVESTIGATED` |
| Physical family origin | `UNDERDETERMINED` |
| Scalar / Higgs representation | `UNAVAILABLE` |
| Physical gauge dynamics | `UNAVAILABLE` |
| Anomaly conditions | `IMPORTED_CONDITIONAL_MAP` |
| Global group / lattice comparison | `IMPORTED_CONDITIONAL_MAP` |
| Physical interpretation | `UNDERDETERMINED` |
| Unresolved obligations | `OBSTRUCTED` |

## H.P6

| Feature | Status |
|---|---|
| Jordan foundation | `UNAVAILABLE` |
| Source geometry | `FINITE_EXACT` |
| Exceptional realization | `UNAVAILABLE` |
| Clifford/spinor realization | `FINITE_CONTROL` |
| Local SM algebra | `IMPORTED_CONDITIONAL_MAP` |
| Representation / fermion module | `FINITE_EXACT` |
| Lorentz structure | `NOT_ADEQUATELY_INVESTIGATED` |
| Physical family origin | `UNDERDETERMINED` |
| Scalar / Higgs representation | `UNAVAILABLE` |
| Physical gauge dynamics | `UNAVAILABLE` |
| Anomaly conditions | `IMPORTED_CONDITIONAL_MAP` |
| Global group / lattice comparison | `IMPORTED_CONDITIONAL_MAP` |
| Physical interpretation | `UNDERDETERMINED` |
| Unresolved obligations | `OBSTRUCTED` |

## H.P7

| Feature | Status |
|---|---|
| Jordan foundation | `FINITE_EXACT` |
| Source geometry | `FINITE_EXACT` |
| Exceptional realization | `FINITE_EXACT` |
| Clifford/spinor realization | `CONDITIONAL_PROVED` |
| Local SM algebra | `CONDITIONAL_PROVED` |
| Representation / fermion module | `CONDITIONAL_PROVED` |
| Lorentz structure | `DECLARED_INPUT` |
| Physical family origin | `UNDERDETERMINED` |
| Scalar / Higgs representation | `CONDITIONAL_PROVED` |
| Physical gauge dynamics | `DECLARED_INPUT` |
| Anomaly conditions | `CONDITIONAL_PROVED` |
| Global group / lattice comparison | `CONDITIONAL_PROVED` |
| Physical interpretation | `UNDERDETERMINED` |
| Unresolved obligations | `UNDERDETERMINED` |

## H.P8

| Feature | Status |
|---|---|
| Jordan foundation | `FINITE_EXACT` |
| Source geometry | `FINITE_EXACT` |
| Exceptional realization | `FINITE_EXACT` |
| Clifford/spinor realization | `IMPORTED_CONDITIONAL_MAP` |
| Local SM algebra | `IMPORTED_CONDITIONAL_MAP` |
| Representation / fermion module | `IMPORTED_CONDITIONAL_MAP` |
| Lorentz structure | `UNAVAILABLE` |
| Physical family origin | `UNDERDETERMINED` |
| Scalar / Higgs representation | `IMPORTED_CONDITIONAL_MAP` |
| Physical gauge dynamics | `DECLARED_INPUT` |
| Anomaly conditions | `IMPORTED_CONDITIONAL_MAP` |
| Global group / lattice comparison | `IMPORTED_CONDITIONAL_MAP` |
| Physical interpretation | `UNDERDETERMINED` |
| Unresolved obligations | `UNDERDETERMINED` |

## H.P9

| Feature | Status |
|---|---|
| Jordan foundation | `FINITE_EXACT` |
| Source geometry | `FINITE_EXACT` |
| Exceptional realization | `FINITE_EXACT` |
| Clifford/spinor realization | `IMPORTED_CONDITIONAL_MAP` |
| Local SM algebra | `IMPORTED_CONDITIONAL_MAP` |
| Representation / fermion module | `IMPORTED_CONDITIONAL_MAP` |
| Lorentz structure | `UNAVAILABLE` |
| Physical family origin | `UNDERDETERMINED` |
| Scalar / Higgs representation | `IMPORTED_CONDITIONAL_MAP` |
| Physical gauge dynamics | `DECLARED_INPUT` |
| Anomaly conditions | `IMPORTED_CONDITIONAL_MAP` |
| Global group / lattice comparison | `IMPORTED_CONDITIONAL_MAP` |
| Physical interpretation | `UNDERDETERMINED` |
| Unresolved obligations | `UNDERDETERMINED` |

Conditional bridges do not compose into a proved nine-way equivalence. The central-moment inequality T12 is a concrete representation-inequivalence obstruction, not a refutation of every future physical model.


# I. Reproduction, verification and source contracts

## I.1 — T22: Fresh independent S122 coefficient replay

`FINITE_CONTROL + FINITE_EXACT`; Paths: P7.

**Statement.** Pinned exported overlap, connection and native-isotropy controls pass separate Python reconstructions; counts and export hashes are recorded in evidence receipts.

**Hypotheses.** Committed exact JSON exports; Python rational complex arithmetic; no fresh Java export generation.

**Proof / reconstruction.** This is a reproducible finite verification statement, not a symbolic proof of every source implementation. The replay rebuilds operators from primitive exported data, then compares calculated identities and outputs. Independence is algorithmic within the shared export/schema; it does not independently establish that the physical CCDR source uniquely supplies those inputs. Later verifiers reuse base arithmetic and some controls; counts must not be summed.

**Source.** [Session122NativeIsotropy.construct](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java#L51-L76). The method is a source-search anchor, not a claim that this complete proof appears on that line.

**Limits.** Maven, full module, CI, Lean, Java8 NOT_RUN_TOOL_UNAVAILABLE.

## I.2. Exact effective author decisions

Verbatim committed record:

**AD-224** — YES — retain the default.

**AD-225** — SOURCE_CONDITIONAL.

**AD-226** — SEQUENTIAL CORE RETAINED.

**AD-227** — FIXED-ATLAS RECONCILIATION REQUIRED.

**AD-228** — REPORT BOTH; ADOPT NEITHER.

**AD-229** — NO IMPORTED E8 INDUCTION.

**AD-230** — NO NATIVE UPDATE-LAW ADOPTION YET. Scope: Parameterized candidate only; actual state/domain/evolution/coefficients/boundaries/source provenance required.

**AD-231** — NO SPECTRAL-FLAG PREMISE ADOPTION. Scope: Compute only from an actual operator and hypotheses; not a fold/gauge/physical-state substitute.

**AD-232** — NO UNIVERSAL TRANSPORTER ADOPTION. Scope: FOLD,POLAR,SIGMA,PAIRING,INTERTWINER distinct; no identity-filled missing arrows.

**AD-233** — YES — CONTROLLED THEORY REVISION IS AUTHORIZED. Scope: Original formulations preserved; independent rationale and rederivation, no target fitting.

**AD-234** — YES — AN OBSTRUCTION MAY TRIGGER A REVISED OBJECT OR MECHANISM. Scope: Keep scoped original no-go and prove the revised object independently.

**AD-235** — THE DISPLAYED SUBGROUP CHAIN MUST PASS EXACT GROUP-THEORETIC AUDIT. AN IMPOSSIBLE INCLUSION MUST BE CORRECTED OR REPLACED IN THE REVISED THEORY.

**AD-236** — THE THREE-DIRECTION CLAIM IS A SOURCE ASSERTION, NOT A FAMILY THEOREM.

**AD-237** — NO METRIC/TENSOR PROMOTION WITHOUT PROVENANCE.

`AD238_allocated=false` in this record. AD-150 fixes the original (A,J) stage; appending D does not answer that original inequality.

https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/audit/session120/AUTHOR_DECISIONS_S120_EXECUTION.json

## I.3. Receipts and verification boundaries

Full commands, hashes and outcomes are in `REPRODUCTION.md`, `ARTICLE_VERIFICATION_REPORT.md` and `evidence/`. Python rebuilds exported mathematical data; it does not execute Java. Counts from different verifiers are not added. Java/Maven, whole-module tests, CI, Lean, Java8 and a TeX compiler are unavailable. PDFs are genuine Chromium exports of HTML/MathML with equations retained. LibreOffice conversion was rejected because this installation omits OMML equations. DOCX retains editable native Word equations; TeX is delivered as source not compilation-verified.

## I.4. Mathematical source contracts S105–S122

The following are **verbatim source contracts**, not independently proved assertions. Each block has its file/hash, method anchors and registration sites. This index is wider than the proofs in A–G and does not conceal the bounded semantic audit.

### Session105TypedGraph

[groupimp/src/main/java/mathematics/jordan/Session105TypedGraph.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session105TypedGraph.java#L1-L44)

SHA256: `23517676ade934a632948b750720258bf8d1ae050309b03e919c53d9cf9287b1`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Orchestration only. All mathematics remains in existing owners and all outputs are obtained through normal MathTool/AlgebraFlow registered transfers.

Methods (signature lines): `public static <I,O> O transfer(ConcreteMathematics m,Algebra<I> a,I x,String op,Class<O> type){String prefix=a.getAlgebraName()+".",alias=op.startsWith(prefix)?op.substring(prefix.length()):op;if(a.ge` (L25); `public static FiniteAlgebraFieldAction.FoldPairResult geometry(ConcreteMathematics m,FiniteAlgebraFieldAction.FoldPairInput p){return transfer(m,m.localCarrierDescent.session105.geometryInputs,p,op("g` (L27); `public static ExteriorModuleFamily.SingletForms forms(ConcreteMathematics m,ExteriorModuleFamily f){return transfer(m,m.tannakianReconstruction.exteriorFamilies(),f,op("forms"),ExteriorModuleFamily.Si` (L28); `public static ExteriorModuleFamily.NeutralBranches neutralBranches(ConcreteMathematics m,ExteriorModuleFamily.SingletForms f){return transfer(m,m.localCarrierDescent.session105.forms,f,op("neutral-bra` (L29); `public static ExteriorModuleFamily.ScalarYukawa scalars(ConcreteMathematics m,ExteriorModuleFamily f){return transfer(m,m.tannakianReconstruction.exteriorFamilies(),f,op("scalars"),ExteriorModuleFamil` (L30); `public static ExteriorModuleFamily.CommonFamily families(ConcreteMathematics m,ExteriorModuleFamily.CommonFamilyRequest q){return transfer(m,m.localCarrierDescent.session105.familyInputs,q,op("familie` (L31); `public static LocalModuleLaws.FieldSkeleton skeleton(ConcreteMathematics m,LocalModuleLaws.FieldSkeletonRequest q){return transfer(m,m.localCarrierDescent.session105.skeletonInputs,q,op("skeleton"),Lo` (L32); `public static LocalCarrierDescentTheory.InternalTheorem compose(ConcreteMathematics m,LocalCarrierDescentTheory.InternalTheoremRequest q){return transfer(m,m.localCarrierDescent.session105.theoremInpu` (L33); `public static Result conditional(ConcreteMathematics m,FiniteAlgebraFieldAction.FoldPairInput pair,RationalVector edge){` (L38)

Registration: No direct owner established by indexer; inspect the consuming owner.

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session111SourceReductionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119SourceFoldJetsTest.java`; `groupimp/src/test/java/mathematics/jordan/Session109FiniteTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108PostC3Test.java`; `groupimp/src/test/java/mathematics/jordan/Session115CoupledTransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120SourceFermionActionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111TargetGradesTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117FoldDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116AdjointTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119VariationalDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122NativeIsotropyTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session112StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118GeneratedSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session105ComposedTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111SourceInteractionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119SourceDomainTest.java`; `groupimp/src/test/java/mathematics/jordan/Session109SourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110PolarizationTest.java`

### Session106Complements

[groupimp/src/main/java/mathematics/jordan/Session106Complements.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Complements.java#L1-L50)

SHA256: `13dcd26d6f8db3a72f73cff224c1a1cb3fe6a32a56ea24f89b92fc930d264927`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Complete actual negative-grade restrictions, explicit joint central kernel, Spin-sign obstruction and compatible real/dual/left-Weyl accounting.

Methods (signature lines): `public boolean valid(){return interactions.valid()&&lines.valid();}` (L16); `public List<RationalComplex[][][]> reducedScalarMaps(){List<RationalComplex[][][]> out=new ArrayList<>();for(RationalComplex[][][] a:reducedScalarMaps)out.add(Session106Couplings.cp(a));return out;}` (L22); `public RationalComplex[][][] colourFixedEmbedding(){return Session106Couplings.cp(colourFixedEmbedding);}public List<RationalComplex[][][]> conjugateAction(){List<RationalComplex[][][]> a=new ArrayLis` (L23); `public boolean valid(){return parents.valid();}public int[] spinSignWitness(){return spinSignWitness.clone();}` (L35); `public boolean pairedRealitySquare(int edge,int sector,RationalComplex[][][] v){Session106Descent.Arrow a=parents.interactions.parents.descent.arrows.get(edge);Session94Field K=Session94Field.fromRadi` (L38); `public static Result construct(Request q){need(q!=null&&q.valid(),"complete compatible parent diagram");Session106Interactions.Result y=q.interactions;Session106Descent.Vertex v=y.parents.descent.pare` (L46)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L34; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L35; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L73; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L74; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L91

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106CompletionTest.java`

### Session106Couplings

[groupimp/src/main/java/mathematics/jordan/Session106Couplings.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Couplings.java#L1-L101)

SHA256: `4c766fab496cadaa338f6b1bdf1e6db9c0a464f414052b1360ceaa01b86e2f6b`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual induced coefficient arrows and factored multilinear evaluators. Generic input provenance remains supplied here; Session106Generated retains the actual quotient provenance when these operations consume generated K.

Methods (signature lines): `public boolean valid(){return source!=null&&target!=null;}` (L29); `public RationalComplex[][][] matrix(){return cp(k);}public boolean valid(){return parents.valid();}` (L35); `public RationalComplex[][][] inverse(){return Session95Wedderburn.inv(Session94Field.fromRadicands(parents.radicands),k);}` (L37); `public Transport reverse(){Session94Field K=Session94Field.fromRadicands(parents.radicands);List<RationalComplex[][][]> rs=new ArrayList<>(),as=new ArrayList<>();for(RationalComplex[][][] r:parents.si` (L38); `public static Transport induce(TransportRequest q){need(q!=null&&q.valid(),"transport request");ExteriorModuleFamily f=q.source.parents.family;Session94Field K=Session94Field.fromRadicands(q.radicands` (L40); `public static void cell(List<Transport> path){need(path!=null&&!path.isEmpty(),"explicit nonempty cell");List<Rational> rs=new ArrayList<>();for(Transport t:path)rs.addAll(t.parents.radicands);Session` (L49); `public static RationalComplex[][][] covary(Transport t,RationalComplex[][][] Y){Session94Field K=Session94Field.fromRadicands(t.parents.radicands);shape(K,Y,t.dimension,t.dimension);RationalComplex[][` (L51); `public boolean valid(){return source!=null&&target!=null&&arrow!=null;}` (L56); `public boolean valid(){return parents.valid();}public RationalComplex[] sourceValue(){return sourceValue.clone();}public RationalComplex[] targetValue(){return targetValue.clone();}` (L61); `public static Covariance evaluateGlobal(CovarianceRequest q){need(q!=null&&q.valid(),"global evaluator request");Session94Field K=field(q.source.parents.family);Tensor g=q.source.tensors.get(q.tensor)` (L63); `public List<RationalComplex[][][]> basis(){List<RationalComplex[][][]> a=new ArrayList<>();for(RationalComplex[][][] b:basis)a.add(cp(b));return a;}` (L68); `public static Coefficients coefficients(Session94Field K,int n,Symmetry s){need(n>0&&n<=64&&s!=null,"bounded coefficient domain");List<RationalComplex[][][]> b=new ArrayList<>();for(int i=0;i<n;i++)fo` (L70); `public boolean valid(){return scalars!=null&&family!=null;}` (L74); `public RationalComplex[][][] gauge(){return cp(gauge);}` (L80); `public boolean valid(){return parents.valid();}` (L85); `public RationalComplex[] evaluate(int tensor,RationalComplex[][][] Y,RationalComplex[][][] u,RationalComplex[][][] v,RationalComplex[][][] scalar){return evaluateOver(parents.family.parents.radicands(` (L88); `public RationalComplex[] evaluateOver(List<Rational> rs,int tensor,RationalComplex[][][] Y,RationalComplex[][][] u,RationalComplex[][][] v,RationalComplex[][][] scalar){need(tensor>=0&&tensor<tensors.` (L89); `public RationalComplex[] majorana(RationalComplex[][][] M,RationalComplex[][][] u,RationalComplex[][][] v){return majoranaOver(parents.family.parents.radicands(),M,u,v);}` (L92); `public RationalComplex[] majoranaOver(List<Rational> rs,RationalComplex[][][] M,RationalComplex[][][] u,RationalComplex[][][] v){need(!neutralSectors.isEmpty(),"no gauge-trivial neutral sector");Sessi` (L93); `public static Result construct(Request p){need(p!=null&&p.valid(),"actual coupling parents");Session94Field K=field(p.family);List<Tensor> ts=new ArrayList<>();for(ExteriorModuleFamily.YukawaChannel y` (L96)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L15; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L17; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L18; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L19; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L20; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L52; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L53; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L54; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L55; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L63; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L64; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L98; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L101; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L102

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106CompletionTest.java`

### Session106Descent

[groupimp/src/main/java/mathematics/jordan/Session106Descent.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Descent.java#L1-L84)

SHA256: `8f6287798f93638b7f82353e9dc408d22273b000765bbdb1999771e61ff3dec0`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Supplied finite semilinear presentation, generated-family fields and actual connections. No recognition of a physical manifold or source selection.

Methods (signature lines): `public RationalComplex[][][] familyFrame(){return Session106Couplings.cp(familyFrame);}` (L23); `public static Vertex extendVertex(Vertex v,List<Rational> extension){need(v!=null&&extension!=null,"actual vertex and coefficient field");Session94Field K=Session94Field.fromRadicands(join(v.radicands` (L26); `public boolean valid(){return !vertices.isEmpty();}` (L35); `public List<int[]> cells(){List<int[]> c=new ArrayList<>();for(int[] a:cells)c.add(a.clone());return c;}` (L36); `public RationalComplex[][][] fundamental(){return Session106Couplings.cp(parent.fundamental);}public RationalComplex[][][] lieCoordinates(){return Session106Couplings.cp(lie);}` (L43); `public RationalComplex[][][] matter(){return Session106Couplings.cp(matter);}public RationalComplex[][][] scalar(){return Session106Couplings.cp(scalar);}public RationalComplex[][][] reducedScalar(){r` (L44); `public RationalComplex[][][] familyDual(){Session94Field K=Session94Field.fromRadicands(radicands);return Session106Couplings.transpose(inv(K,family));}public RationalComplex[][][] familyConjugate(){r` (L45); `public List<RationalComplex[][][]> ambient(){List<RationalComplex[][][]> a=new ArrayList<>();for(RationalComplex[][][] x:ambient)a.add(Session106Couplings.cp(x));return a;}` (L46); `public RationalComplex[][][] leftWeylSector(int sector){Session94Field K=Session94Field.fromRadicands(radicands);return Session106Couplings.kron(K,weyl,Session106Couplings.kron(K,sectorMatter.get(sect` (L47); `public RationalComplex[][][] conjugateWeylSector(int sector){return bar(Session94Field.fromRadicands(radicands),leftWeylSector(sector));}` (L49); `public boolean valid(){return parents.valid();}` (L55); `public List<RationalComplex[][][]> connectionHolonomies(){List<RationalComplex[][][]> h=new ArrayList<>();for(RationalComplex[][][] a:connectionHolonomies)h.add(Session106Couplings.cp(a));return h;}` (L56); `public static Arrow arrow(Edge e){Session94Field K=Session94Field.fromRadicands(e.radicands);Vertex s=e.source,t=e.target;ExteriorModuleFamily sf=s.scalar.parent.parent,tf=t.scalar.parent.parent;need(` (L60); `public static Result construct(Request q){need(q!=null&&q.valid(),"finite presentation input");List<Rational> all=new ArrayList<>();for(Vertex v:q.vertices)all.addAll(v.radicands);Session94Field K=Ses` (L75); `public boolean valid(){return parent.valid();}` (L79); `public static Result reframe(ReframeRequest q){need(q!=null&&q.valid(),"actual frame-equivalence request");Result r=q.parent;Session94Field K=Session94Field.fromRadicands(r.radicands);List<Vertex> vs=` (L81); `public static List<RationalComplex[][][]> changeConnectionFrames(Result r,List<RationalComplex[][][]> frames){need(r!=null&&r.valid()&&frames!=null&&frames.size()==r.parents.vertices.size(),"every act` (L83)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L27; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L28; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L29; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L67; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L68; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L85; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L86; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L88

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106CompletionTest.java`

### Session106Forms

[groupimp/src/main/java/mathematics/jordan/Session106Forms.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Forms.java#L1-L15)

SHA256: `52b97866b190c5452a46dc199eadcd02f59ca98894463aeebf4905163f3c42f0`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Complete alternating singlet forms, using the existing actual Hom engine.

Methods (signature lines): `public boolean valid(){return parent!=null&&parent.valid();}` (L11); `public List<RationalComplex[][][]> basis(){List<RationalComplex[][][]> b=new ArrayList<>();for(RationalComplex[][][] a:basis)b.add(Session106Couplings.cp(a));return b;}` (L12); `public static Result construct(ExteriorModuleFamily.SingletForms p){if(p==null||!p.valid())throw MathFailure.invalid("actual singlet symmetric-form parent required");Session94Field K=Session94Field.fr` (L14)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L62; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L97

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session106ConstructionTest.java`

### Session106Generated

[groupimp/src/main/java/mathematics/jordan/Session106Generated.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Generated.java#L1-L49)

SHA256: `3330193ca283c936bf47d8148a7db65c19731292d4d0894cc556ee0126d2a4f0`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual parabolic -> Clifford -> supplied S89/S104 comparison, then restrictions of that quotient to its six SM isotypic subspaces. No copy count is an input.

Methods (signature lines): `public boolean valid(){return parabolic.valid()&&comparison.valid();}` (L15); `public boolean valid(){return parents.valid()&&common.valid();}` (L25); `public RationalComplex[][][] spinToFock(){return Session106Couplings.cp(spinToFock);}public RationalComplex[][][] spinToNative(){return Session106Couplings.cp(spinToNative);}public RationalComplex[][]` (L26); `public List<RationalComplex[][][]> sectorEmbeddings(){List<RationalComplex[][][]> es=new ArrayList<>();for(RationalComplex[][][] a:sectors)es.add(Session106Couplings.cp(a));return es;}` (L27); `public static ExteriorModuleFamily.CommonFamily extendCommon(ExteriorModuleFamily.CommonFamily source,List<Rational> rs){return changeCommon(source,rs,null);}` (L34); `public static ExteriorModuleFamily.CommonFamily reidentifyCommon(ExteriorModuleFamily.CommonFamily source,RationalComplex[][][] frame){return changeCommon(source,source.parents.radicands(),frame);}` (L35); `public static Result construct(Request req){need(req!=null&&req.valid(),"generated request");Session106Parabolic.Result p=req.parabolic;Session89Local.ModuleComparison c=req.comparison;ExteriorModuleF` (L37)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L25; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L26; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L65; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L66; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L87

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session109FiniteTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session109SourceTest.java`

### Session106Geometry

[groupimp/src/main/java/mathematics/jordan/Session106Geometry.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Geometry.java#L1-L75)

SHA256: `362041629bfbdfc28103e1d37a69321e1db7454d0c653e5793c0dbb7fe978e07`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual associated-object/forgetting functors on supplied rational O4 pair frames. The resulting algebraic pure pair is NOT a source-selected S88 edge.

Methods (signature lines): `public boolean valid(){return frame.valid();}` (L18); `public boolean valid(){return geometry.valid()&&colour.valid()&&weak.valid()&&exterior.valid();}` (L23); `public List<RationalVector> retainedNormals(){return retained;}` (L28); `public List<RationalMatrix> automorphismLie(){List<RationalMatrix> basis=new ArrayList<>();for(int i=0;i<4;i++)for(int j=i+1;j<4;j++){Rational[][] a=zeros(4,4);a[i][j]=Rational.ONE;a[j][i]=Rational.of` (L29); `public static ForgottenObject forget(Object p,Marking m){need(p!=null&&p.valid()&&m!=null,"actual equipped object and marking level");return new ForgottenObject(p,m);}` (L35); `public static ForgottenMorphism identity(ForgottenObject p){return new ForgottenMorphism(p,p,RationalMatrix.identity(4));}` (L36); `public static ForgottenMorphism compose(ForgottenMorphism b,ForgottenMorphism a){need(a!=null&&b!=null&&a.target==b.source,"actual forgetting endpoints");return new ForgottenMorphism(a.source,b.target` (L37); `public RationalComplex[] first(){return first.clone();}public RationalComplex[] second(){return second.clone();}public RationalComplex[][] pencilCoefficients(){RationalComplex[][] c=new RationalComple` (L45); `public boolean valid(){return parents.valid()&&source.valid()&&target.valid();}` (L57); `public RationalComplex[][][] weak(){return Session106Couplings.cp(weak);}public RationalComplex[][][] colour(){return Session106Couplings.cp(colour);}public RationalComplex[][][] fundamental(){return ` (L58); `public ForgottenMorphism forget(Marking m){return new ForgottenMorphism(Session106Geometry.forget(source,m),Session106Geometry.forget(target,m),parents.frame.parents.isometry);}` (L59); `public boolean valid(){return !local.isEmpty();}` (L64); `public boolean valid(){return parents.valid();}` (L69); `public static Section section(SectionRequest q){need(q!=null&&q.valid(),"local fold section request");List<Integer> defects=new ArrayList<>();Map<Integer,FiniteAlgebraFieldAction.FoldPairResult> regul` (L71); `public static Result construct(Request q){need(q!=null&&q.valid(),"associated frame functor request");Object s=new Object(q.frame.parents.source),t=new Object(q.frame.target);Session94Field K=Session9` (L73)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L38; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L39; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L40; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L41; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L77; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L78; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L79; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L80; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L93; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L94

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`

### Session106Global

[groupimp/src/main/java/mathematics/jordan/Session106Global.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Global.java#L1-L46)

SHA256: `d180f2cd0b20f770959988478c08e47d7c08fe848651dcdd2b2673dbc8a34b49`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Bounded exact coefficient-bundle connection/section laws. Not a manifold producer.

Methods (signature lines): `public boolean valid(){return transition.valid();}` (L13); `public RationalComplex[] determinantCharacter(){return determinantCharacter.clone();}` (L17); `public boolean valid(){return parents.valid();}` (L21); `public RationalComplex[][][] targetYukawa(){return Session106Couplings.cp(targetYukawa);}public RationalComplex[][][] changedConnection(){return Session106Couplings.cp(changedConnection);}public Ratio` (L22); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual edge request");Session94Field K=Session94Field.fromRadicands(q.transition.parents.radicands);RationalComplex[][][] si=Session9` (L24); `public boolean valid(){return internal.valid()&&scalar.valid()&&couplings.valid();}` (L36); `public boolean valid(){return parents.valid();}` (L43); `public static Theorem compose(TheoremRequest q){need(q!=null&&q.valid(),"versioned compatible theorem request");return new Theorem(q);}` (L45)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L22; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L24; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L56; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L57; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L58; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L59; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L103; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L104

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session106ConstructionTest.java`

### Session106Higher

[groupimp/src/main/java/mathematics/jordan/Session106Higher.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Higher.java#L1-L33)

SHA256: `0aaace26e0d75734a2c05a73bc26ded08ff28b6ec0d8bf4cf44ed7a86f9cc697`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual D5 vector comparison and highest-module evaluation for grade -2. Uses existing Clifford vector/spin maps and lowering operators only.

Methods (signature lines): `public boolean valid(){return generated.valid()&&scalar.valid();}` (L17); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual higher-grade request");return construct(q.generated,q.scalar);}` (L19); `public boolean valid(){return generated.valid()&&scalar.valid();}` (L25); `public List<RationalComplex[][][]> intertwiners(){List<RationalComplex[][][]> m=new ArrayList<>();for(RationalComplex[][][] a:intertwiners)m.add(Session106Couplings.cp(a));return m;}public RationalCom` (L26); `public static Result construct(Session106Generated.Result g,Session106Scalar.Result scalar){need(g!=null&&g.valid()&&scalar!=null&&scalar.valid()&&g.parents.comparison.parents.family==scalar.parent.pa` (L28)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L32; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L33; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L71; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L72; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L90

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106CompletionTest.java`

### Session106Interactions

[groupimp/src/main/java/mathematics/jordan/Session106Interactions.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Interactions.java#L1-L69)

SHA256: `6dc4ddab051099fee0cb1de7b34bd0ee931e09e0d059123c94c630fe0322c3f9`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual gauge-line/family coefficient bundles, neutral complements, extra family selection rules and the compatible finite structural theorem.

Methods (signature lines): `public boolean valid(){return descent.valid();}` (L18); `public RationalComplex[][][] neutralEmbedding(){return Session106Couplings.cp(neutralEmbedding);}public RationalComplex[][][] observableEmbedding(){return Session106Couplings.cp(observableEmbedding);}` (L23); `public static Matter matter(ExteriorModuleFamily f){Session94Field K=Session106Couplings.field(f);int n=f.even.dimension;List<RationalComplex[][][]> xs=f.even.matrices();RationalComplex[][][] stacked=` (L25); `public List<RationalComplex[]> characters(){List<RationalComplex[]> a=new ArrayList<>();for(RationalComplex[] c:characters)a.add(c.clone());return a;}` (L29); `public boolean valid(){return parents.valid();}` (L36); `public List<RationalComplex[][][]> singletBilinears(int vertex,Session106Couplings.Symmetry symmetry){if(parents.matterRule==MatterRule.OBSERVABLE_COMPLEMENT)return Collections.emptyList();Session106D` (L39); `public RationalComplex[][][] transportCoefficient(int edge,int tensor,RationalComplex[][][] Y){GaugeLine l=tensors.get(tensor);Session106Descent.Arrow e=parents.descent.arrows.get(edge);Session94Field` (L41); `public RationalComplex[][][] transportMajorana(int edge,RationalComplex[][][] M){need(parents.matterRule==MatterRule.COMPLETE16,"Majorana needs the retained neutral summand");Session106Descent.Arrow a` (L42); `public RationalComplex[] majoranaOverlapValue(int edge,RationalComplex[][][] M,RationalComplex[][][] u,RationalComplex[][][] v){Session106Descent.Arrow a=parents.descent.arrows.get(edge);Session94Fiel` (L43); `public RationalComplex[] evaluate(int vertex,int tensor,RationalComplex[][][] Y,RationalComplex[][][] u,RationalComplex[][][] v,RationalComplex[][][] h){return parents.descent.parents.vertices.get(ver` (L44); `public RationalComplex[] weylOverlapValue(int edge,int tensor,RationalComplex[][][] Y,RationalComplex[][][] u,RationalComplex[][][] v,RationalComplex[][][] h,RationalComplex[][][] xi,RationalComplex[]` (L45); `public RationalComplex[] overlapValue(int edge,int tensor,RationalComplex[][][] Y,RationalComplex[][][] u,RationalComplex[][][] v,RationalComplex[][][] h){Session106Descent.Arrow a=parents.descent.arr` (L46); `public static List<RationalComplex[][][]> familyInvariantCoefficients(Session106Generated.Result g,Session106Couplings.Symmetry symmetry){Session94Field K=Session94Field.fromRadicands(g.radicands);int` (L50); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual interaction request");Session94Field K=Session94Field.fromRadicands(q.descent.radicands);List<Matter> matters=new ArrayList<>(` (L51); `public boolean valid(){return internal.valid()&&interactions.valid();}` (L58); `public boolean valid(){return parents.valid();}` (L66); `public static Theorem compose(TheoremRequest q){need(q!=null&&q.valid(),"compatible structural theorem request");Result y=q.interactions;need(y.parents.scalarRule==ScalarRule.COLOUR_FIXED&&y.parents.f` (L68)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L30; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L31; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L36; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L37; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L69; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L70; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L75; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L76; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L89; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L92

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106CompletionTest.java`

### Session106Lines

[groupimp/src/main/java/mathematics/jordan/Session106Lines.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Lines.java#L1-L62)

SHA256: `6647e5ff3479070fd6adcfb611b9960599c1774d29b3ec8cbae02d4a878bfe55`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual one-dimensional functors, supplied vector trivializations and cover defects. A vacuum ray never manufactures a unit vector or a square root.

Methods (signature lines): `public boolean valid(){return vertices>0;}` (L15); `public boolean valid(){return parents.valid();}` (L21); `public List<RationalComplex[]> vacuumCharacters(){return copy(vacuum);}public List<RationalComplex[]> determinantCharacters(){return copy(determinant);}public List<RationalComplex[]> vacuumHolonomies(` (L23); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual Fock lines");List<Rational> rs=new ArrayList<>();for(ExteriorModuleFamily.FockImplementer f:q.fock)rs.addAll(f.parents.family.` (L25); `public boolean valid(){return descent.valid();}` (L34); `public boolean valid(){return parents.valid();}` (L40); `public List<RationalComplex[]> determinantCharacters(){return copy(fundamentalDeterminants);}public List<RationalComplex[]> familyDeterminants(){return copy(familyDeterminants);}public List<RationalCo` (L42); `public List<RationalComplex[]> determinantTrivialization(){return determinantSection==null?Collections.emptyList():copy(determinantSection);}` (L43); `public List<RationalComplex[][][]> determinantReducedFundamentals(){need(determinantReductionAvailable,"actual determinant-line reduction is obstructed on this finite presentation");Session94Field K=S` (L44); `public static Generated generated(GeneratedRequest q){need(q!=null&&q.valid(),"generated lines request");Session106Descent.Result d=q.descent;Session94Field K=Session94Field.fromRadicands(d.radicands)` (L57)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L42; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L43; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L44; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L45; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L81; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L82; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L83; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L84; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L95; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L96

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106CompletionTest.java`

### Session106Parabolic

[groupimp/src/main/java/mathematics/jordan/Session106Parabolic.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Parabolic.java#L1-L103)

SHA256: `6431d6cc2177cad658c9931feb5d8738a0429a88da45af3533f4e05c8b79c22e`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> One admitted external parabolic, consuming the S94 root/bracket parent. No support census, replacement root engine, or native-induction claim.

Methods (signature lines): `public List<int[][]> matrices(){List<int[][]> a=new ArrayList<>();for(int[][] x:matrices)a.add(copy(x));return a;}` (L20); `public List<int[]> weights(){List<int[]> a=new ArrayList<>();for(int[] x:weights)a.add(x.clone());return a;}` (L21); `public int dimension(){return roots.size();}` (L22); `public boolean valid(){return ExceptionalLieData.isValid(parent)&&!quotient.isEmpty();}` (L34); `public int[] grades(){return grades.clone();}public int[] dominant(){return dominant.clone();}` (L35); `public int[][] evaluation(){return copy(factorEvaluation);}` (L36); `public List<int[][]> spinorMatrices(){List<int[][]> a=new ArrayList<>();for(int[][] x:spinorMatrices)a.add(copy(x));return a;}` (L37); `public List<int[][]> familyMatrices(){List<int[][]> a=new ArrayList<>();for(int[][] x:familyMatrices)a.add(copy(x));return a;}` (L38); `public int bracketRank(int a,int b){Set<Integer> out=new HashSet<>();for(BracketEntry x:brackets)if(grades[x.left]==a&&grades[x.right]==b||grades[x.left]==b&&grades[x.right]==a)out.add(x.target);retur` (L39); `public int[] root(int id){return Session94Strat.e8().roots.get(id).clone();}` (L40); `public int familyCubicAnomalyMagnitude(){for(int[][] A:familyMatrices)for(int[][] B:familyMatrices){int n=familyDimension;int[][] H=new int[n][n];for(int i=0;i<n;i++)for(int j=0;j<n;j++)for(int k=0;k<` (L43); `public boolean bracketIsSymmetricWeylYukawa(){Map<String,Integer> b=new HashMap<>();for(BracketEntry x:brackets)if(grades[x.left]==-1&&grades[x.right]==-1)b.put(x.left+":"+x.right+":"+x.target,x.coeff` (L44); `public boolean valid(){return parent.valid()&&category==QuotientCategory.LEVI_LIE_ACTION;}` (L51); `public boolean valid(){return parents.valid()&&!obstructionBracket.isEmpty();}` (L56); `public static QuotientInterface quotientInterface(QuotientRequest q){need(q!=null&&q.valid(),"actual correct-category quotient request");Result p=q.parent;need(p.negative.get(0).roots.equals(p.quotien` (L58); `public static Result construct(ExceptionalLieData L){` (L62)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L18; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L30; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L50; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L99

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session109FiniteTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111TargetGradesTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session109SourceTest.java`

### Session106Scalar

[groupimp/src/main/java/mathematics/jordan/Session106Scalar.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Scalar.java#L1-L39)

SHA256: `994a0b34337433166a9713d2f8a5f4ed170cd054c5356000671a5e3fcdd3cac8`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Canonical colour-fixed submodule, not a native physical scalar selector.

Methods (signature lines): `public boolean valid(){return parent.valid()&&reduced.valid();}` (L20); `public RationalComplex[][][] gram(){return Session106Couplings.cp(gram);}public RationalComplex[][][] casimir(){return Session106Couplings.cp(casimir);}public RationalComplex[][][] projector(){return ` (L21); `public static Result construct(ExteriorModuleFamily.ScalarYukawa p){need(p!=null&&p.valid(),"actual full-vector scalar parent");Session94Field K=Session106Couplings.field(p.parent);List<RationalComple` (L23)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L16; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L51; `groupimp/src/main/java/algebra/concrete/CCDRSession106Operations.java` L100

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106CompletionTest.java`

### Session106TypedGraph

[groupimp/src/main/java/mathematics/jordan/Session106TypedGraph.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106TypedGraph.java#L1-L32)

SHA256: `ecee61a5a690cc7a4301a0f7c2820785a6f3984313751da6abd90bf76b6ecb56`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Normal production-flow orchestration only; no solver.

Methods (signature lines): `public static Session106Descent.Result reframe(ConcreteMathematics m,Session106Descent.ReframeRequest p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.reframeInputs,p,op("ref` (L12); `public static Session106Generated.Result generated(ConcreteMathematics m,Session106Generated.Request p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.generatedInputs,p,op("ge` (L13); `public static Session106Descent.Result descent(ConcreteMathematics m,Session106Descent.Request p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.descentInputs,p,op("descent"),` (L14); `public static Session106Interactions.Result interactions(ConcreteMathematics m,Session106Interactions.Request p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.interactionInpu` (L15); `public static Session106Higher.Result higher(ConcreteMathematics m,Session106Higher.Request p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.higherInputs,p,op("higher"),Sessi` (L16); `public static Session106Complements.Result completion(ConcreteMathematics m,Session106Complements.Request p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.completionInputs,p,` (L17); `public static Session106Interactions.Theorem composeGenerated(ConcreteMathematics m,Session106Interactions.TheoremRequest p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.the` (L18); `public static Session106Geometry.Result geometry(ConcreteMathematics m,Session106Geometry.Request p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.geometryInputs,p,op("geomet` (L19); `public static Session106Geometry.Section foldSection(ConcreteMathematics m,Session106Geometry.SectionRequest p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.foldSectionInput` (L20); `public static Session106Lines.Result lines(ConcreteMathematics m,Session106Lines.Request p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.lineInputs,p,op("lines"),Session106L` (L21); `public static Session106Lines.Generated generatedLines(ConcreteMathematics m,Session106Lines.GeneratedRequest p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.generatedLineIn` (L22); `public static Session106Forms.Result alternating(ConcreteMathematics m,ExteriorModuleFamily.SingletForms p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session105.forms,p,op("alternat` (L23); `public static Session106Couplings.Covariance evaluate(ConcreteMathematics m,Session106Couplings.CovarianceRequest p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.covarianceI` (L24); `public static Session106Parabolic.Result parabolic(ConcreteMathematics m,ExceptionalLieData p){return Session105TypedGraph.transfer(m,m.exceptionalLieRepresentation.algebra(),p,op("parabolic"),Session` (L25); `public static Session106Scalar.Result scalar(ConcreteMathematics m,ExteriorModuleFamily.ScalarYukawa p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session105.scalars,p,op("scalar"),S` (L26); `public static Session106Couplings.Transport transport(ConcreteMathematics m,Session106Couplings.TransportRequest p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.transportInp` (L27); `public static Session106Couplings.Result couplings(ConcreteMathematics m,Session106Couplings.Request p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.couplingInputs,p,op("cou` (L28); `public static Session106Global.Result global(ConcreteMathematics m,Session106Global.Request p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.globalInputs,p,op("global"),Sessi` (L29); `public static FiniteAlgebraFieldAction.PairFrameResult frame(ConcreteMathematics m,FiniteAlgebraFieldAction.PairFrameInput p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.fr` (L30); `public static Session106Global.Theorem compose(ConcreteMathematics m,Session106Global.TheoremRequest p){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.theoremInputs,p,op("theo` (L31)

Registration: No direct owner established by indexer; inspect the consuming owner.

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session109FiniteTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111TargetGradesTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session106CompletionTest.java`

### Session107Characters

[groupimp/src/main/java/mathematics/jordan/Session107Characters.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107Characters.java#L1-L48)

SHA256: `cd95c34b0bded6654a4b66a7c1063d177c1764a216b015ac9c0107bdffeb9abf`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Trace polynomial and integral connected central characters, from solved laws. Does not assert uncomputed bordism/torsion cancellation for the quotient.

Methods (signature lines): `public Rational cubic(int i,int j,int k){return cubic[i][j][k];}public List<Integer> primitiveLine(){return primitive;}public boolean valid(){return parent.valid();}` (L20); `public RationalComplex[][] generator(){return Qi.copy(generator);}public boolean valid(){return parent.valid();}` (L28); `public static LiftCharacters fromLift(Session107Operator.Lift p){Session107TensorLaws.need(p!=null&&p.valid(),"actual independently sufficient operator lift");RationalComplex[][] Y=Session107Fluctuati` (L30); `public static Result construct(Session107TensorLaws.Result p){Session107TensorLaws.need(p!=null&&p.valid()&&p.genericDiracStratum,"generic Dirac stratum required, not sampled phase matching");Session1` (L38)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L31; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L39; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L51; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L91; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L102

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`

### Session107Completion

[groupimp/src/main/java/mathematics/jordan/Session107Completion.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107Completion.java#L1-L72)

SHA256: `71f7e67303c489f3f1206dede5a738bbc05d379ffdab1fa2fb353fc855e16083`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual-parent composition of the continuation. Completeness of software in its declared finite domains is not native physical/common-origin closure.

Methods (signature lines): `public boolean valid(){return previous.valid();}` (L15); `private Result(Request q){parents=q;conditionalStructuralSM3=q.previous.conditionalStructuralSM3;spinConnectedQuotientAnomalyFree=q.anomaly.quotientAnomalyTrivial;}public boolean valid(){return parent` (L20); `public static Result compose(Request q){need(q!=null&&q.valid(),"actual v5 request");return new Result(q);}` (L22); `public boolean valid(){return lift.valid()&&characters.valid()&&scalar.valid();}` (L30); `public boolean valid(){return parents.valid();}` (L39); `public RationalComplex[] evaluate(int channel,RationalComplex[][][] Y,RationalComplex[][][] u,RationalComplex[][][] v,RationalComplex[][][] h,RationalComplex[][][] a,RationalComplex[][][] b){YukawaSpa` (L41); `public static Couplings invariantCouplings(CouplingRequest q){need(q!=null&&q.valid(),"independent invariant-coupling request");ExteriorModuleFamily f=q.lift.exterior();Session94Field K=Session94Field` (L43); `public boolean valid(){return lift.valid()&&characters.valid()&&anomaly.valid()&&scalar.valid()&&couplings.valid();}` (L50); `public boolean valid(){return parents.valid();}` (L59); `public static Minimal composeMinimal(MinimalRequest q){need(q!=null&&q.valid(),"actual dependency-pruned v6 request");return new Minimal(q);}` (L61); `public boolean valid(){return parent.valid();}` (L65); `private Neutral(NeutralRequest q,Session107Effective.SplitData d){parents=q;split=d;retainedParticleStates=3*15+d.lightRank;}public boolean valid(){return parents.valid();}` (L69); `public static Neutral extendNeutral(NeutralRequest q){need(q!=null&&q.valid(),"actual optional neutral extension");return new Neutral(q,Session107Effective.splitData(q.M,q.Y,q.F,q.rank));}` (L71)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L26; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L32; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L66; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L75; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L92; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L93; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L94; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L104; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L105; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L106

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`

### Session107Effective

[groupimp/src/main/java/mathematics/jordan/Session107Effective.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107Effective.java#L1-L69)

SHA256: `e4bbb47e008fbf139a4932d8c091b378dc4fe5e3172667e3a4d39dc505ea1b93`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual factored heavy elimination and restricted coefficient-chart orbits.

Methods (signature lines): `public boolean valid(){return parent.valid();}public RationalComplex[][] kappa(){return Qi.copy(kappa);}public RationalComplex[][] schur(){return Qi.copy(schur);}public RationalComplex[][] heavyInvers` (L15); `public RationalComplex[] evaluate(RationalComplex[][][] u,RationalComplex[][][] v,RationalComplex[][][] h,RationalComplex[][][] t){Session106Couplings.Result c=parent.parents.couplings;Session94Field ` (L18); `public RationalComplex[][][] covary(Session106Interactions.Result interactions,int edge){Session107TensorLaws.need(heavyInverse.length==3,"full heavy inverse required here; use supported split covaria` (L21); `public static Result construct(Session107TensorLaws.Result p){Session107TensorLaws.need(p!=null&&p.valid(),"actual law result");RationalComplex[][] M=p.parents.majorana();Session107TensorLaws.need(M!=` (L23); `public SplitRequest(Session107TensorLaws.Result p,RationalComplex[][] F,int r){Session107TensorLaws.need(p!=null&&p.valid()&&p.parents.majorana()!=null&&r>=0&&r<=3,"actual Majorana and supplied heavy/` (L26); `public boolean valid(){return parents.valid();}public RationalComplex[][] heavy(){return Qi.copy(heavy);}public RationalComplex[][] heavyY(){return Qi.copy(heavyY);}public RationalComplex[][] lightY()` (L32); `public RationalComplex[][][] covary(Session106Interactions.Result interactions,int edge){Session106Descent.Arrow a=interactions.parents.descent.arrows.get(edge);Session107TensorLaws.need(a.parent.sour` (L33); `public RationalComplex[][] heavy(){return Qi.copy(heavy);}public RationalComplex[][] heavyY(){return Qi.copy(heavyY);}public RationalComplex[][] lightY(){return Qi.copy(lightY);}public RationalComplex` (L39); `public static Split split(SplitRequest q){Session107TensorLaws.need(q!=null&&q.valid(),"actual heavy/light split");SplitData d=splitData(q.parent.parents.majorana(),q.parent.parents.coefficients().get` (L41); `public static SplitData splitData(RationalComplex[][] majorana,RationalComplex[][] neutrino,RationalComplex[][] frame,int r){Session107TensorLaws.need(r>=0&&r<=3,"supported heavy rank");for(RationalCo` (L44); `FixedLaws(Result p,RationalMatrix A){parent=p;equations=A;rank=A.rank();kernel=Collections.unmodifiableList(A.nullspace());}public boolean valid(){return parent.valid()&&rank+kernel.size()==ambientDim` (L49); `public static FixedLaws effectiveLaws(Result p){Session107TensorLaws.need(p!=null&&p.valid(),"actual effective fixed-law parent");List<Session107TensorLaws.BasisElement> basis=new ArrayList<>();int[] ` (L51); `public boolean valid(){return laws.valid();}` (L56); `public boolean valid(){return parents.valid()&&orbitDimension+stabilizerDimension==groupDimension;}` (L62); `public static Orbit orbit(OrbitRequest q){Session107TensorLaws.need(q!=null&&q.valid(),"orbit request");List<Session107TensorLaws.BasisElement> basis=new ArrayList<>();int factors=q.sector==Sector.TYP` (L65)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L15; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L22; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L43; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L44; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L45; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L54; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L55; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L62; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L71

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108PostC3Test.java`; `groupimp/src/test/java/mathematics/jordan/Session120SourceFermionActionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119VariationalDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session112StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`

### Session107FluctuationMap

[groupimp/src/main/java/mathematics/jordan/Session107FluctuationMap.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107FluctuationMap.java#L1-L133)

SHA256: `6fc7a69ab44b450ded01462c4cbd5d584666eb1cfdf5b6034d91d14da2735c65`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Session108 POST_C3: fixed-labelled D-linear physical generator map. Uses the completed C3 basis and existing exact arithmetic/elimination owners. Sparse tuple rows retain ALL 24x24 labels, including implicit zero rows. No sample-dependent echelon basis is used as the tuple codomain.

Methods (signature lines): `public boolean valid(){return basis.valid();}` (L21); `public boolean valid(){return parents.valid()&&kernel.size()+visibleDimension==domainDimension;}` (L34); `public Map<Integer,Map<Integer,Rational>> sparseRows(){return rows;}` (L35); `public List<RationalMatrix> gaugeOnDomain(){return domainAction;}` (L36); `public List<RationalMatrix> gaugeOnQuotient(){return quotientAction;}` (L37); `public List<RationalComplex[][]> universalEnvelope(){return Session107Operator.copy(envelope);}` (L38); `public RationalComplex[][] dirac(RationalVector c){need(c!=null&&c.dimension()==domainDimension,"D coordinate dimension");RationalComplex[][] d=Qi.zero(32,32);List<RationalComplex[][]> bs=parents.basi` (L39); `public RationalVector coordinates(RationalComplex[][] d){Echelon e=new Echelon(2048);for(RationalComplex[][] b:parents.basis.basis())e.add(Qi.flattenRealified(b));Rational[] c=e.coordinates(Qi.flatten` (L40); `public RationalComplex[][] labelled(RationalVector c,int alpha,int beta){need(alpha>=0&&alpha<24&&beta>=0&&beta<24&&c!=null&&c.dimension()==domainDimension,"fixed generator labels/coordinates");Ration` (L41); `public List<RationalComplex[][]> fields(RationalVector c){Echelon span=new Echelon(2048);List<RationalComplex[][]> out=new ArrayList<>();for(int a=0;a<24;a++)for(int b=0;b<24;b++){RationalComplex[][] ` (L42); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual labelled-map request");Session107Operator.Lift p=q.basis.lift;List<RationalComplex[][]> bs=q.basis.basis(),pi=p.left();int n=b` (L53); `public boolean valid(){return parent.valid();}public RationalComplex[][] left(){return Qi.copy(left);}public RationalComplex[][] right(){return Qi.copy(right);}public RationalComplex[][] projector(){r` (L69); `public boolean admits(RationalVector c){need(c!=null&&c.dimension()==parent.domainDimension,"support coordinate dimension");for(Map<Integer,Rational> r:equations.values())if(dot(r,c).signum()!=0)retur` (L70); `public static Support colour(Result p){need(p!=null&&p.valid(),"actual generating-map parent");Session107Operator.Lift lift=p.parents.basis.lift;List<RationalComplex[][]> pi=lift.left();RationalComple` (L72); `public boolean valid(){return parent.valid();}` (L80); `public RationalMatrix rankPredicate(RationalVector c){need(parent.admits(c),"same admitted colour locus");Rational[][] A=Session106Geometry.zeros(envelopeDimension,576);for(int a=0;a<24;a++)for(int b=` (L81); `public static ColourTheorem colourTheorem(Support s){need(s!=null&&s.valid(),"actual colour-support parent");Session107Operator.Lift p=s.parent.parents.basis.lift;List<RationalComplex[][]> fields=s.un` (L83); `public boolean valid(){return map.valid()&&(support==null||support.parent==map&&support.admits(coordinates));}` (L87); `public boolean valid(){return parents.valid();}public List<RationalComplex[][]> fields(){return Session107Operator.copy(fields);}public List<RationalComplex[][]> forms(){return Session107Operator.copy` (L94); `public static Sample sample(SampleRequest q){need(q!=null&&q.valid(),"actual sample request");Result p=q.map;Session107Operator.Lift lift=p.parents.basis.lift;List<RationalComplex[][]> fields=p.fields` (L96); `public List<RationalComplex> coefficients(){return coefficients;}public RationalComplex[] direction(){return direction.clone();}public boolean valid(){return map.valid();}` (L109); `public boolean valid(){return parents.valid()&&sample.valid();}` (L115); `public static Aligned aligned(AlignedRequest q){need(q!=null&&q.valid(),"actual old aligned-support request");Session107Operator.Lift lift=q.map.parents.basis.lift;List<RationalComplex> ys=new ArrayLi` (L117); `public RationalComplex[][] frame(){return Qi.copy(frame);}public boolean valid(){return sample.valid();}` (L124); `public boolean valid(){return parents.valid();}public RationalComplex[][] metric(){return Qi.copy(metric);}public RationalComplex[][] realStructure(){return Qi.copy(j);}public RationalComplex[][] proj` (L130); `public static Frame transport(FrameRequest q){need(q!=null&&q.valid(),"actual transported-locus request");Sample s=q.sample;Result p=s.parents.map;Session107Operator.Lift old=p.parents.basis.lift;Rati` (L132)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L27; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L28; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L29; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L30; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L33; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L76; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L77; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L78; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L79; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L80; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L81; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L82; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L83; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L84; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L85; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L86; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L87; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L88; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L89; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L95; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L107

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session111SourceReductionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session109FiniteTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108PostC3Test.java`; `groupimp/src/test/java/mathematics/jordan/Session115CoupledTransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111SourceInteractionTest.java`

### Session107GeometryAdapter

[groupimp/src/main/java/mathematics/jordan/Session107GeometryAdapter.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107GeometryAdapter.java#L1-L31)

SHA256: `d4863f20b295d875f53be6f14f168fcef0edcb9f52c0997a73b030023d73e7d6`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual eligible Regge map -> orthonormal SO4 -> conventional Spin4/Weyl -> existing generated descent. Internal comparison/connection is SUPPLIED, never filled by an identity. Face-adapted chart frames are calculated, not a polar repair. No claim of a second sequential source event or selected weak axis.

Methods (signature lines): `public Request(Session107SourceGeometry.Facet f,Session106Descent.Arrow a,RationalMatrix s,RationalMatrix t){need(f!=null&&f.eligibleWickComparison(),"original Regge map must pass shared metric, norma` (L16); `private Result(Request q,List<Rational> rs,RationalComplex[][][] s,RationalComplex[][][] t,RationalComplex[][][] o,RationalComplex[][][] p,RationalComplex[][][] w,Session106Descent.Result d){parents=q` (L22); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual geometry adapter request");GramFrame s=new GramFrame(q.facet.sourceWick),t=new GramFrame(q.facet.targetWick);List<Rational> rs` (L27)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L25; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L65; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L74

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`

### Session107GlobalAnomaly

[groupimp/src/main/java/mathematics/jordan/Session107GlobalAnomaly.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107GlobalAnomaly.java#L1-L35)

SHA256: `285d844cea4f16026c40a3470f8299b1d4507238f8b1288c7125f7df1fe9d18b`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Representation-specific global anomaly proof by extension, NOT a new bordism engine or a claim about arbitrary representations of the quotient. Ordinary four-dimensional Spin backgrounds, connected physical Z6 quotient only.

Methods (signature lines): `public boolean valid(){return parent.valid()&&parent.wittenParity==0;}` (L19); `public boolean valid(){return parent.valid()&&parent.wittenParity==0;}` (L25); `public static RepresentationResult fromLift(Session107Characters.LiftCharacters c){need(c!=null&&c.valid()&&c.physicalKernel.size()==6&&c.wittenParity==0,"actual faithful connected quotient and repres` (L28); `public static Result construct(Session107Characters.Result c){need(c!=null&&c.valid()&&c.primitiveLine().equals(Arrays.asList(1,-4,2,-3,6,0,3))&&c.physicalKernel.size()==6,"actual reconstructed connec` (L29)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L20; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L31; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L60; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L69; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L91; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L103

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`

### Session107IntrinsicParabolic

[groupimp/src/main/java/mathematics/jordan/Session107IntrinsicParabolic.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107IntrinsicParabolic.java#L1-L34)

SHA256: `e685f37665b3e8257a277682a5351dc16c4b639cc5c7f989fcd1a30575666d5a`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Finite intrinsic admission inside fixed complex E8. Existing root and Dynkin owners only. Consumes, and does not rerun, the S106 quotient construction.

Methods (signature lines): `public boolean valid(){return generated.valid()&&domain.size()==8&&admitted!=null;}` (L17); `public List<BroaderParabolic> broaderDomain(){return broader(this);}` (L18); `public static Result construct(Session106Generated.Result g){Session107TensorLaws.need(g!=null&&g.valid(),"actual completed generated quotient parent");Session106Parabolic.Result p=g.parents.parabolic` (L20); `public static List<BroaderParabolic> broader(Result p){Session107TensorLaws.need(p!=null&&p.valid(),"actual intrinsic parent");List<Integer> simple=new ArrayList<>();for(int[] s:Session94Strat.SIMPLE)` (L30)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L42; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L53

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`

### Session107LawFrames

[groupimp/src/main/java/mathematics/jordan/Session107LawFrames.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107LawFrames.java#L1-L28)

SHA256: `28316adee6999711876afa7cc89132ffddab03e8e6f79ece684e826f8c789b17`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Exact naturality including nonunitary, mixed-isotypic frames and their transported kinetic metrics. The enlarged tensor chart is not a U3^6 chart.

Methods (signature lines): `public Request(Session107TensorLaws.Result p,List<RationalComplex[][]> fs){need(p!=null&&p.valid()&&fs!=null&&fs.size()==5,"five actual isotypic/scalar frames");int[] dims={3,3,6,6,1};for(int i=0;i<5;` (L13); `private MetricChart(List<Rational> rs,RationalComplex[][][] f){radicands=Collections.unmodifiableList(rs);frame=Session106Couplings.cp(f);dimension=f.length;}public RationalComplex[][][] frame(){retur` (L17); `public static MetricChart orthonormalize(RationalComplex[][] G){need(G!=null&&G.length>0&&G.length<=6,"bounded kinetic metric");Session107TensorLaws.shape(G,G.length,G.length);need(Qi.equal(G,Qi.adjoi` (L20); `private Result(Request q,RationalMatrix A,List<RationalComplex[][]> g,List<RationalComplex[][]> t,List<RationalComplex[][]> b,RationalComplex[][] m){parents=q;equations=A;rank=A.rank();metrics=Session` (L23); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual law-frame request");List<RationalComplex[][]> gs=new ArrayList<>(),ts=new ArrayList<>(),bs=new ArrayList<>();for(RationalCompl` (L25)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L19; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L59; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L68

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`

### Session107Normalization

[groupimp/src/main/java/mathematics/jordan/Session107Normalization.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107Normalization.java#L1-L61)

SHA256: `ebb02b2329c739a5a172765d98033fb95de615f88fa97d58d54600ff4ad5a5a0`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Coordinate reduction of every object in an EXISTING authenticated diagram. New coordinates x'=F^-1 x. Not a new fixed-metric gauge symmetry.

Methods (signature lines): `public boolean valid(){return lines.valid()&&interactions.valid();}public List<List<RationalComplex[]>> lineFrames(){List<List<RationalComplex[]>> out=new ArrayList<>();for(List<RationalComplex[]> row` (L15); `public RationalComplex[][][] fundamental(){return Session106Couplings.cp(fundamental);}public RationalComplex[][][] matter(){return Session106Couplings.cp(matter);}public RationalComplex[][][] scalar(` (L26); `public NormalizedOperator operator(Session107OperatorFamily.Result p){need(p!=null&&p.parents.parent.parents.laws.parents.couplings==parent.couplings,"same actual operator/normalized local coefficient` (L27); `public RationalComplex[][][] effective(Session107Effective.Result e,int neutrinoLine){need(e!=null&&e.parent.parents.couplings==parent.couplings,"same actual effective local parent");need(neutrinoLine` (L28); `public RationalComplex[][][] fundamentalMetric(){return Session106Couplings.cp(fundamentalMetric);}public RationalComplex[][][] matterMetric(){return Session106Couplings.cp(matterMetric);}public Ratio` (L29); `private List<RationalComplex[][][]> conjugate(List<RationalComplex[][]> xs){Session94Field K=Session94Field.fromRadicands(local.radicands);List<RationalComplex[][][]> a=new ArrayList<>();for(RationalC` (L36); `public RationalComplex[] familyEntry(int i,int a,int j,int b){Session94Field K=Session94Field.fromRadicands(local.radicands);RationalComplex[][][] P=local.family,L=Session95Wedderburn.inv(K,Session106` (L38); `public RationalComplex[][][] fundamental(){return Session106Couplings.cp(fundamental);}public RationalComplex[][][] matter(){return Session106Couplings.cp(matter);}public RationalComplex[][][] scalar(` (L49); `private Result(Request p,List<Local> v,List<Arrow> a,int c){parents=p;vertices=Collections.unmodifiableList(v);arrows=Collections.unmodifiableList(a);checkedCells=p.interactions.parents.descent.parent` (L54); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual normalization request");Session106Descent.Result d=q.interactions.parents.descent;Session94Field K=Session94Field.fromRadicand` (L56)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L18; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L58; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L67

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`

### Session107Operator

[groupimp/src/main/java/mathematics/jordan/Session107Operator.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107Operator.java#L1-L86)

SHA256: `186251e7a532e670660bb92e775fdb3de050a668674951c8c92520fd0de71c95`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> One frozen support/lift branch, factorized before tensoring generated K3. External algebra, bimodule and Dirac-support rules; NOT an AD150 survivor. The restricted Qi/equal-weak-Gram domain is explicit, not a Higgs-count filter.

Methods (signature lines): `public boolean valid(){return generated.valid();}` (L22); `public boolean valid(){return parents.valid();}public ExteriorModuleFamily exterior(){return parents.generated.parents.comparison.parents.family;}public Session106Generated.Result generated(){return p` (L27); `public List<RationalComplex[][]> left(){return copy(pi);}public List<RationalComplex[][]> right(){return copy(r);}public List<RationalComplex[][]> gauge(){return copy(gs);}public List<RationalComplex[` (L28); `public RationalComplex[][] realStructure(){return Qi.copy(J);}public RationalComplex[][] grading(){return Qi.copy(Gamma);}public RationalComplex[][] metric(){return Qi.copy(G);}` (L29); `public boolean valid(){return laws.valid();}public List<RationalComplex> dirac(){return dirac;}` (L35); `public ExteriorModuleFamily exterior(){return parents.laws.parents.generated.parents.comparison.parents.family;}public Session106Generated.Result generated(){return parents.laws.parents.generated;}pub` (L44); `public boolean valid(){return parents.valid();}public List<RationalComplex[][]> left(){return copy(pi);}public List<RationalComplex[][]> right(){return copy(right);}public List<RationalComplex[][]> in` (L45); `public static Frozen constructLift(LiftRequest q){Session107TensorLaws.need(q!=null&&q.valid(),"independent frozen lift request");ExteriorModuleFamily f=q.generated.parents.comparison.parents.family;S` (L64); `public static Result construct(Request q){Session107TensorLaws.need(q!=null&&q.valid(),"operator request");Frozen core=constructLift(new LiftRequest(q.laws.parents.generated));ExteriorModuleFamily f=c` (L76)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L15; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L27; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L35; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L31; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L40; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L41; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L52; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L61; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L70; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L90; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L101

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111SourceReductionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session109FiniteTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108PostC3Test.java`; `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117FoldDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116AdjointTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session112StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118GeneratedSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111SourceInteractionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`

### Session107OperatorFamily

[groupimp/src/main/java/mathematics/jordan/Session107OperatorFamily.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107OperatorFamily.java#L1-L106)

SHA256: `31429c3a5d449d7d51dcead54438a7abad2188650bdfbb35e0932e7948d3f10d`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> ALL odd real self-adjoint first-order blocks for the already frozen actual pi,J,Gamma, with no mass-edge/alignment support assumption. Reuses the S94 block kernel and S95 fluctuation owner. Not an unrestricted search over lifts.

Methods (signature lines): `public List<RationalComplex[][]> basis(){return Session107Operator.copy(basis);}` (L28); `public boolean valid(){return lift.valid()&&basis.size()==32;}` (L29); `public static CompletedBasis consumeAcceptedC3(Session107Operator.Lift lift,byte[] certificate){` (L31); `public boolean valid(){return parent.valid();}` (L52); `public boolean valid(){return parents.valid();}` (L61); `public static Multiplicity variableMultiplicity(MultiplicityRequest q){need(q!=null&&q.valid(),"actual variable multiplicity request");java.math.BigInteger total=java.math.BigInteger.ZERO,col=total,n=` (L63); `public Request(Session107Operator.Result p,RationalComplex[][] d){need(p!=null&&p.valid(),"actual frozen lift");parent=p;sample=d==null?p.dirac():Qi.copy(d);Session107TensorLaws.shape(sample,32,32);}p` (L66); `public List<RationalComplex[][]> basis(){return Session107Operator.copy(firstOrder);}` (L72); `private Result(Request q,List<Block> bs,List<RationalComplex[][]> ds,int three,Session95Spectral.ExactFluctuations fl,ActualAction action,Map<String,Integer> ir,RationalMatrix u,List<Integer> lift,Lis` (L81); `public RationalComplex entry(int i,int a,int j,int b){need(i>=0&&i<32&&j>=0&&j<32&&a>=0&&a<3&&b>=0&&b<3,"factorized entry bounds");RationalComplex out=Qi.ZERO;for(int t=0;t<sites.size();t++){RationalC` (L88); `public List<RationalComplex[][]> coefficients(){return Session107Operator.copy(coefficients);}` (L89); `public static Result construct(Request q){need(q!=null&&q.valid(),"operator family request");Session107Operator.Result p=q.parent;List<RationalComplex[][]> left=p.left(),right=p.right(),ds=new ArrayLi` (L101)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L15; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L27; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L35; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L61; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L70

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session109FiniteTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108PostC3Test.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111SourceInteractionTest.java`

### Session107ParabolicTransport

[groupimp/src/main/java/mathematics/jordan/Session107ParabolicTransport.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107ParabolicTransport.java#L1-L36)

SHA256: `bd879cd14d483410da91e7b7625ff3903b8ccdd2be6feef2c3085a52709819fc`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Exact conjugacies generated by supplied Chevalley root exponentials. Sparse existing E8 brackets only, never a dense248-dimensional representation. Image bases are transported bases, not a source-selected parabolic.

Methods (signature lines): `public Request(Session107IntrinsicParabolic.Result p,List<Step> steps,boolean op){need(p!=null&&p.valid()&&steps!=null&&steps.size()<=64,"actual intrinsic class and bounded supplied conjugator");for(S` (L14); `private Result(Request q,List<Map<Integer,Rational>> n,List<Map<Integer,Rational>> d,List<Map<Integer,Rational>> v,RationalComplex[][] E,RationalComplex[][] pairing,List<RationalComplex[][]> s,List<Ra` (L20); `public static List<Step> weyl(int root){int negative=E8SubsystemClassification.neg(root);Rational eigen=bracket(bracket(root(root),root(negative)),root(root)).get(root+8);need(eigen!=null&&eigen.signu` (L26); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual parabolic transport request");List<Step> steps=new ArrayList<>();if(q.opposite){Session94Strat.E8 e=Session94Strat.e8();int[] ` (L27)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L24; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L64; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L73

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`

### Session107ScalarOrbit

[groupimp/src/main/java/mathematics/jordan/Session107ScalarOrbit.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107ScalarOrbit.java#L1-L37)

SHA256: `5d972b1338bb93d71bf0a57f71cd22d6415920ad48125ed17490f7519ac8af73`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> A supplied nonzero doublet, not a selected vacuum. Invariant ring, actual electromagnetic isotropy and evaluated mass tensors; no potential signs.

Methods (signature lines): `public Request(Session107TensorLaws.Result l,Session107Characters.Result c,Session107Effective.Result e,RationalComplex[] v){need(l!=null&&c!=null&&l.valid()&&c.parent==l&&(e==null||e.parent==l),"same` (L13); `private Result(Request q,RationalMatrix A,List<RationalVector> k,RationalVector p2,RationalVector p4,Rational n,List<RationalComplex[][][]> m,List<Integer> rs,RationalComplex[][][] neutrino,List<Ratio` (L22); `public int covary(Session106Interactions.Result y,int edge){Session106Descent.Arrow a=y.parents.descent.arrows.get(edge);need(a.parent.source.couplings==parents.laws.parents.couplings,"actual mass sou` (L23); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual scalar orbit request");ExteriorModuleFamily f=q.laws.parents.scalar.parent.parent;Session94Field K=Session94Field.fromRadicand` (L32)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L63; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L72

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`

### Session107TensorLaws

[groupimp/src/main/java/mathematics/jordan/Session107TensorLaws.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107TensorLaws.java#L1-L95)

SHA256: `80d857e37d889e8457641652536fbf166dcb0ae8c9b7c7fd4e6fc5ffa037ee4f`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Fixed-law reconstruction after forgetting the inherited abelian action. Uses existing actual-action Hom and exact rational elimination. No charge input.

Methods (signature lines): `public List<RationalComplex[][]> coefficients(){List<RationalComplex[][]> a=new ArrayList<>();for(RationalComplex[][] y:values)a.add(Qi.copy(y));return a;}` (L28); `public RationalComplex[][] majorana(){return majorana==null?null:Qi.copy(majorana);}public boolean valid(){return generated.valid()&&scalar.valid()&&couplings.valid();}` (L29); `public List<RationalComplex[][][]> comparisons(){List<RationalComplex[][][]> a=new ArrayList<>();for(RationalComplex[][][] x:comparisons)a.add(Session106Couplings.cp(x));return a;}` (L35); `private BasisElement(int f,String c,RationalComplex[][] v){factor=f;coordinate=c;value=Qi.copy(v);}public RationalComplex[][] matrix(){return Qi.copy(value);}` (L39); `public static Ambient ambient(Session106Generated.Result g){need(g!=null&&g.valid(),"actual generated module");ExteriorModuleFamily f=g.parents.comparison.parents.family;int ss=f.even.labels().size()-` (L47); `public int[] fieldBlocks(){return new int[]{Q,U,D,L,E,N};}` (L59); `public static Slots slots(Request q,Ambient a){ExteriorModuleFamily f=q.scalar.parent.parent;need(a.isotypics.size()==4&&a.isotypics.get(0).simple.dimension==6&&a.isotypics.get(1).simple.dimension==2&` (L62); `public static RationalMatrix equations(Request q,Ambient a){need(a.dimension==91,"calculated ambient dimension, not a carrier dimension");List<List<Rational>> columns=new ArrayList<>();for(BasisElemen` (L69); `public static Minor minor(RationalMatrix A){List<Integer> cols=A.pivotColumns();if(cols.isEmpty())return new Minor(Collections.emptyList(),cols,Rational.ONE);Rational[][] chosen=new Rational[A.rows()]` (L78); `public boolean valid(){return parents.valid()&&rank+kernel.size()==ambient.dimension;}` (L83); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual request");return construct(q,ambient(q.generated));}` (L85); `public static Result construct(Request q,Ambient a){need(q!=null&&q.valid()&&a!=null&&a.generated==q.generated,"matching actual ambient parent");Slots s=slots(q,a);RationalMatrix A=equations(q,a);List` (L86); `public static List<RationalComplex[][]> witnessDirac(){return Arrays.asList(integer(new long[][]{{1,0,0},{0,2,0},{0,0,3}}),integer(new long[][]{{1,1,0},{0,2,1},{1,0,3}}),integer(new long[][]{{2,0,0},{` (L88); `public static RationalComplex[][] integer(long[][] a){RationalComplex[][] b=Qi.zero(a.length,a[0].length);for(int i=0;i<a.length;i++)for(int j=0;j<a[0].length;j++)b[i][j]=Qi.of(a[i][j],0);return b;}` (L89); `public static RationalMatrix phaseKernel(Result r){Rational[][] embed=new Rational[r.ambient.dimension][7];for(Rational[] row:embed)Arrays.fill(row,Rational.ZERO);for(int b=0;b<r.ambient.basis.size();` (L92)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L11; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L37; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L38; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L50

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`

### Session107Theorem

[groupimp/src/main/java/mathematics/jordan/Session107Theorem.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107Theorem.java#L1-L22)

SHA256: `30f848eabd837c1f9583685a9d3a729467c479da615d2054146c8ae5c112fa0a`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Typed successor of the compatible v3, not a replacement source theorem.

Methods (signature lines): `public boolean valid(){return previous.valid()&&laws.valid()&&operator.valid()&&effective.valid();}` (L11); `private Result(Request q){parents=q;}public boolean valid(){return parents.valid();}` (L19); `public static Result compose(Request q){Session107TensorLaws.need(q!=null&&q.valid(),"actual compatible theorem request");return new Result(q);}` (L21)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L17; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L48; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L49; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L57

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session108PostC3Test.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`

### Session107TypedGraph

[groupimp/src/main/java/mathematics/jordan/Session107TypedGraph.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107TypedGraph.java#L1-L48)

SHA256: `6b4fa16aeb268cc18b66f9d65afd14a9421d6243ce845567faf2d4aca33205f8`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Only prerequisite/normal MathTool transfer orchestration; no hidden engines.

Methods (signature lines): `public static Session107TensorLaws.Result laws(ConcreteMathematics m,Session107TensorLaws.Request q){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.lawInputs,q,NODES.get("laws` (L13); `public static Session107Characters.Result characters(ConcreteMathematics m,Session107TensorLaws.Result q){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.laws,q,NODES.get("char` (L14); `public static Session107Operator.Result operator(ConcreteMathematics m,Session107Operator.Request q){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.operatorInputs,q,NODES.get(` (L15); `public static Session107IntrinsicParabolic.Result intrinsic(ConcreteMathematics m,Session106Generated.Result q){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session106.generated,q,NODE` (L16); `public static Session107Effective.Result effective(ConcreteMathematics m,Session107TensorLaws.Result q){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.laws,q,NODES.get("effect` (L17); `public static Session107Effective.Orbit orbit(ConcreteMathematics m,Session107Effective.OrbitRequest q){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.orbitInputs,q,NODES.get(` (L18); `public static Session107SourceGeometry.Result geometry(ConcreteMathematics m,Session107SourceGeometry.Request q){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.geometryInputs,` (L19); `public static Session107FluctuationMap.Result generatingPOST_C3(ConcreteMathematics m,Session107FluctuationMap.Request q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.ses` (L20); `public static Session107FluctuationMap.Support colourPOST_C3(ConcreteMathematics m,Session107FluctuationMap.Result q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.session` (L21); `public static Session107FluctuationMap.Sample fieldsPOST_C3(ConcreteMathematics m,Session107FluctuationMap.SampleRequest q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.s` (L22); `public static Session107FluctuationMap.Aligned alignedPOST_C3(ConcreteMathematics m,Session107FluctuationMap.AlignedRequest q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescen` (L23); `public static Session107FluctuationMap.Frame locusFramePOST_C3(ConcreteMathematics m,Session107FluctuationMap.FrameRequest q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent` (L24); `public static Session107Operator.Frozen independentLiftPOST_C3(ConcreteMathematics m,Session107Operator.LiftRequest q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.sessio` (L25); `public static Session107Characters.LiftCharacters liftCharactersPOST_C3(ConcreteMathematics m,Session107Operator.Frozen q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.se` (L26); `public static Session107GlobalAnomaly.RepresentationResult liftGlobalPOST_C3(ConcreteMathematics m,Session107Characters.LiftCharacters q){registered(m);return Session105TypedGraph.transfer(m,m.localCa` (L27); `public static Session107Completion.Couplings invariantCouplingsPOST_C3(ConcreteMathematics m,Session107Completion.CouplingRequest q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrier` (L28); `public static Session107Completion.Minimal minimalPOST_C3(ConcreteMathematics m,Session107Completion.MinimalRequest q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.sessio` (L29); `public static Session107Completion.Neutral neutralPOST_C3(ConcreteMathematics m,Session107Completion.NeutralRequest q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.sessio` (L30); `public static Session107FluctuationMap.ColourTheorem colourTheoremPOST_C3(ConcreteMathematics m,Session107FluctuationMap.Support q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierD` (L31); `public static Session108FamilyFluctuations.Basis familyFactorsPOST_C3(ConcreteMathematics m,Session108FamilyFluctuations.Request q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierD` (L32); `public static Session108FamilyFluctuations.Point familyFieldsPOST_C3(ConcreteMathematics m,Session108FamilyFluctuations.PointRequest q){registered(m);return Session105TypedGraph.transfer(m,m.localCarr` (L33); `public static Session108FamilyFluctuations.Aligned familyAlignedPOST_C3(ConcreteMathematics m,Session108FamilyFluctuations.AlignedRequest q){registered(m);return Session105TypedGraph.transfer(m,m.loca` (L34); `public static Session108LocusDescent.Result newDescentPOST_C3(ConcreteMathematics m,Session108LocusDescent.Request q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.session` (L35); `public static Session108LocusDescent.Structural globalMinimalPOST_C3(ConcreteMathematics m,Session108LocusDescent.StructuralRequest q){registered(m);return Session105TypedGraph.transfer(m,m.localCarri` (L36); `public static Session107Normalization.Result normalized(ConcreteMathematics m,Session107Normalization.Request q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.n` (L38); `public static Session107LawFrames.Result framed(ConcreteMathematics m,Session107LawFrames.Request q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.frameInputs,q` (L39); `public static Session107GlobalAnomaly.Result global(ConcreteMathematics m,Session107Characters.Result q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.character` (L40); `public static Session107OperatorFamily.Result operatorFamily(ConcreteMathematics m,Session107OperatorFamily.Request q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.sessio` (L41); `public static Session107Effective.Split split(ConcreteMathematics m,Session107Effective.SplitRequest q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.splitInput` (L42); `public static Session107ScalarOrbit.Result scalarOrbit(ConcreteMathematics m,Session107ScalarOrbit.Request q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.scal` (L43); `public static Session107ParabolicTransport.Result transport(ConcreteMathematics m,Session107ParabolicTransport.Request q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.ses` (L44); `public static Session107GeometryAdapter.Result adapter(ConcreteMathematics m,Session107GeometryAdapter.Request q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.` (L45); `public static Session107Completion.Result completion(ConcreteMathematics m,Session107Completion.Request q){registered(m);return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.complet` (L46); `public static Session107Theorem.Result theorem(ConcreteMathematics m,Session107Theorem.Request q){return Session105TypedGraph.transfer(m,m.localCarrierDescent.session107.theoremInputs,q,NODES.get("the` (L47)

Registration: No direct owner established by indexer; inspect the consuming owner.

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session107ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111SourceReductionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119SourceFoldJetsTest.java`; `groupimp/src/test/java/mathematics/jordan/Session109FiniteTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108PostC3Test.java`; `groupimp/src/test/java/mathematics/jordan/Session115CoupledTransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120SourceFermionActionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111TargetGradesTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117FoldDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116AdjointTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119VariationalDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122NativeIsotropyTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session112StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session107ConstructionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118GeneratedSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111SourceInteractionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119SourceDomainTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113GraphAssertions.java`; `groupimp/src/test/java/mathematics/jordan/Session109SourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110PolarizationTest.java`

### Session108FamilyFluctuations

[groupimp/src/main/java/mathematics/jordan/Session108FamilyFluctuations.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session108FamilyFluctuations.java#L1-L69)

SHA256: `fe7b9929e50dda2f091cd66f4f061bead5083fb00997282b025d33b1c0c863c3`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Expansion of ACCEPTED C3 orbit factors, not a repeated first-order kernel. Matrices stay32-site x3-family factors. No dense96 carrier is constructed.

Methods (signature lines): `public boolean valid(){return support.valid();}` (L19); `public boolean valid(){return parents.valid();}public Session107Operator.Lift lift(){return parents.support.parent.parents.basis.lift;}` (L24); `public List<Map<Integer,RationalComplex>> columns(){return columns;}` (L25); `public List<RationalComplex[][]> components(RationalVector c){need(c!=null&&c.dimension()==dimension,"actual factored family coordinates");Map<Integer,RationalComplex> x=new TreeMap<>();for(int k=0;k<` (L26); `public boolean contains(List<RationalComplex[][]> ds){return span.inRowSpace(realify(pack(ds)));}` (L27); `public boolean colourAdmits(List<RationalComplex[][]> ds){RationalComplex[][] P=parents.support.projector();for(RationalComplex[][] d:ds)if(!Qi.isZero(Qi.commutator(d,P)))return false;return true;}` (L28); `public static Basis construct(Request q){need(q!=null&&q.valid(),"actual family expansion request");try{byte[] digest=java.security.MessageDigest.getInstance("SHA-256").digest(q.factors);StringBuilder` (L37); `public boolean valid(){return parent.valid();}` (L46); `public boolean valid(){return parent.valid();}public List<RationalComplex[][]> dirac(){return Session107Operator.copy(dirac);}public List<List<RationalComplex[][]>> fields(){List<List<RationalComplex[` (L51); `public static Point point(PointRequest q){need(q!=null&&q.valid(),"actual family point");List<RationalComplex[][]> d=q.parent.components(q.coordinates);need(!q.requireColour||q.parent.colourAdmits(d),` (L53); `public boolean valid(){return parent.valid();}public List<RationalComplex[][]> coefficients(){return Session107Operator.copy(values);}public RationalComplex[] direction(){return h.clone();}public Rati` (L61); `private Aligned(AlignedRequest q,Point p,boolean active,RationalMatrix c){parents=q;point=p;nonzeroDoublet=active;comparison=c;}public boolean valid(){return parents.valid()&&point.valid();}` (L65); `public static Aligned aligned(AlignedRequest q){need(q!=null&&q.valid(),"actual family aligned-factorization request");List<RationalComplex[][]> ds=alignedMatrices(q,q.h,true);need(q.parent.colourAdmi` (L68)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L33; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L96; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L97; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L98; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L108; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L109; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L110

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session109FiniteTest.java`; `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111SourceInteractionTest.java`

### Session108LocusDescent

[groupimp/src/main/java/mathematics/jordan/Session108LocusDescent.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session108LocusDescent.java#L1-L78)

SHA256: `97376cbedc054768dab36abde8bd0a0a687d8608df9fe09a70d2c4c00861d391`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Adapter of the new locus to EXISTING authenticated overlaps/normalization. Nine32-site blocks encode family factors. No96x96 matrix, new solver, identity-filled arrow, flat-connection assumption or global-point selection.

Methods (signature lines): `public List<RationalComplex[][][]> blocks(){return Session107Normalization.copies(blocks);}` (L15); `public boolean valid(){return aligned.valid()&&diagram.valid();}` (L40); `public RationalComplex[][][] source(){return Session106Couplings.cp(source);}public RationalComplex[][][] target(){return Session106Couplings.cp(target);}public RationalComplex[][][] family(){return S` (L49); `public List<RationalComplex[][][]> coefficients(){return Session107Normalization.copies(transportedY);}` (L55); `private Result(Request q,List<Chart> v,List<Arrow> a,int c,int maps,boolean section,boolean chiral){parents=q;vertices=Collections.unmodifiableList(v);arrows=Collections.unmodifiableList(a);cellsCheck` (L59); `public boolean labelledSquare(int vertex,int a,int b){need(vertex>=0&&vertex<vertices.size()&&a>=0&&a<24&&b>=0&&b<24,"actual chart and fixed labels");Session94Field K=Session94Field.fromRadicands(pare` (L60); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual new-locus descent request");Session94Field K=Session94Field.fromRadicands(q.diagram.radicands);Session107Operator.Lift p=q.ali` (L63); `public boolean valid(){return minimal.valid()&&descent.valid();}` (L71); `private Structural(StructuralRequest q,RationalMatrix c){parents=q;scalarComparison=c;complexChiralGlobalPresentation=q.descent.complexChiralPresentation&&q.descent.parents.normalized!=null;pointSecti` (L75); `public static Structural extend(StructuralRequest q){need(q!=null&&q.valid(),"actual optional compatible global structural request");RationalMatrix C=q.descent.parents.aligned.comparison.multiply(q.mi` (L77)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L34; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L99; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L100; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L111; `groupimp/src/main/java/algebra/concrete/CCDRSession107Operations.java` L112

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session108CompletionTest.java`

### Session109CentralSupport

[groupimp/src/main/java/mathematics/jordan/Session109CentralSupport.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session109CentralSupport.java#L1-L24)

SHA256: `8e5c599fc3e3fa7f3440ffb88aa531a4a2d17af49f21638d2712ee03ee0b0526`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Colour-central original-(A,J) obstruction. No D-inclusive stage substitution.

Methods (signature lines): `public boolean valid(){return parent.valid();}` (L13); `public boolean valid(){return parents.valid();}public RationalComplex[][] left(){return Qi.copy(L);}public RationalComplex[][] right(){return Qi.copy(R);}public RationalComplex[][] projector(){return ` (L21); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual central-support request");Session107Operator.Lift p=q.parent;List<RationalComplex[][]> pi=p.left();RationalComplex[][] G=p.met` (L23)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L16; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L28; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L36

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session109FiniteTest.java`

### Session109Selection

[groupimp/src/main/java/mathematics/jordan/Session109Selection.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session109Selection.java#L1-L69)

SHA256: `841b860617e26bce54f569ed015d0d05258e42f87e7ba08017c6a6f5b6b80c4a`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Exact real orbit maps on the accepted FULL family domain. No source/admission filter.

Methods (signature lines): `public RationalVector project(RationalVector x){need(x!=null&&x.dimension()==domainDimension,"full real coefficient domain");Rational[] y=Echelon.zeros(dimension);for(int k=0;k<dimension;k++)y[k]=x.ge` (L15); `public RationalVector include(RationalVector x){need(x!=null&&x.dimension()==dimension,"sector inclusion domain");Rational[] y=Echelon.zeros(domainDimension);for(int k=0;k<dimension;k++)y[indices.get(` (L16); `public boolean valid(){return parent.valid();}` (L21); `public RationalVector reconstruct(RationalVector w,RationalVector x,RationalVector z){return weak.include(w).add(complement.include(x)).add(neutral.include(z));}` (L22); `public static Decomposition decompose(Session108FamilyFluctuations.Basis b){need(b!=null&&b.valid(),"actual accepted full family parent");List<List<Integer>> is=Arrays.asList(new ArrayList<>(),new Arr` (L27); `public boolean valid(){return parent.valid();}` (L31); `public RationalComplex[] generator(){return h.clone();}public RationalComplex[] coefficients(){return y.clone();}` (L36); `public RationalComplex transitionTo(Chart other){need(other!=null,"actual second chart");int r=Qi.isZero(h[0])?1:0;RationalComplex l=other.h[r].divide(h[r]);need(!Qi.isZero(l)&&Qi.equal(other.h,Qi.sca` (L37); `public boolean valid(){return parents.valid();}public RationalComplex[][] matrix(){return Qi.copy(W);}public List<RationalComplex[][]> full(){return Session107Operator.copy(full);}public List<Rational` (L43); `public List<RationalComplex[]> imageLine(){List<RationalComplex[]> out=new ArrayList<>();if(rank==1)out.add(charts.get(0).generator());return Collections.unmodifiableList(out);}` (L45); `public static Result extract(Request q){need(q!=null&&q.valid(),"actual full-family extraction request");Decomposition d=q.parent;RationalVector w=d.weak.project(q.coordinates),x=d.complement.project(` (L50); `public boolean valid(){return parent.valid()&&comparison.valid();}` (L54); `public static FullCertificate fullComparison(Result r){need(r!=null&&r.valid()&&r.rank<=1&&r.complementZero,"full scalar certificate requires common weak line AND zero complementary sectors; R_col/ran` (L57); `public boolean valid(){return parent.valid();}public RationalComplex[][] weakFrame(){return Qi.copy(S);}public RationalComplex[][] columnFrame(){return Qi.copy(T);}` (L61); `public boolean valid(){return parents.valid();}public RationalComplex[][] matrix(){return Qi.copy(W);}public RationalComplex[][] pseudoreality(){return Qi.copy(kappa);}public RationalComplex[][] metri` (L66); `public static Frame transport(FrameRequest q){need(q!=null&&q.valid(),"actual transported line data");RationalComplex[][] epsilon={{Qi.ZERO,Qi.ONE},{Qi.ONE.negate(),Qi.ZERO}},k=Qi.mul(q.S,Qi.mul(epsil` (L68)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L11; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L24; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L25; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L26; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L31; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L32; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L33; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L34

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session109FiniteTest.java`; `groupimp/src/test/java/mathematics/jordan/Session112StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111SourceInteractionTest.java`

### Session109SourceIncidence

[groupimp/src/main/java/mathematics/jordan/Session109SourceIncidence.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session109SourceIncidence.java#L1-L28)

SHA256: `d9e490812c6b8230856d3c324ae211c90310f24f9b4c1fd7ca97db1f4358a95b`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Sparse metric incidence comparison on ORIGINAL P7 graphs. Neither polar transport nor physical D.

Methods (signature lines): `public boolean valid(){return graph!=null;}` (L12); `public RationalComplex[][] comparison(){return Qi.mul(targetP,sourceP);}` (L17); `public boolean valid(){return parents.valid();}public int vertices(){return projectors.size();}public List<RationalComplex[][]> projectors(){return Session107Operator.copy(projectors);}` (L22); `public List<RationalComplex[]> differential(List<RationalComplex[]> section){need(section!=null&&section.size()==vertices(),"actual source cochain domain");for(int i=0;i<vertices();i++)need(section.ge` (L24); `public List<RationalComplex[]> adjoint(List<RationalComplex[]> cochain){need(cochain!=null&&cochain.size()==edges.size(),"actual edge-cochain domain");List<RationalComplex[]> out=new ArrayList<>();for` (L25); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual P7 metric-incidence parent");List<RationalComplex[][]> ps=new ArrayList<>();for(Session86Base.Sp L:q.graph.L){RationalComplex[` (L27)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L17; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L29; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L37

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session109FiniteTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120SourceFermionActionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117FoldDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119VariationalDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122NativeIsotropyTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118GeneratedSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119SourceDomainTest.java`; `groupimp/src/test/java/mathematics/jordan/Session109SourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110PolarizationTest.java`

### Session109SourceMultiplicity

[groupimp/src/main/java/mathematics/jordan/Session109SourceMultiplicity.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session109SourceMultiplicity.java#L1-L68)

SHA256: `c6a84b135c69bdba796c9bf341cae45b44d6acba3aeb70945c667ce47d39ff3d`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Native algebraic C0(K;S+) multiplicity and actual external-Levi comparisons. Not physical family-three selection, nonlinear source-state admission or AD229 induction.

Methods (signature lines): `public int[] bracket(int i,int j){int[] a=pairs.get(i),b=pairs.get(j),c=new int[45];if(a[1]==b[0])term(c,a[0],b[1],2);if(a[0]==b[0])term(c,a[1],b[1],-2);if(a[0]==b[1])term(c,a[1],b[0],2);if(a[1]==b[1]` (L16); `public List<int[]> generatorPairs(){List<int[]> p=new ArrayList<>();for(int[] a:pairs)p.add(a.clone());return p;}` (L17); `public boolean valid(){return parent.valid()&&dimension==16*multiplicity;}` (L25); `public List<RationalComplex[]> evaluate(RationalComplex[] coefficient,RationalComplex[] s){need(coefficient!=null&&coefficient.length==multiplicity&&s!=null&&s.length==16,"actual multiplicity/spinor e` (L26); `public RationalComplex[][] coordinates(List<RationalComplex[]> section){need(section!=null&&section.size()==multiplicity,"actual spinor0-cochain parent domain");RationalComplex[][] C=Qi.zero(16,multip` (L27); `public List<RationalComplex[]> reconstruct(RationalComplex[][] coordinates){Session107TensorLaws.shape(coordinates,16,multiplicity);List<RationalComplex[]> out=new ArrayList<>();for(int j=0;j<multipli` (L28); `public static Cochains construct(Session109SourceIncidence.Result p){need(p!=null&&p.valid(),"actual native P7 graph/metric parent");return new Cochains(p);}` (L30); `public boolean valid(){return from.valid()&&to.valid();}public int[] vertices(){return vertices.clone();}` (L35); `public boolean valid(){return parents.valid();}public RationalComplex[][] multiplicityMap(){return Qi.copy(multiplicityMap);}` (L40); `public List<RationalComplex[]> pullback(List<RationalComplex[]> fine){parents.to.coordinates(fine);List<RationalComplex[]> c=new ArrayList<>();for(int i:parents.vertices)c.add(fine.get(i).clone());ret` (L41); `public static Restriction restrict(RestrictionRequest q){need(q!=null&&q.valid(),"actual source restriction request");return new Restriction(q);}` (L43); `public boolean valid(){return source.valid()&&target.valid()&&category==ComparisonCategory.EXTERNAL_D5_LEVI;}public RationalComplex[][][] coefficients(){return Session106Couplings.cp(coefficients);}` (L49); `public RationalComplex[][][] nativeCoordinates(){return Session106Couplings.cp(coordinates);}public RationalComplex[][][] inverseCoordinates(){return Session106Couplings.cp(inverseCoordinates);}public` (L55); `public boolean valid(){return parents.valid();}public List<RationalComplex[][][]> vertexMaps(){List<RationalComplex[][][]> x=new ArrayList<>();for(RationalComplex[][][] a:vertexMaps)x.add(Session106Co` (L65); `public static Comparison compare(ComparisonRequest q){need(q!=null&&q.valid(),"actual source/external-comparison request");return new Comparison(q);}` (L67)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L19; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L20; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L38; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L39; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L40; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L41; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L42; `groupimp/src/main/java/algebra/concrete/CCDRSession109Operations.java` L43

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120SourceFermionActionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117FoldDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119VariationalDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122NativeIsotropyTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118GeneratedSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119SourceDomainTest.java`; `groupimp/src/test/java/mathematics/jordan/Session109SourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`

### Session110Centralizer

[groupimp/src/main/java/mathematics/jordan/Session110Centralizer.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Centralizer.java#L1-L26)

SHA256: `72fc2edeef5022465a870456d98160db06daeaca1c977be4f1aac717dcc8951b`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Complete E8 centralizer of ONE actually closed fixed-D5 graded embedding, by nine separate graded kernels (max54 variables). No dense248 adjoint, no old990 replay.

Methods (signature lines): `public RationalComplex[][][] basis(){return Session106Couplings.cp(kernel);}public RationalComplex[][][] equations(){return Session106Couplings.cp(equations);}` (L11); `public boolean valid(){return parent.valid()&&parent.bracketClosed&&parent.fixedD5Compatible;}public RationalComplex[][][] structureConstants(){return Session106Couplings.cp(structure);}public Rationa` (L23); `public static Result construct(Session110Graded.Result p){need(p!=null&&p.valid(),"actual parameterized graded result");return new Result(p);}` (L25)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L29; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L36

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session111CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`

### Session110Deformation

[groupimp/src/main/java/mathematics/jordan/Session110Deformation.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Deformation.java#L1-L81)

SHA256: `6bec08795ceaf18cdc95e387aa015f23b0ed9a7ce271e03d13a7bcb619a003cd`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Factored affine-cone configuration Zariski tangent / common complexified Spin action. Vertex tangent frames have size16x11, edge operators size<=19x22. NO dense16|V| representation is constructed. Global elimination uses the existing sparse Q engine, restricting scalars Q(i)/Q, not a new Hom/representation solver. Multiple-edge configurations may be singular: this is H^1 of the linearized constraints, not a claim that every infinitesimal variation integrates.

Methods (signature lines): `public RationalComplex[][] frameMatrix(){return Qi.copy(M);}public RationalComplex[][] kernel(){return Qi.copy(K);}public RationalComplex[][] cokernel(){return Qi.copy(C);}public RationalComplex[][] l` (L30); `public static RationalComplex[][] annihilatorVariation(Session110Normal.Result n,RationalComplex[] u){n.tangentCoordinates(u);RationalComplex[] p=Session110Polarization.full(n.parents.point()),du=Sess` (L36); `public boolean valid(){return parent.valid()&&quotientDimension>=0;}` (L61); `public List<Map<Integer,Rational>> tangentBasis(){return freeze(tangentBasis);}public List<Map<Integer,Rational>> quotientBasis(){return freeze(quotientBasis);}public List<Map<Integer,Rational>> stabi` (L62); `public List<RationalComplex[]> reconstruct(Map<Integer,Rational> c){checkCoordinates(c);List<RationalComplex[]> v=new ArrayList<>();for(int i=0;i<parent.vertices.size();i++){RationalComplex[] x=Qi.zer` (L63); `public Map<Integer,Rational> coordinates(List<RationalComplex[]> v){need(v!=null&&v.size()==parent.vertices.size(),"factored actual configuration variations");Map<Integer,Rational> out=new TreeMap<>()` (L64); `public boolean annihilates(Map<Integer,Rational> c){checkCoordinates(c);for(Map<Integer,Rational> r:constraintRows()){Rational s=Rational.ZERO;for(Map.Entry<Integer,Rational> e:r.entrySet())s=s.add(e.` (L66); `public List<Map<Integer,Rational>> constraintRows(){List<Map<Integer,Rational>> rows=new ArrayList<>();for(Edge d:edges)for(int i=0;i<19;i++){Map<Integer,RationalComplex> row=new TreeMap<>();for(int j` (L68); `public Map<Integer,Rational> quotient(List<RationalComplex[]> v){Map<Integer,Rational> c=coordinates(v);need(annihilates(c),"actual determinantal incidence tangent, not just polarization equations");r` (L69); `public List<RationalComplex[]> act(RationalComplex[] z,List<RationalComplex[]> v){need(z!=null&&z.length==45,"actual source Lie coefficients");Map<Integer,Rational> c=coordinates(v);need(annihilates(c` (L71); `public static Complex construct(Session110Normal.Bundle p){need(p!=null&&p.valid(),"actual nonzero pure normal bundle parent");return new Complex(p);}` (L73); `public static List<RationalComplex[]> restrict(Session109SourceMultiplicity.Restriction map,Complex coarse,Complex fine,List<RationalComplex[]> v){need(map!=null&&map.valid()&&coarse!=null&&fine!=null` (L74)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L11; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L25

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110PolarizationTest.java`

### Session110Graded

[groupimp/src/main/java/mathematics/jordan/Session110Graded.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Graded.java#L1-L135)

SHA256: `d0b60fb31dd439049e9ae791ffe0e0dfc08ff6f2748c20bb060dbe43b3016ab4`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> The existing actual-pair graded producer, extended after its committed S110 handoff. Factored source16/46/16, target grades<=64. No second bridge, dense78/248 adjoint, Hermitian coefficient dual, or normalization request precondition.

Methods (signature lines): `public RationalComplex[][] fieldVector(){return copy(u);}public RationalComplex[][] fieldCovector(){return copy(phi);}` (L20); `public RationalComplex[] vector(){return rational(u);}public RationalComplex[] covector(){return rational(phi);}public boolean valid(){return source.valid()&&target.valid();}` (L22); `public boolean valid(){return parents.valid();}public RationalComplex[] fieldContraction(){return contractionK.clone();}public RationalComplex[][][] negativeMap(){return Session106Couplings.cp(minus);` (L88); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual graded equation request");return new Result(q);}` (L90); `public static List<HomogeneousBranch> homogeneousBranches(Result r){need(r!=null&&r.embedding,"actual fixed-D5 source identification before branch interpretation");List<HomogeneousBranch> out=new Arra` (L95); `public RationalComplex[][] centerCoefficients(){return copy(center);}public boolean valid(){return maps.valid();}` (L101); `public static RationalComplex[][] solvedCenterCoefficients(Result r){need(r!=null&&r.valid(),"actual result for central coefficients");Session94Field K=Session94Field.fromRadicands(r.parents.target.ra` (L104); `public boolean valid(){return parents.valid();}public RationalComplex[][][] zeroMap(){return Session106Couplings.cp(suppliedZero);}public RationalComplex[][][] oppositeDefects(){return Session106Coupl` (L108); `public static FullDefects defects(FullRequest q){need(q!=null&&q.valid(),"actual unfixed central-image request");return new FullDefects(q);}` (L110); `public RationalComplex[][][] minusToPlus(){return Session106Couplings.cp(minusToPlus);}public RationalComplex[][][] plusToMinus(){return Session106Couplings.cp(plusToMinus);}public RationalComplex[][]` (L120); `public static ImageReversal reversal(Result r,int sign){return new ImageReversal(r,sign);}` (L122); `public RationalComplex[][][] sourceMinusToPlus(){return Session106Couplings.cp(mp);}public RationalComplex[][][] sourcePlusToMinus(){return Session106Couplings.cp(pm);}public RationalComplex[][][] sou` (L132); `public static AmbientReversal ambientReversal(Result r){return new AmbientReversal(r);}` (L134)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L4; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L9; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L17; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L27; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L28; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L31; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L27; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L28; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L35

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session111CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`

### Session110JordanBridge

[groupimp/src/main/java/mathematics/jordan/Session110JordanBridge.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110JordanBridge.java#L1-L30)

SHA256: `0631563e0fc9909dd60d8f39945cb4e5dae8bac7f41f39b2dc2efff0412c0cc5`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual native bi-Cayley pair to the existing Fock Clifford model. Distinct pair grades; trace-dual opposite carrier, not kappa silently treated as a bilinear identification.

Methods (signature lines): `public boolean valid(){return parent.valid()&&pair==ExceptionalJordanPairs.biCayleyPair();}` (L26); `public RationalComplex[][] fockToMinus(){return Qi.copy(even);}public RationalComplex[][] plusToOdd(){return Qi.copy(odd);}public RationalComplex[][] tracePairing(){return Qi.copy(trace);}public Ratio` (L27); `public static Result construct(Session110Polarization.Result p){need(p!=null&&p.valid(),"actual native polarization parent");return new Result(p);}` (L29)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L26; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L34

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session111SourceInteractionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`

### Session110Maps

[groupimp/src/main/java/mathematics/jordan/Session110Maps.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Maps.java#L1-L41)

SHA256: `bd426b75dd629ee71e42ef55fed77c40fa5a7fd2c55ae2d02a4c85b0e753c254`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Specialized arrows on actual S110 complexes. Not the S109 E0 complete-category engine.

Methods (signature lines): `public int[] vertexMap(){return vertexMap.clone();}public boolean valid(){return coarse.valid()&&fine.valid();}` (L9); `public boolean valid(){return parents.valid();}public List<RationalComplex[][]> coordinateBlocks(){return Session107Operator.copy(blocks);}public List<Map<Integer,Rational>> quotientImages(){return Se` (L18); `public List<RationalComplex[]> apply(List<RationalComplex[]> v){need(v!=null&&parents.fine.annihilates(parents.fine.coordinates(v)),"actual fine incidence tangent");List<RationalComplex[]> w=new Array` (L19); `public static Restriction restriction(RestrictionRequest q){need(q!=null&&q.valid(),"actual supplied deformation restriction");return new Restriction(q);}` (L21); `public Rational[][] jacobian(int vertex){Rational[][] A=new Rational[32][32];for(Rational[] row:A)Arrays.fill(row,Rational.ZERO);int off=0;for(ResetDifferentialCertificate c:actualResets.get(vertex)){` (L26); `public boolean valid(){return before.valid()&&after.valid();}` (L27); `public List<RationalComplex[]> apply(List<RationalComplex[]> v){need(v!=null&&parents.before.annihilates(parents.before.coordinates(v)),"actual before-reset admissible variation");List<RationalComplex` (L37); `public boolean valid(){return parents.valid();}public List<Map<Integer,Rational>> quotientImages(){return Session110Deformation.freeze(images);}` (L38); `public static ResetDerivative reset(ResetRequest q){need(q!=null&&q.valid(),"actual eligible registered internal-reset derivative parents");return new ResetDerivative(q);}` (L40)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L30; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L31; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L37; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L45; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L50; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L51; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L52

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`

### Session110Normal

[groupimp/src/main/java/mathematics/jordan/Session110Normal.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Normal.java#L1-L61)

SHA256: `cb325f3d601e133be30dce78a8d309b2ab820323163b4572a498ba39a27d1067`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Exact evaluated normal sequence over Q(i), extending to C. The global/local-scheme proof is in POLARIZATION_NORMAL_PROOF.md; catalog ranks are controls, not its proof.

Methods (signature lines): `public RationalComplex[] point(){return point.clone();}public boolean valid(){return parent.valid()&&!Qi.isZero(point);}` (L12); `public boolean valid(){return parents.valid()&&rank==5&&tangentDimension==11;}` (L29); `public RationalComplex[][] differential(){return Qi.copy(beta);}public RationalComplex[][] tangent(){return Qi.copy(kernel);}public RationalComplex[][] annihilator(){return Qi.copy(L);}` (L30); `public RationalComplex[][] quotient(){return Qi.copy(quotient);}public RationalComplex[][] lift(){return Qi.copy(normalLift);}` (L31); `public RationalComplex[][] radialProjector(){return Qi.copy(P2);}public RationalComplex[][] halfProjector(){return Qi.copy(P1);}public RationalComplex[][] normalProjector(){return Qi.copy(P0);}` (L32); `public RationalComplex[] normalCoordinates(RationalComplex[] variation){Session110Polarization.checkSpinor(variation);return Qi.apply(quotient,variation);}` (L33); `public RationalComplex[] tangentPart(RationalComplex[] variation){Session110Polarization.checkSpinor(variation);return Qi.apply(Qi.add(P2,P1),variation);}` (L34); `public RationalComplex[] tangentCoordinates(RationalComplex[] v){Session110Polarization.checkSpinor(v);need(Qi.isZero(Qi.apply(beta,v)),"admissible cone tangent has ZERO normal image");RationalComplex` (L36); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual nonzero pure normal request");return new Result(q);}` (L38); `public boolean valid(){return parent.valid()&&vertices.size()==parent.parent.vertices();}` (L42); `public List<RationalComplex[]> evaluate(List<RationalComplex[]> w){need(w!=null&&w.size()==vertices.size(),"factored vertex variations");List<RationalComplex[]> s=new ArrayList<>();for(int i=0;i<w.siz` (L44); `public List<RationalComplex[]> incidence(List<RationalComplex[]> w){return parent.parent.differential(evaluate(w));}` (L45); `public List<RationalComplex[]> incidenceAdjoint(List<RationalComplex[]> edgeValues){List<RationalComplex[]> d=parent.parent.adjoint(edgeValues),out=new ArrayList<>();for(int i=0;i<vertices.size();i++)` (L47); `public boolean valid(){return parent.valid();}public List<RationalComplex[]> edgeValues(){List<RationalComplex[]> z=new ArrayList<>();for(RationalComplex[] x:values)z.add(x.clone());return Collections` (L52); `public boolean valid(){return parents.valid();}public List<RationalComplex[]> values(){List<RationalComplex[]> z=new ArrayList<>();for(RationalComplex[] x:values)z.add(x.clone());return Collections.un` (L57); `public static Adjoint adjoint(AdjointRequest q){need(q!=null&&q.valid(),"actual adjoint request");return new Adjoint(q);}` (L59); `public static Bundle bundle(Session110Polarization.Result p){need(p!=null&&p.valid(),"actual native polarization parent");return new Bundle(p);}` (L60)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L10; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L11; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L18; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L19; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L20; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L24; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L32; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L33; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L38

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110PolarizationTest.java`

### Session110Polarization

[groupimp/src/main/java/mathematics/jordan/Session110Polarization.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Polarization.java#L1-L82)

SHA256: `a4aaa717a397b32f32dda4abc53ada4f91508bcc4ed83b207c9695681cadedb1`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Specialized tensor on the EXISTING five-mode Fock model, not another Clifford engine. Raw B: Lambda-even(U) x Lambda-odd(U) -> det(U), COMPLEX BILINEAR. The fixed ordered volume trivializes det(U). The native Spin action includes the determinant half-twist; B and beta are invariant in that Spin trivialization. See docs/audit/session110/POLARIZATION_NORMAL_PROOF.md for the line-bundle theorem.

Methods (signature lines): `public RationalComplex[][] pairing(){return Qi.copy(pairing);}` (L61); `public List<RationalComplex[][]> coefficients(){return Session107Operator.copy(coefficients);}` (L62); `public RationalComplex[] beta(RationalComplex[] u,RationalComplex[] w){checkSpinor(u);checkSpinor(w);RationalComplex[] o=Qi.zeros(10);for(int a=0;a<10;a++)o[a]=bilinear(u,Qi.apply(coefficients.get(a),` (L63); `public RationalComplex[][] at(RationalComplex[] p){checkSpinor(p);RationalComplex[][] M=Qi.zero(10,16);for(int a=0;a<10;a++)for(int j=0;j<16;j++)for(int i=0;i<16;i++)M[a][j]=M[a][j].add(p[i].multiply(` (L64); `public static synchronized Tensor tensor(){if(TENSOR==null)TENSOR=new Tensor();return TENSOR;}` (L67); `public boolean valid(){return parent!=null&&parent.valid();}` (L71); `public static Result construct(Session109SourceIncidence.Result p){need(p!=null&&p.valid(),"actual original source incidence parent, not a physical interaction");return new Result(p);}` (L73)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L9; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L17; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L22

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120SourceFermionActionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117FoldDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119VariationalDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118GeneratedSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119SourceDomainTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110PolarizationTest.java`

### Session110Velocity

[groupimp/src/main/java/mathematics/jordan/Session110Velocity.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Velocity.java#L1-L21)

SHA256: `64b8bca44e3b5cbbde5f4510474d76584bf2005df12afd1031d456692ea44502`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Constraint diagnostic on an ACTUAL internal spinor configuration, registered late on the existing reset owner. No source-state/spatial/reset/evolution identification is invented.

Methods (signature lines): `public List<RationalComplex[]> values(){List<RationalComplex[]> v=new ArrayList<>();for(RationalComplex[] x:values)v.add(x.clone());return Collections.unmodifiableList(v);}public boolean valid(){retur` (L12); `public boolean valid(){return parents.valid();}public List<RationalComplex> innerProducts(){return innerProducts;}public Map<Integer,Rational> quotient(){return Collections.unmodifiableMap(new TreeMap` (L18); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual internal configuration velocity request, not a missing native reset");return new Result(q);}` (L20)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L44; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L47; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L48; `groupimp/src/main/java/algebra/concrete/CCDRSession110Operations.java` L49

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session110ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session110PolarizationTest.java`

### Session111Equivalence

[groupimp/src/main/java/mathematics/jordan/Session111Equivalence.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session111Equivalence.java#L1-L69)

SHA256: `f29d1f8c678b956b4f777c35e03bf92e561603d61d1dcbc22b26a61eef422335`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Integrated actual root-centralizer action on the COMPLETE native half-spin multiplicity4. Extends the accepted graded producer; no second native bridge. Complete elementary root action, faithful target generation and an actual determinant quartic identify the FULL field-valued pointwise D5 centralizer. No compatible compact/real marking is silently imposed.

Methods (signature lines): `public RationalComplex[] scale(){return scale.clone();}public RationalComplex[][][] matrix(){return Session106Couplings.cp(matrix);}` (L13); `public List<Integer> lieCarrier(){return Collections.unmodifiableList(new ArrayList<>(Session110Graded.model(source,target,Session110Graded.Branch.MIXED).zero));}` (L27); `public RationalComplex[][][] liftLie(RationalComplex[][][] X){Session94Field K=Session94Field.fromRadicands(target.radicands);List<Integer> out=lieCarrier();need(X.length==4&&X[0].length==4&&K.isZero(` (L28); `public boolean valid(){return source.valid()&&target.valid();}` (L29); `public static synchronized Action action(Session110Graded.Result r){need(r!=null&&r.valid(),"actual native coefficient result");Map<Session106Generated.Result,Action> a=CACHE.computeIfAbsent(r.parents` (L32); `public boolean valid(){return from.valid()&&to.valid();}` (L36); `public RationalComplex[] parameter(){return parameter.clone();}public RationalComplex[] coefficient(){return coefficient.clone();}` (L45); `public boolean valid(){return parents.valid()&&action.valid();}public RationalComplex[][][] matrix(){return Session106Couplings.cp(matrix);}public RationalComplex[][][] fromProjector(){return Session1` (L66); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual equivalence request");return new Result(q);}` (L68)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L5; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L18; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L29; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L30; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L32

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session111SourceInteractionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111CompletionTest.java`

### Session111SourceInteraction

[groupimp/src/main/java/mathematics/jordan/Session111SourceInteraction.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session111SourceInteraction.java#L1-L46)

SHA256: `f4a8130638879d8534bc2a164157dd0ce508fe5519cf941f6cc05aa77a200887`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Native Clifford-real vector / actual polarization into the ENTIRE frozen D domain. Admission is full accepted first-order membership, never scalar count. The frozen algebra/lift, spacetime interpretation and rank-three family remain equipped data; this operation does not adopt a new CCDR axiom or R_med.

Methods (signature lines): `public RationalVector vector(){return new RationalVector(Session107FluctuationMap.values(vector));}public RationalComplex[][] family(){return Qi.copy(family);}public boolean valid(){return source.vali` (L12); `public boolean valid(){return source.valid()&&target.valid();}public RationalMatrix admittedBasis(){return admission;}public RationalMatrix quotientResidual(){return residual;}public RationalMatrix na` (L33); `public boolean valid(){return parents.valid()&&audit.valid();}public List<RationalComplex[][]> rawDirac(){return Session107Operator.copy(raw);}` (L43); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual source interaction request");return new Result(q);}` (L45)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L6; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L19; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L33; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L34; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L35

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session111SourceReductionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115CoupledTransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116AdjointTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session112StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111SourceInteractionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`

### Session111SourceReduction

[groupimp/src/main/java/mathematics/jordan/Session111SourceReduction.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session111SourceReduction.java#L1-L78)

SHA256: `4c0a469ef728a5b5d7bdb065a40f28489bf973e73a4c2af79857e4bc06fc13c9`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Joint NATIVE framed/ray stabilizers and actual Spin transport. The source plane is still obtained from the supplied frozen first-order lift. Neither its independent selection nor a native phase framing is silently adopted. Transport reuses Session107FluctuationMap.Frame, never a parallel Lift.

Methods (signature lines): `public boolean valid(){return source.valid()&&(previous==null||previous.valid()&&previous.parents.source==source);}` (L24); `public boolean valid(){return parent.valid();}public RationalMatrix plane(){return plane;}public RationalMatrix complexStructure(){return complexStructure;}public RationalMatrix rayEquations(){return ` (L58); `public boolean valid(){return parents.valid()&&audit.valid()&&frame.valid();}public RationalComplex[][] spin(){return Qi.copy(spin);}public RationalComplex[][] incomingSpin(){return Qi.copy(incomingSp` (L75); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual native joint reduction request");return new Result(q);}` (L77)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L7; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L20; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L36; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L37; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L38

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session111SourceReductionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115CoupledTransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session112StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`

### Session111TargetGrades

[groupimp/src/main/java/mathematics/jordan/Session111TargetGrades.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session111TargetGrades.java#L1-L112)

SHA256: `22fe85ab70f2fa9f7fd737bfc13fe6bd4f22347138c0ff20b6bd156ab23a2ad9`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Disjoint S111 target-side audit. Does NOT construct or replace the owned S110 Jordan/Clifford/graded producer. All brackets delegate to the actual S94 parent; grading comes from S106 integer cocharacter, NEVER S94's mod-five array.

Methods (signature lines): `public int[][] highestWeights(){return cp(jointWeights);}` (L25); `public int dimension(){return maps.size();}` (L40); `public RationalComplex[][] evaluate(RationalComplex[] c){need(c!=null&&c.length==dimension(),"complete unfixed target-Hom coefficient count");RationalComplex[][] M=Qi.zero(targetRoots.size(),reference` (L41); `public RationalComplex[] reconstruct(RationalComplex[][] M){need(M!=null&&M.length==targetRoots.size(),"actual target-Hom output carrier");for(RationalComplex[] row:M)need(row!=null&&row.length==refer` (L42); `public List<RationalComplex[][]> basis(){List<RationalComplex[][]> z=new ArrayList<>();for(RationalComplex[][] M:maps)z.add(cp(M));return Collections.unmodifiableList(z);}` (L43); `public Piece piece(int q){need(q>=-4&&q<=4,"integer target grade -4..4");return pieces.get(q+4);}` (L79); `public Hom hom(int ref,int q){need(ref==-1||ref==1,"actual reference half-spin grade +/-1");need(q>=-4&&q<=4,"integer target grade -4..4");return homs.get((ref==-1?0:9)+q+4);}` (L80); `public int[] grades(){return grades.clone();}public RationalComplex[] gradingCenter(){return center.clone();}public RationalComplex[][] centralizerCartan(){return cp(fullCentralizerCartan);}` (L81); `public List<int[]> bracketEntries(){List<int[]> a=new ArrayList<>();for(int[] b:brackets)a.add(b.clone());return Collections.unmodifiableList(a);}` (L82); `public int[] root(int r){need(r>=0&&r<240,"actual root index");return bracketParent.roots.get(r).clone();}` (L83); `public int[] rootCoefficients(int r){need(r>=0&&r<240,"actual root index");return bracketParent.coef.get(r).clone();}` (L84); `public boolean valid(){return parent.valid()&&parent.parent==rootParent&&Session94Strat.e8()==bracketParent;}` (L85); `public void requireParent(Session106Parabolic.Result p){need(p==parent,"exact actual parabolic parent identity, not array or dimension equality");}` (L86); `public RationalComplex bilinearRootPair(int r){int n=E8SubsystemClassification.neg(r);return Qi.of(Session94Strat.eps(bracketParent.coef.get(r),bracketParent.coef.get(n),bracketParent.cartan),0);}` (L87); `public RationalComplex cartanWeight(RationalComplex[] h,int r){RationalComplex v=Qi.ZERO;for(int i=0;i<8;i++){int w=Session94Strat.dot(Session94Strat.SIMPLE[i],bracketParent.roots.get(r));v=v.add(h[i]` (L88); `public boolean valid(){return parent.valid();}` (L95); `public boolean valid(){return parents.valid();}public Map<Integer,RationalComplex> gradingImage(){return grading;}` (L107); `public static MixingWitness mix(MixingRequest q){need(q!=null&&q.valid(),"actual target mixing request");return new MixingWitness(q);}` (L109); `public static synchronized Result construct(Session106Parabolic.Result p){need(p!=null&&p.valid(),"actual S106 integer parabolic parent");Result r=CACHE.get(p);if(r==null){r=new Result(p);CACHE.put(p,` (L111)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L3; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L15; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L16; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L22; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L24; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L25; `groupimp/src/main/java/algebra/concrete/CCDRSession111Operations.java` L26

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session111SourceReductionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119SourceFoldJetsTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115CoupledTransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120SourceFermionActionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111TargetGradesTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117FoldDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116AdjointTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119VariationalDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122NativeIsotropyTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session112StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118GeneratedSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111SourceInteractionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session111CompletionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119SourceDomainTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`

### Session112Channels

[groupimp/src/main/java/mathematics/jordan/Session112Channels.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session112Channels.java#L1-L165)

SHA256: `9f0022e6f6899274b9a44764a33df00392aa579e7298c68914aa8b8e65cff172`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Exterior-indexed odd Clifford blocks in the existing32/16 Fock carriers. This is a COMPLETE DIAGNOSTIC complex envelope, not an adopted field model.

Methods (signature lines): `public boolean valid(){return parent.valid();}public List<RationalComplex[][]> blocks(){return Session107Operator.copy(blocks);}public int[] masks(){return masks.clone();}public int[] degrees(){return` (L24); `public RationalComplex[] coefficients(RationalComplex[][] s){Session107TensorLaws.shape(s,16,16);RationalComplex[] c=Qi.zeros(blocks.size());for(int k=0;k<c.length;k++)c[k]=inner(blocks.get(k),s).divi` (L25); `public RationalComplex[][] reconstruct(RationalComplex[] c){need(c!=null&&c.length==blocks.size(),"all actual chiral channel coefficients");RationalComplex[][] s=Qi.zero(16,16);for(int k=0;k<c.length;` (L26); `public static synchronized Tensor tensor(Session110JordanBridge.Result p){need(p!=null&&p.valid(),"actual native pairing/Clifford parent");return TENSORS.computeIfAbsent(p,Tensor::new);}` (L30); `public boolean valid(){return equipped.valid()&&tensors.valid();}` (L34); `public boolean valid(){return parents.valid();}public RationalComplex[][] comparison(){return Qi.copy(C);}public RationalComplex[][] rightInverse(){return Qi.copy(R);}public RationalComplex[][] amplit` (L54); `public List<RationalComplex[][]> raw(List<RationalComplex[][]> s){need(s!=null&&s.size()==9,"nine factored chiral coefficient blocks, no dense96 carrier");List<RationalComplex[][]> out=new ArrayList<>` (L56); `public List<RationalComplex[][]> coefficients(RationalVector coordinates){need(coordinates!=null&&coordinates.dimension()==dimension,"actual complete admitted coefficients");Map<Integer,RationalComple` (L57); `public Session109Selection.Result scalar(RationalVector c){return Session109Selection.extract(new Session109Selection.Request(parents.equipped.audit.target,c));}` (L58); `public RationalVector coordinates(List<RationalComplex[][]> s){return Session111SourceInteraction.coordinates(parents.equipped.audit.target.parent,raw(s));}` (L59); `public boolean valid(){return parent.valid();}public List<RationalComplex[][]> blocks(){return Session107Operator.copy(blocks);}` (L68); `public Map<Integer,RationalComplex> entries(){return entries;}` (L76); `public boolean valid(){return parents.valid();}public List<RationalComplex[][]> raw(){return Session107Operator.copy(raw);}public List<Residual> residuals(){return residuals;}` (L89); `public RationalVector coordinates(){return coordinates==null?null:new RationalVector(Session107FluctuationMap.values(coordinates));}` (L90); `public boolean valid(){return source.valid()&&arrow.valid()&&(previous==null||previous.valid());}` (L108); `public boolean valid(){return parents.valid();}public List<RationalComplex[][]> raw(){return Session107Operator.copy(raw);}public List<RationalComplex[][]> coefficients(){return Session107Operator.cop` (L120); `public static TransportResult transportResiduals(TransportRequest q){need(q!=null&&q.valid(),"actual residual transport request");return new TransportResult(q);}` (L123); `public boolean valid(){return parent.valid();}` (L129); `public boolean valid(){return parents.valid();}public RationalMatrix factor(){return factor;}public List<RationalComplex[][]> coefficients(){return Session107Operator.copy(coefficients);}` (L139); `public static SumResult declaredSum(SumRequest q){need(q!=null&&q.valid(),"actual supplied declared-sum request");return new SumResult(q);}` (L141); `public static RawResult residuals(RawRequest q){need(q!=null&&q.valid(),"actual arbitrary-input diagnostic residual request");return new RawResult(q);}` (L142); `public boolean valid(){return parent.valid();}public RationalMatrix factor(){return factor;}` (L158); `public static ElementaryIntersection elementary(Session111SourceInteraction.Result r){need(r!=null&&r.valid(),"actual supplied vector-channel result");return new ElementaryIntersection(r);}` (L160); `public static Admission admit(AdmissionRequest q){need(q!=null&&q.valid(),"actual diagnostic channel admission");return new Admission(q);}` (L161); `public static List<RationalComplex[][]> transport(Admission a,Session111SourceReduction.Result arrow,List<RationalComplex[][]> s){need(a!=null&&a.valid()&&arrow!=null&&arrow.valid()&&arrow.parents.sou` (L164)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L11; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L24; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L25; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L32; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L33; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L34; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L35; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L37; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L38; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L42; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L43; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L24; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L25; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L30; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L31

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session112StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`

### Session112SourceAlgebra

[groupimp/src/main/java/mathematics/jordan/Session112SourceAlgebra.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session112SourceAlgebra.java#L1-L111)

SHA256: `5431c6da410a35bda4d892a683e845793a7875962c08ab2dc150eeb500519138`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Endomorphism contracts on the source flag, NOT a postulated SM algebra. The natural quaternion SUBALGEBRA is independent of the phase of a local determinant trivialization; a particular quaternionic ANTILINEAR MAP is not.

Methods (signature lines): `public boolean valid(){return flag.valid();}` (L16); `public boolean valid(){return parents.valid();}public List<RationalComplex[][]> basis(){return Session107Operator.copy(basis);}public List<RationalComplex[][]> centre(){return Session107Operator.copy(` (L36); `public RationalComplex[][] left(RationalComplex[][] a,RationalComplex[][] x){return Qi.mul(a,x);}` (L38); `public RationalComplex[][] right(RationalComplex[][] x,RationalComplex[][] b){return Qi.mul(x,b);}` (L39); `public boolean valid(){return parent.valid();}` (L46); `public RationalComplex wedge(RationalComplex[] x,RationalComplex[] y){need(x!=null&&y!=null&&x.length==2&&y.length==2,"two actual E-coordinate vectors; output is det(E)-valued");for(RationalComplex z:` (L47); `public static DeterminantLine determinantLine(Session112SourceFlag.Flag f){need(f!=null&&f.valid(),"actual flag determinant-line parent");return new DeterminantLine(f);}` (L49); `public boolean valid(){return from.valid()&&to.valid();}` (L53); `public boolean valid(){return parents.valid();}public RationalComplex[][] map(){return Qi.copy(map);}public RationalComplex[][] inverse(){return Qi.copy(inverse);}public List<mathematics.linear.Ration` (L73); `public RationalComplex[][] apply(RationalComplex[][] x){Session107TensorLaws.shape(x,5,5);return Qi.mul(map,Qi.mul(x,inverse));}` (L74); `public RationalComplex[][] pieceMap(Piece p){return part(map,p);}` (L75); `public LineValue transfer(LineValue x){need(x!=null&&x.parent==sourceTensors,"actual source determinant/conjugate line parent");RationalComplex d=Session88Clifford.det(pieceMap(x.piece));return new Li` (L76); `public static Arrow arrow(ArrowRequest q){need(q!=null&&q.valid(),"actual algebra arrow request");return new Arrow(q);}` (L78); `public static RationalComplex[][] compose(Arrow first,Arrow second){need(first!=null&&second!=null&&first.valid()&&second.valid()&&first.parents.to==second.parents.from,"actual shared algebra arrow mi` (L80); `public static RationalComplex[][] exterior(RationalComplex[][] u,int k){need(u!=null&&u.length>0&&u.length<=5,"source E/N/volume exterior map");Session107TensorLaws.shape(u,u.length,u.length);List<Int` (L86); `public RationalComplex coefficient(){return value;}` (L90); `public boolean valid(){return parent.valid();}public RationalComplex[][] metric(Piece p){return part(metric,p);}` (L97); `public RationalComplex[][] pairing(Piece p,int k){int r=rank(p);List<Integer> a=masks(r,k),b=masks(r,r-k);RationalComplex[][] out=Qi.zero(a.size(),b.size());for(int i=0;i<a.size();i++)for(int j=0;j<b.` (L98); `public LineValue wedge(Piece p,int k,RationalComplex[] x,RationalComplex[] y){RationalComplex[][] b=pairing(p,k);need(x!=null&&y!=null&&x.length==b.length&&y.length==b[0].length,"actual complementary ` (L99); `public LineValue conjugate(LineValue x){need(x!=null&&x.parent==this,"actual determinant line before conjugation");return new LineValue(this,x.piece,!x.conjugated,x.value.conjugate());}` (L100); `public LineValue volume(LineValue e,LineValue n){need(e!=null&&n!=null&&e.parent==this&&n.parent==this&&e.piece==Piece.E&&n.piece==Piece.N&&e.conjugated==n.conjugated,"same actual det(E),det(N) or con` (L101); `public static synchronized LineTensors lines(Session112SourceFlag.Flag f){need(f!=null&&f.valid(),"actual source flag for line tensors");return LINES.computeIfAbsent(f,LineTensors::new);}` (L104); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual source endomorphism request");return new Result(q);}` (L105); `public static RationalComplex[][] determinantTransform(RationalComplex[][] u){Session107TensorLaws.shape(u,2,2);RationalComplex d=Session88Clifford.det(u);need(!Qi.isZero(d),"invertible actual determi` (L107); `public static RationalComplex[][] exteriorDifferentialUnitDefect(){return Qi.scale(Qi.identity(10),Qi.of(2,0));}` (L110)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L10; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L15; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L22; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L36; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L39; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L41; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L22; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L29

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session112StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113ContinuationTest.java`

### Session112SourceFlag

[groupimp/src/main/java/mathematics/jordan/Session112SourceFlag.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session112SourceFlag.java#L1-L109)

SHA256: `bba1dea16fa8b35acf31142e97ef1b147cd2803f76b1a8092e4ba33f93452309`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Target-free source geometry. This constructor has NO Dirac/algebra input. Every coordinate is in the EXISTING native Clifford vector carrier.

Methods (signature lines): `public boolean valid(){return edge.valid();}` (L18); `public static RationalComplex[][] compactCoordinateMap(){RationalComplex[][] r=Qi.zero(10,10);for(int j=0;j<5;j++){r[j][2*j]=r[j+5][2*j]=Qi.ONE;r[j][2*j+1]=Qi.I;r[j+5][2*j+1]=Qi.I.negate();}return r;}` (L25); `public boolean valid(){return parents.valid();}` (L57); `public RationalComplex[] first(){return p.clone();}public RationalComplex[] originalSecond(){return q.clone();}public RationalComplex[] orthogonalSecond(){return orth.clone();}` (L58); `public RationalComplex[][] firstAnnihilator(){return Qi.copy(l);}public RationalComplex[][] intersection(){return Qi.copy(n);}public RationalComplex[][] complement(){return Qi.copy(e);}public Rational` (L59); `public boolean valid(){return parent.valid();}` (L77); `public RationalComplex[] first(){return parent.orthogonalSecond();}public RationalComplex[] second(){return parent.first();}` (L78); `public RationalComplex[][] annihilator(){return Qi.copy(annihilator);}public RationalComplex[][] complement(){return Qi.copy(complement);}` (L79); `public RationalComplex[][] grading(){return Qi.copy(grading);}public RationalComplex[][] complexStructure(){return Qi.copy(complex);}` (L80); `public static Reversal reverseOrthogonal(Flag f){need(f!=null&&f.valid(),"actual source flag for orthogonal reversal");return new Reversal(f);}` (L83); `public static Flag construct(Request r){need(r!=null&&r.valid(),"actual source flag request");Session89Local.LocalAction a=r.edge;Session85Complex.Cx cx=Session88Clifford.cx(a.complex);RationalComplex` (L84); `public static Flag representative(Flag f,RationalComplex a,RationalComplex b,RationalComplex c){need(f!=null&&f.valid()&&a!=null&&b!=null&&c!=null&&!Qi.isZero(a)&&!Qi.isZero(b),"nonzero permitted penc` (L86); `public boolean valid(){return flag.valid()&&equipped.valid();}` (L90); `public boolean valid(){return parents.valid();}public RationalMatrix coordinates(){return sourceToEquipped;}` (L100); `public static Comparison compare(ComparisonRequest r){need(r!=null&&r.valid(),"actual source/equipped comparison");return new Comparison(r);}` (L102); `public boolean valid(){return previous.valid()&&arrow.valid();}` (L106); `public static Flag transport(ArrowRequest r){need(r!=null&&r.valid(),"actual source flag arrow request");RationalComplex[][] s=r.arrow.incomingSpin();Flag out=new Flag(r.previous.parents,r.previous,r.` (L108)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L9; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L20; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L40; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L9; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L10; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L11; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L16; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L17; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L18; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L19; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L20; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L26; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L27; `groupimp/src/main/java/algebra/concrete/CCDRSession112Operations.java` L28

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session116AdjointTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session112StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`

### Session113Action

[groupimp/src/main/java/mathematics/jordan/Session113Action.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session113Action.java#L1-L59)

SHA256: `bfbbc8a6ba5dab3e969667c76cbdcb9257b51d70478ae43c7623ccf7f388623c`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Local polynomial operator-form classification on the equipped v6 fields. Analytic proof and equivalence conventions: docs/audit/session113/PROOFS.md. No source functional, manifold, source family selector or continuum heat coefficient is constructed by listing the symmetry-allowed operators.

Methods (signature lines): `public boolean valid(){return fields.valid()&&weyl.valid();}` (L19); `public boolean valid(){return parents.valid();}` (L40); `public static Form classify(Request q){need(q!=null&&q.valid(),"actual equipped local-action request");return new Form(q);}` (L42); `public boolean valid(){return sourcePlane.valid()&&reversal.valid()&&channel.valid()&&action.valid();}` (L49); `public boolean valid(){return parents.valid();}` (L56); `public static Slice compose(SliceRequest q){need(q!=null&&q.valid(),"actual simultaneous finite compatibility slice");return new Slice(q);}` (L58)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L17; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L18; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L28; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L29; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L30; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L31; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L45; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L46

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session115CoupledTransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`

### Session113Lorentz

[groupimp/src/main/java/mathematics/jordan/Session113Lorentz.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session113Lorentz.java#L1-L45)

SHA256: `fd2ed8fe81d40a4bf3af0ddceeb77c4946fe340f9b4275849c2d5ff7bb99c304`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Lorentzian dictionary/conditional associated fields, NOT a source-to-spacetime functor. No Wick rotation, Euclidean anomaly identification or manifold recognition is asserted. All internal/family factors remain factored.

Methods (signature lines): `public boolean valid(){return lift.valid();}` (L21); `public boolean valid(){return parents.valid();}public List<RationalComplex[][]> gamma(){return Session107Operator.copy(gamma);}public RationalComplex[][] gamma5(){return Qi.copy(five);}public Rational` (L40); `public RationalComplex[][] spinLift(RationalComplex[][] g){Session107TensorLaws.shape(g,2,2);need(Session88Clifford.det(g).equals(Qi.ONE),"actual SL2(C) lift, not SO matrix or internal16");RationalCom` (L42); `public static Weyl construct(Request q){need(q!=null&&q.valid(),"actual conditional Lorentzian request");return new Weyl(q);}` (L44)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L16; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L26; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L27; `groupimp/src/main/java/algebra/concrete/CCDRSession113Operations.java` L44

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117FoldDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116AdjointTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session113StructuralTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118GeneratedSourceTest.java`

### Session114CoefficientSymmetry

[groupimp/src/main/java/mathematics/jordan/Session114CoefficientSymmetry.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session114CoefficientSymmetry.java#L1-L27)

SHA256: `e2ba1a15e20fad4d7a913cc32d0195817a22cf7b6f7e58e84f0f3fadd58b9abf`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Exact coefficient isotropy on supplied family C3 with standard positive metric. Frame/global-spurion covariance, NOT gauged-family selection.

Methods (signature lines): `public boolean valid(){return parent.valid();}` (L13); `public boolean valid(){return parents.valid();}public RationalComplex[][] coefficient(){return Qi.copy(y);}public RationalMatrix equations(){return equations;}public RationalMatrix kernel(){return ker` (L23); `public boolean preserves(RationalComplex[][] u){Session107TensorLaws.shape(u,3,3);return Qi.equal(Qi.mul(Qi.adjoint(u),u),Qi.identity(3))&&Qi.equal(Qi.mul(Qi.transpose(u),Qi.mul(y,u)),y);}` (L24); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual supplied-family coefficient symmetry request");return new Result(q);}` (L26)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L15; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L16; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L32; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L33; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L48

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`

### Session114ExactField

[groupimp/src/main/java/mathematics/jordan/Session114ExactField.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session114ExactField.java#L1-L47)

SHA256: `e06ef8cd5cb06f21116f2742cc083414d66e2086dfbcbf12acd9480e25789465`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Parent-stamped adapter to the EXISTING Session94 multiquadratic engine. No replacement arithmetic/field engine. Canonical positive roots unless an explicit, checked signed embedding is supplied. Domain bounded to64 Qi coefficients.

Methods (signature lines): `public List<Rational> radicands(){return radicands;}public List<BigInteger> generators(){return Collections.unmodifiableList(Arrays.asList(engine.p.clone()));}` (L18); `public Scalar scalar(RationalComplex[] c){need(c!=null&&c.length==dimension,"exact coefficient vector length for this actual field");for(RationalComplex z:c)need(z!=null&&z.real!=null&&z.imaginary!=nu` (L19); `public Scalar rational(RationalComplex q){need(q!=null&&q.real!=null&&q.imaginary!=null,"well-formed base coefficient");return scalar(engine.of(q));}` (L20); `public Scalar root(Rational r){need(r!=null&&r.signum()>0,"positive radicand in this field");return scalar(engine.sqrt(r));}` (L21); `public Scalar add(Scalar a,Scalar b){own(a);own(b);return scalar(engine.add(a.c,b.c));}public Scalar multiply(Scalar a,Scalar b){own(a);own(b);return scalar(engine.mul(a.c,b.c));}` (L23); `public Scalar inverse(Scalar a){own(a);return scalar(engine.inv(a.c));}public Scalar conjugate(Scalar a){own(a);return scalar(engine.conj(a.c));}` (L24); `public boolean equal(Scalar a,Scalar b){own(a);own(b);return engine.eq(a.c,b.c);}` (L25); `private Scalar(Field f,RationalComplex[] a){parent=f;c=a.clone();}public RationalComplex[] coefficients(){return c.clone();}` (L29); `public boolean valid(){return context.valid()&&source!=null&&target!=null;}` (L36); `public boolean valid(){return parents.valid();}public List<Scalar> basisImages(){return monomials;}` (L43); `public Scalar apply(Scalar x){parents.source.own(x);Field t=parents.target;Scalar y=t.rational(Qi.ZERO);for(int i=0;i<monomials.size();i++)y=t.add(y,t.multiply(t.rational(x.c[i]),monomials.get(i)));re` (L44); `public static Embedding construct(Request q){need(q!=null&&q.valid(),"checked exact-field embedding request");return new Embedding(q);}` (L46)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L24; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L40; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L41; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L45

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session115CoupledTransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`

### Session114FactorizationFibres

[groupimp/src/main/java/mathematics/jordan/Session114FactorizationFibres.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session114FactorizationFibres.java#L1-L52)

SHA256: `3b8dd7a20e9b91a70ac59ca42da862b70399a003c3fa06a4c475c3ecb1e9da79`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Complete rank-stratum/irreducible-component classification of the LABELLED real factorization fibre XY^t=T. Individual columns need not be admitted. Missing labelled columns in the sparse point representation are exactly zero.

Methods (signature lines): `public boolean valid(){return geometry.valid();} public RationalMatrix target(){return target;}` (L16); `public Map<Integer,RationalVector> x(){return x;}public Map<Integer,RationalVector> y(){return y;}` (L26); `public RationalMatrix product(){Rational[][] t=Session106Geometry.zeros(10,12);for(Map.Entry<Integer,RationalVector> e:x.entrySet()){RationalVector b=y.get(e.getKey());if(b!=null)for(int i=0;i<10;i++)` (L27); `public boolean valid(){return parents.valid();}` (L38); `public boolean feasible(int a,int b){return a>=targetRank&&b>=targetRank&&a<=10&&b<=12&&a<=parents.copies&&b<=parents.copies&&(long)a+b<=(long)parents.copies+targetRank;}` (L39); `public Stratum stratum(int a,int b){need(feasible(a,b),"feasible ranks r<=a,b; a+b<=m+r and ambient bounds");return new Stratum(a,b,targetRank,parents.copies);}` (L40); `public Point point(Map<Integer,RationalVector> x,Map<Integer,RationalVector> y){return new Point(this,x,y);}` (L41); `public Point representative(int a,int b){stratum(a,b);Map<Integer,RationalVector> x=new TreeMap<>(),y=new TreeMap<>();for(int i=0;i<targetRank;i++){x.put(i,leftFrame.column(i));y.put(i,rightFrame.colu` (L44); `public long schemeTangentDimension(Point p){need(p!=null&&p.parent==this,"same actual factorization-fibre parent");return 22L*parents.copies-10L*p.yRank-12L*p.xRank+(long)p.xRank*p.yRank;}` (L47); `public long reducedLocalDimension(Point p){need(p!=null&&p.parent==this,"same actual factorization-fibre parent");long dim=-1;for(Stratum c:components)if(inComponent(p,c))dim=Math.max(dim,c.dimension)` (L48); `public boolean inComponent(Point p,Stratum c){need(p!=null&&p.parent==this&&components.contains(c),"same actual factorization-fibre/component parents");return p.xRank<=c.xRank&&p.yRank<=c.yRank;}` (L49); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual labelled-fibre request");return new Result(q);}` (L51)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L19; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L20; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L36; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L37; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L43

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`

### Session114FlavourSymmetry

[groupimp/src/main/java/mathematics/jordan/Session114FlavourSymmetry.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session114FlavourSymmetry.java#L1-L34)

SHA256: `9a759b5452c8c872d8cdd2d592c912a649cd35ce3fa581ae9f369849eff90002`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Six family frames, four Yukawas, optional Majorana, and ALL positive semidefinite kinetic strata, including zero. Singular kinetic isometries need not be compact/unitary. Supplied spurions, NOT a source coupling image.

Methods (signature lines): `public boolean valid(){return parent.valid();}public List<RationalComplex[][]> kinetic(){return Session107Operator.copy(kinetic);}public List<RationalComplex[][]> yukawa(){return Session107Operator.co` (L17); `public boolean valid(){return parents.valid();}public RationalMatrix equations(){return equations;}public List<RationalVector> directions(){return kernel;}public List<RationalComplex[][]> ambientLieBa` (L27); `public List<RationalComplex[][]> generator(RationalVector c){need(c!=null&&c.dimension()==108,"six factored complex3 by3 Lie blocks");List<RationalComplex[][]> out=new ArrayList<>();for(int f=0;f<6;f+` (L28); `public boolean preserves(List<RationalComplex[][]> us){need(us!=null&&us.size()==6,"six actual family frame maps");for(int f=0;f<6;f++){RationalComplex[][] u=us.get(f);Session107TensorLaws.shape(u,3,3` (L31); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual simultaneous flavour-spurion request");return new Result(q);}` (L33)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L22; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L38; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L39; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L44

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`

### Session114MixedChannels

[groupimp/src/main/java/mathematics/jordan/Session114MixedChannels.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session114MixedChannels.java#L1-L41)

SHA256: `ae2c6be9a949535f4c63ac06a62a302838a63921c6da75828fe2c133276de19c`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> New graded-kernel decomposition on the existing diagnostic full282 domain. Elimination has at most62 variables and512 scalar rows, not a new solver or dense96-dimensional family representation. No physical-channel inference.

Methods (signature lines): `public RationalMatrix equations(){return complementEquations;}public List<RationalVector> directions(){return directions;}` (L18); `public List<RationalComplex[][]> basis(){return Session107Operator.copy(basis);}public List<RationalVector> mixedRepresentatives(){return mixed;}` (L29); `public RationalComplex[][] coefficient(RationalVector c){need(c!=null&&c.dimension()==dimension,"actual factored admitted-kernel coordinates");return Session111SourceInteraction.linear(basis,c);}` (L30); `public RationalComplex[][] project(RationalComplex[][] b,int degree){need(degree==1||degree==3||degree==5,"existing chiral Clifford degrees only");RationalComplex[] c=parent.parent.parents.tensors.coe` (L31); `public List<RationalComplex[][]> familyBlocks(RationalComplex[][] b){Session107TensorLaws.shape(b,16,16);List<RationalComplex[][]> ss=new ArrayList<>();for(int t=0;t<9;t++)ss.add(Qi.zero(16,16));ss.se` (L32); `public boolean valid(){return parent.valid();}` (L38); `public static Result construct(Session112Channels.Admission p){need(p!=null&&p.valid(),"actual complete diagnostic tensor/admission parent");return new Result(p);}` (L40)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L18; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L35; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L42

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`

### Session114SourcePairStandardModel

[groupimp/src/main/java/mathematics/jordan/Session114SourcePairStandardModel.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session114SourcePairStandardModel.java#L1-L106)

SHA256: `c996fc5bc719a4b66a71c4dfb262884a2665b1a0c1a138fbb925be5f24040800`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> SP1 composition of the accepted pair-only lemma, NOT a stabilizer solver. The pair core has no frozen algebra, interaction, family or external-D5 input. Proof: docs/audit/session114/PROOFS.md sections 1--4.

Methods (signature lines): `public boolean valid(){return source.valid()&&flag.valid()&&(previous==null||previous.valid()&&flag.previous==previous.parents.flag);}` (L27); `public RationalComplex[][] inclusion(){return Qi.copy(inclusion);}public RationalComplex[][] projection(){return Qi.copy(projection);}` (L40); `public boolean valid(){return parents.valid();}` (L71); `public RationalComplex[][] fock(){return Qi.copy(fock);}public RationalComplex[][] inverse(){return Qi.copy(inverse);}public RationalComplex[][] nativeFock(){return Qi.copy(nativeFock);}` (L72); `public RationalComplex[][] creatorFrame(){return Qi.copy(creatorFrame);}public RationalComplex[][] annihilatorFrame(){return Qi.copy(annihilatorFrame);}` (L73); `public RationalMatrix plane(){return plane;}public RationalMatrix complexStructure(){return complexStructure;}public RationalMatrix centralVector(){return centralVector;}public RationalComplex[][] cen` (L74); `public RationalComplex[][] exteriorAction(RationalComplex[][] a,RationalComplex[][] b){Session107TensorLaws.shape(a,2,2);Session107TensorLaws.shape(b,3,3);need(Qi.rank(a)==2&&Qi.rank(b)==3,"invertible` (L77); `public static PairCore pair(PairInput q){need(q!=null&&q.valid(),"actual pair-only inputs");return new PairCore(q);}` (L81); `public boolean valid(){return core.valid()&&comparison.valid();}` (L85); `public boolean valid(){return parents.valid();}public RationalComplex[][] equippedToPair(){return Qi.copy(equippedToPair);}` (L102); `public boolean transfersSingleDoublet(){return pureVectorAndComplexStructureMatched&&interaction.audit.universalSingleDoublet;}` (L103); `public static Certificate compose(TailInput q){need(q!=null&&q.valid(),"actual-parent SP1 equipped-tail input");return new Certificate(q);}` (L105)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L9; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L10; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L11; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L26; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L27; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L28; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L29; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L49; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L50

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117FoldDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116AdjointTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118GeneratedSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`

### Session114SourceSections

[groupimp/src/main/java/mathematics/jordan/Session114SourceSections.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session114SourceSections.java#L1-L30)

SHA256: `d795db47d0f5bcbe6bad63c47214d01ecd776aa9e7c4d3e66c8b1deb2e0c60b7`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual raw cochain/exterior splitting. No new physical predicate or rank selector.

Methods (signature lines): `public boolean valid(){return source.valid()&&pair.valid();}` (L16); `public boolean valid(){return parents.valid();}` (L22); `public List<List<RationalComplex[]>> split(List<RationalComplex[]> section){parents.source.coordinates(section);List<List<RationalComplex[]>> out=new ArrayList<>();for(Session114SourcePairStandardMode` (L24); `public List<RationalComplex[]> reconstruct(List<List<RationalComplex[]>> sectors){need(sectors!=null&&sectors.size()==parents.pair.branches.size(),"all actual exterior sectors");List<RationalComplex[]` (L25); `public List<List<RationalComplex[]>> pullback(Session109SourceMultiplicity.Restriction r,Result target,List<List<RationalComplex[]>> sections){need(r!=null&&r.valid()&&target!=null&&target.valid()&&r.` (L27); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual raw cochain/exterior request");return new Result(q);}` (L29)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L30; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L31; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L47

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117FoldDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118GeneratedSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`

### Session114VectorSumGeometry

[groupimp/src/main/java/mathematics/jordan/Session114VectorSumGeometry.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session114VectorSumGeometry.java#L1-L41)

SHA256: `02f2c15c3965d3cda7ea5b0de32004a78a9490787c7d1a894ba42a105e065845`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> A NEW six-row complex-corner rank witness resolves the supplied vector-sum intersection at its actual matched lift. No generic polynomial solver and no assumption that a real residual kernel is complex-linear.

Methods (signature lines): `public boolean valid(){return parent.valid();}public RationalComplex[][] witness(){return Qi.copy(witness);}public RationalMatrix planeBasis(){return h;}public RationalMatrix quotient(){return q;}` (L32); `public int[][] selectedEntries(){int[][] out=new int[WITNESS.length][];for(int i=0;i<out.length;i++)out[i]=WITNESS[i].clone();return out;}` (L33); `public Stratum stratum(int suppliedCopies){return new Stratum(suppliedCopies);}` (L34); `public boolean admittedFactor(RationalMatrix t){need(t!=null&&t.rows()==10&&t.columns()==12,"actual real10 by real12 vector-sum factor");return q.multiply(t).isZero();}` (L35); `public RationalMatrix reducedCoordinates(RationalMatrix t){need(admittedFactor(t),"factor in the proved admitted vector-sum image");return leftInverse.multiply(t);}` (L36); `public RationalMatrix factor(RationalMatrix z){need(z!=null&&z.rows()==4&&z.columns()==12,"actual admitted-plane real coordinates");return h.multiply(z);}` (L37); `public boolean contains(Session112Channels.SumResult s){need(s!=null&&s.valid()&&s.parents.parent==parent,"same actual supplied vector-sum admission parent");boolean v=admittedFactor(s.factor());need(` (L38); `public static Result construct(Session112Channels.Admission p){need(p!=null&&p.valid(),"actual complete diagnostic parent; conclusion restricted to its supplied vector subdomain");return new Result(p)` (L40)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L17; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L34; `groupimp/src/main/java/algebra/concrete/CCDRSession114Operations.java` L46

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session114SourcePairTest.java`

### Session115EquippedPairTail

[groupimp/src/main/java/mathematics/jordan/Session115EquippedPairTail.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session115EquippedPairTail.java#L1-L102)

SHA256: `e486cd8da90c73713d64a9d6276047a5b7a8e893428a4ed71530525eba6879c9`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> SAME-object equipped pair/polarization/operator transport. Uses the existing actual Frame, never a new lift. No physical family, channel or Weyl selector. Proof: docs/audit/session115/CONTINUATION_PROOFS.md, TAIL115C.

Methods (signature lines): `public boolean valid(){return root.valid()&&vectorGeometry.valid()&&pairArrow.valid()&&(previous==null||previous.valid());}` (L27); `public boolean valid(){return parents.valid()&&frame.valid()&&targetPair.valid();}` (L73); `public RationalComplex[][] projection(){return Qi.copy(projection);}public RationalComplex[][] inclusion(){return Qi.copy(inclusion);}` (L74); `public RationalComplex[][] partnerInclusion(){return Qi.copy(partnerInclusion);}public RationalComplex[][] partnerProjection(){return Qi.copy(partnerProjection);}` (L75); `public RationalMatrix admittedBasis(){return admittedBasis;}public RationalMatrix sourceQuotient(){return sourceQuotient;}` (L76); `public RationalComplex[][] hMap(){return Qi.copy(hMap);}public RationalComplex[][] coefficientMap(){return Qi.copy(coefficientMap);}` (L77); `public List<RationalComplex[][]> amplitudes(){return Session107Operator.copy(amplitudes);}public List<RationalComplex[][]> polarizations(){return Session107Operator.copy(polarizations);}` (L78); `public boolean admitsVector(RationalVector x){need(x!=null&&x.dimension()==10,"actual real ten-vector domain");return Session111SourceInteraction.zero(sourceQuotient.multiply(x));}` (L79); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual matched equipped pair-tail request");return new Result(q);}` (L81); `public boolean valid(){return parent.valid();}public RationalVector vector(){return vector;}public RationalComplex[][] family(){return Qi.copy(family);}` (L85); `public boolean valid(){return parents.valid();}public List<RationalComplex[][]> raw(){return Session107Operator.copy(raw);}` (L97); `public RationalComplex[][] scalarCoordinates(){return scalarCoordinates==null?null:Qi.copy(scalarCoordinates);}` (L99); `public static Point point(PointRequest q){need(q!=null&&q.valid(),"actual transported vector-channel point");return new Point(q);}` (L101)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L17; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L18; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L19; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L20; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L36; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L37; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L38; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L39; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L48; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L49

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session115CoupledTransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`

### Session115PairScalarExtension

[groupimp/src/main/java/mathematics/jordan/Session115PairScalarExtension.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session115PairScalarExtension.java#L1-L98)

SHA256: `12c46ada7018f8ae4fc3563442ad0b5d60e3114997a1b62133e43066a9185f83`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Concrete scalar extension of ACTUAL fixed pair/tail maps, not a context stamp. Arithmetic delegates exclusively to the existing Session94Field engine. Distinct canonical Clifford32 and equipped32 parents are never identified. Proof: CONTINUATION_PROOFS.md, EXT115C.

Methods (signature lines): `public List<Session114ExactField.Scalar> coordinates(){List<Session114ExactField.Scalar> out=new ArrayList<>();for(RationalComplex[] c:coefficients)out.add(parent.owner.field.scalar(c));return Collect` (L20); `public Module module(Kind k){need(k!=null,"named actual scalar-extended module");return modules[k.ordinal()];}` (L26); `public Vector vector(Kind k,List<Session114ExactField.Scalar> entries){Module m=module(k);need(entries!=null&&entries.size()==m.dimension,"actual module vector length");RationalComplex[][] c=new Ratio` (L27); `public Vector conjugate(Vector v){need(v!=null&&v.parent.owner==this,"same actual suite");Session94Field K=field.arithmetic();RationalComplex[][] out=new RationalComplex[v.coefficients.length][];for(i` (L35); `public boolean equal(Vector a,Vector b){need(a!=null&&b!=null&&a.parent.owner==this&&a.parent==b.parent,"same ACTUAL module equality domain");Session94Field K=field.arithmetic();for(int i=0;i<a.coeffi` (L36); `public boolean isRealVector(Vector v){own(v,Kind.CLIFFORD_VECTOR);return equal(v,conjugate(v));}` (L38); `public Vector realVectorPart(Vector v){own(v,Kind.CLIFFORD_VECTOR);return scale(field.rational(Qi.of(Rational.of(1,2))),add(v,conjugate(v)));}` (L39); `public Vector imaginaryVectorPart(Vector v){own(v,Kind.CLIFFORD_VECTOR);return scale(field.rational(new RationalComplex(Rational.ZERO,Rational.of(-1,2))),add(v,scale(field.rational(Qi.of(-1,0)),conjug` (L40); `public Vector add(Vector a,Vector b){need(a!=null&&b!=null&&a.parent.owner==this&&a.parent==b.parent,"same actual module addition domain");Session94Field K=field.arithmetic();RationalComplex[][] out=n` (L41); `public Vector scale(Session114ExactField.Scalar c,Vector v){need(c!=null&&c.parent==field&&v!=null&&v.parent.owner==this,"same actual scalar/module action domain");Session94Field K=field.arithmetic();` (L42); `public Vector fock(Vector v){return apply(tail.targetPair.fock(),v,Kind.ADAPTED_EVEN,Kind.NATIVE_EVEN);}` (L43); `public Vector inverseFock(Vector v){return apply(tail.targetPair.inverse(),v,Kind.NATIVE_EVEN,Kind.ADAPTED_EVEN);}` (L44); `public Vector include(Vector v){return apply(tail.inclusion(),v,Kind.ADAPTED_EVEN,Kind.EQUIPPED);}` (L45); `public Vector project(Vector v){return apply(tail.projection(),v,Kind.EQUIPPED,Kind.ADAPTED_EVEN);}` (L46); `public Vector partner(Vector v){return apply(tail.partnerInclusion(),v,Kind.ADAPTED_EVEN,Kind.EQUIPPED);}` (L49); `public Vector partnerProject(Vector v){return apply(tail.partnerProjection(),v,Kind.EQUIPPED,Kind.ADAPTED_EVEN);}` (L50); `public Vector toConjugate(Vector v){own(v,Kind.ADAPTED_EVEN);return apply(Qi.identity(16),conjugate(v),Kind.ADAPTED_EVEN,Kind.CONJUGATE_ADAPTED);}` (L51); `public Vector fromConjugate(Vector v){own(v,Kind.CONJUGATE_ADAPTED);return apply(Qi.identity(16),conjugate(v),Kind.CONJUGATE_ADAPTED,Kind.ADAPTED_EVEN);}` (L52); `public Vector partnerInclude(Vector v){return apply(tail.partnerInclusion(),v,Kind.CONJUGATE_ADAPTED,Kind.EQUIPPED);}` (L53); `public Vector partnerRetraction(Vector v){return apply(tail.partnerProjection(),v,Kind.EQUIPPED,Kind.CONJUGATE_ADAPTED);}` (L54); `public Vector realStructure(Vector v){own(v,Kind.EQUIPPED);return apply(tail.frame.realStructure(),conjugate(v),Kind.EQUIPPED,Kind.EQUIPPED);}` (L55); `public Vector grading(Vector v){return apply(tail.frame.grading(),v,Kind.EQUIPPED,Kind.EQUIPPED);}` (L56); `public Vector creator(Vector v){return apply(tail.targetPair.creatorFrame(),v,Kind.CREATOR,Kind.WITT_VECTOR);}` (L57); `public Vector compactCoordinates(Vector v){return apply(Session107Effective.inverse(Session112SourceFlag.compactCoordinateMap()),v,Kind.WITT_VECTOR,Kind.CLIFFORD_VECTOR);}` (L58); `public Vector includeSector(int k,Vector v){Kind kind=sector(k);return apply(tail.targetPair.branches.get(k).inclusion(),v,kind,Kind.NATIVE_EVEN);}` (L60); `public Vector projectSector(int k,Vector v){Kind kind=sector(k);return apply(tail.targetPair.branches.get(k).projection(),v,Kind.NATIVE_EVEN,kind);}` (L61); `public Vector clifford(Vector v,Vector spinor){own(v,Kind.CLIFFORD_VECTOR);own(spinor,Kind.CLIFFORD_SPINOR);Session94Field K=field.arithmetic();RationalComplex[][][] op=K.zeroM(32,32);for(int i=0;i<10` (L64); `public Session114ExactField.Scalar polarization(Vector v,Vector a,Vector b){own(v,Kind.CLIFFORD_VECTOR);own(a,Kind.ADAPTED_EVEN);own(b,Kind.ADAPTED_EVEN);Session94Field K=field.arithmetic();RationalCo` (L66); `public Session114ExactField.Scalar metric(Vector a,Vector b){own(a,Kind.EQUIPPED);own(b,Kind.EQUIPPED);Session94Field K=field.arithmetic();return field.scalar(K.mulM(K.adj(column(a)),K.mulM(K.lift(tai` (L67); `public Vector amplitude(Vector v,Vector spinor){own(v,Kind.CLIFFORD_VECTOR);own(spinor,Kind.EQUIPPED);Session94Field K=field.arithmetic();RationalComplex[][][] op=K.zeroM(32,32);List<RationalComplex[]` (L68); `public Vector realOperator(Vector v,Session114ExactField.Scalar y,Vector spinor){return add(scale(y,amplitude(v,spinor)),realStructure(scale(y,amplitude(v,realStructure(spinor)))));}` (L70); `public boolean valid(){return tail.valid()&&embedding.valid()&&(previous==null||previous.valid())&&(composedFirst==null||composedFirst.valid()&&composedSecond.valid());}` (L87); `public boolean valid(){return parents.valid();}` (L93); `public Vector transport(Vector v){need(v!=null&&v.parent.owner==source,"actual source scalar-extension suite/module identity");List<Session114ExactField.Scalar> out=new ArrayList<>();for(Session114Exa` (L95); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual pair-map scalar-extension request");return new Result(q);}` (L97)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L22; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L40; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L41; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L50

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session115CoupledTransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`

### Session115PairTransport

[groupimp/src/main/java/mathematics/jordan/Session115PairTransport.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session115PairTransport.java#L1-L114)

SHA256: `9e697823c877f8719bba527a49344ecdea477cebb15333e2116fc7aa17d8c1a0`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual SP1 comparison over existing preceding Frame/Spin arrows. Not a new Frame, physical gauging law, source selector or full-P7 functor. Universal proof: docs/audit/session115/PROOFS.md, PAIR115.

Methods (signature lines): `public boolean valid(){return previous.valid()&&sourceArrow.valid()&&previous.parents.flag.sourceArrow==sourceArrow.parents.previous;}` (L22); `public boolean valid(){return parents.valid()&&source.valid()&&target.valid();}` (L64); `public RationalComplex[][] spin(){return Qi.copy(spin);}public RationalComplex[][] inverseSpin(){return Qi.copy(inverseSpin);}` (L65); `public RationalMatrix vector(){return vector;}` (L66); `public RationalComplex[][] creatorCoordinates(){return Qi.copy(creatorCoordinates);}` (L67); `public RationalComplex[][] adaptedSpin(){return Qi.copy(adaptedSpin);}public RationalComplex[][] nativeSpin(){return Qi.copy(nativeSpin);}` (L68); `public List<RationalComplex[][]> sectors(){return Session107Operator.copy(sectors);}` (L69); `public List<RationalComplex[][]> inverseSectors(){return Session107Operator.copy(inverseSectors);}` (L70); `public RationalComplex[][] transportAction(RationalComplex[][] a,RationalComplex[][] b){` (L72); `public static Arrow construct(Request q){need(q!=null&&q.valid(),"actual parent-bound pair transport request");return new Arrow(q);}` (L81); `public boolean valid(){return first.valid()&&second.valid()&&first.target==second.source;}` (L85); `public boolean valid(){return parents.valid();}` (L108); `public RationalComplex[][] spin(){return Qi.copy(spin);}public RationalMatrix vector(){return vector;}` (L109); `public RationalComplex[][] creatorCoordinates(){return Qi.copy(creatorCoordinates);}public RationalComplex[][] adaptedSpin(){return Qi.copy(adaptedSpin);}` (L110); `public List<RationalComplex[][]> sectors(){return Session107Operator.copy(sectors);}` (L111); `public static Composition compose(CompositionRequest q){need(q!=null&&q.valid(),"actual composable pair comparisons");return new Composition(q);}` (L113)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L11; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L30; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L31; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L32; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L33; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L51; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L52

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session115CoupledTransportTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`

### Session115SemilinearTail

[groupimp/src/main/java/mathematics/jordan/Session115SemilinearTail.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session115SemilinearTail.java#L1-L76)

SHA256: `f401d67ff3f5c37f1d49685369434ef8ff27c95a5b49626110755b8191a6480b`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Coupled ACTUAL source/pair/Frame and scalar-field arrows. Not an invented physical source category or a fullP7 descent theorem. No new arithmetic engine. Proof: docs/audit/session115/COUPLED_TRANSPORT_PROOFS.md.

Methods (signature lines): `public boolean valid(){return source.tail.valid()&&target.tail.valid()&&embedding.valid()&&(fixedTail?source.tail==target.tail:target.tail.parents.previous==source.tail);}` (L20); `public boolean valid(){return parents.valid();}` (L45); `public RationalComplex[][] map(Kind k){need(k!=null,"named actual module");return Qi.copy(maps[k.ordinal()]);}` (L46); `public Session115PairScalarExtension.Vector apply(Session115PairScalarExtension.Vector v){need(v!=null&&v.parent.owner==parents.source,"same ACTUAL source suite/module identity");return parents.target` (L47); `public static Arrow construct(Request q){need(q!=null&&q.valid(),"actual coupled semilinear-tail request");return new Arrow(q);}` (L49); `public boolean valid(){if(embedding==null||!embedding.valid()||!source.tail.valid()||!target.tail.valid())return false;for(Arrow a:arrows)if(!a.valid())return false;return true;}` (L65); `public boolean valid(){return parents.valid();}public RationalComplex[][] map(Kind k){need(k!=null,"actual named path module");return Qi.copy(maps[k.ordinal()]);}` (L72); `public Session115PairScalarExtension.Vector apply(Session115PairScalarExtension.Vector v){need(v!=null&&v.parent.owner==source,"same ACTUAL path source module suite");return target.changeBaseAndApply(` (L73); `public static Path compose(PathRequest q){need(q!=null&&q.valid(),"actual coupled semilinear path request");return new Path(q);}` (L75)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L24; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L25; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L26; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L42; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L43; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L44; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L45; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L46; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L47

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session115CoupledTransportTest.java`

### Session115SourceSectionArrow

[groupimp/src/main/java/mathematics/jordan/Session115SourceSectionArrow.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session115SourceSectionArrow.java#L1-L46)

SHA256: `5c33a021c3f45436acd79ffd39a86595c10cba3d6c564996a4b0577c74824fc7`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Raw C0 pullback with a genuine, different pair at each endpoint. Reuses the actual vertex restriction and actual inverse Spin comparison. This is not a physical-state selector or a full-P7 arrow.

Methods (signature lines): `public boolean valid(){return pair.valid()&&restriction.valid()&&from.valid()&&to.valid();}` (L20); `public boolean valid(){return parents.valid();}` (L25); `public List<RationalComplex[]> pullback(List<RationalComplex[]> values){` (L26); `public List<List<RationalComplex[]>> pullbackSectors(List<List<RationalComplex[]>> values){` (L32); `public static Arrow construct(Request q){need(q!=null&&q.valid(),"actual raw section-arrow request");return new Arrow(q);}` (L45)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L15; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L16; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L34; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L35; `groupimp/src/main/java/algebra/concrete/CCDRSession115Operations.java` L53

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session115TransportTest.java`

### Session116Adjoint

[groupimp/src/main/java/mathematics/jordan/Session116Adjoint.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116Adjoint.java#L1-L115)

SHA256: `889b661bbce2f97aadb1f426db9d9d760753a16978136a499f9147ea09c655b9`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual S71 FTS parent; NEW A5/A2 maps, not another exceptional closure engine. Q(i) is the computational field, with extension to C understood. The choice O>=Q(e1), Cartan, bases and determinant sections is equipment. No source-to-fermion map, physical eligibility or common B is asserted.

Methods (signature lines): `public boolean valid(){return true;}` (L18); `public int dimension(){return actual.e7.dim();}` (L24); `public String realForm(){return "source E7(-25), real Albert FTS; complexification over Q(i)";}` (L25); `public Element element(RationalComplex[] c){need(c!=null&&c.length==dimension(),"actual E7 coordinates");Rational[] r=new Rational[c.length],s=new Rational[c.length];for(int i=0;i<c.length;i++){need(c` (L26); `public Element fromMatrix(RationalComplex[][] a){Session107TensorLaws.shape(a,56,56);RationalComplex[][] r=Qi.scale(Qi.add(a,Qi.conj(a)),Rational.of(1,2)),s=Qi.scale(Qi.sub(a,Qi.conj(a)),Qi.of(0,-1).d` (L27); `public RationalComplex[] coordinates(Element e){same(e);RationalComplex[][] a=e.a;RationalComplex[][] r=Qi.scale(Qi.add(a,Qi.conj(a)),Rational.of(1,2)),s=Qi.scale(Qi.sub(a,Qi.conj(a)),Qi.of(0,-1).divi` (L28); `public Element sum(List<Element> es,RationalComplex[] c){need(es!=null&&c!=null&&es.size()==c.length,"actual parent-bound linear combination");RationalComplex[][] out=Qi.zero(56,56);for(int i=0;i<c.le` (L29); `public Element bracket(Element x,Element y){same(x);same(y);return new Element(this,Qi.commutator(x.a,y.a));}` (L31); `public Element realConjugate(Element x){same(x);return new Element(this,Qi.conj(x.a));}` (L32); `public RationalComplex[][] matrix(){return Qi.copy(a);}` (L37); `public boolean valid(){return source.dimension()==133;}` (L82); `public Element sl6(RationalComplex[][] x){Session107TensorLaws.shape(x,6,6);need(Qi.isZero(Qi.trace(x)),"traceless defining sl6 matrix");RationalComplex[][] o=Qi.zero(56,56);for(int i=0;i<6;i++)for(in` (L83); `public Element sl3(RationalComplex[][] x){Session107TensorLaws.shape(x,3,3);need(Qi.isZero(Qi.trace(x)),"traceless generation sl3 matrix");RationalComplex[][] o=Qi.zero(56,56);for(int i=0;i<3;i++)for(` (L84); `public Element evaluate(int degree,int mask,int family){need((degree==2||degree==4)&&Integer.bitCount(mask)==degree&&mask<64&&mask>=0&&family>=0&&family<3,"actual exterior/generation weight line");ret` (L85); `public RationalComplex[][] sl6Coordinates(Element e){source.same(e);return simpleCoordinates(e.a,a5,6,k5);}` (L86); `public RationalComplex[][] sl3Coordinates(Element e){source.same(e);return simpleCoordinates(e.a,a2,3,k2);}` (L87); `public RationalComplex coefficient(Element e,int degree,int mask,int f){source.same(e);need(f>=0&&f<3,"generation coordinate");if(degree==2){need(plus.containsKey(mask),"Lambda2 mask");return tr(e.a,m` (L90); `public Element reconstruct(Element e){source.same(e);RationalComplex[][] o=Qi.add(sl6(sl6Coordinates(e)).a,sl3(sl3Coordinates(e)).a);for(int d:new int[]{2,4})for(int mask:(d==2?plus:minus).keySet())fo` (L91); `public Element familyProject(Element e,int k){source.same(e);need(k>=0&&k<3,"Cartan-labelled family direction");RationalComplex[][] o=Qi.zero(56,56);for(int d:new int[]{2,4})for(int mask:(d==2?plus:mi` (L92); `public Element complementProject(Element e){source.same(e);RationalComplex[][] c=sl3Coordinates(e);for(int i=0;i<3;i++)for(int j=0;j<3;j++)if(i!=j)c[i][j]=Qi.ZERO;return new Element(source,Qi.add(sl6(` (L93); `public Element generationRoot(int i,int j){need(i>=0&&i<3&&j>=0&&j<3&&i!=j,"generation root, not colour A2");return sl3(unit(3,i,j));}` (L94); `public Element generationRootChange(int i,int j,RationalComplex t,Element x){source.same(x);RationalComplex[][] n=generationRoot(i,j).a;need(Qi.isZero(Qi.mul(n,n)),"actual faithful56 root nilpotency")` (L96); `public Element generationWeyl(int i,int j,Element x){return generationRootChange(i,j,Qi.ONE,generationRootChange(j,i,Qi.ONE.negate(),generationRootChange(i,j,Qi.ONE,x)));}` (L97); `public Multiplicity hom(RationalComplex[] c){need(c!=null&&c.length==3,"coordinates in the DERIVED three-dimensional Hom, not physical eligibility");return new Multiplicity(this,c);}` (L99); `public RationalComplex[][] definingRealInvolution(RationalComplex[][] x){Session107TensorLaws.shape(x,6,6);RationalComplex[][] h=Qi.zero(6,6);for(int i=0;i<3;i++){h[i][3+i]=Qi.I;h[3+i][i]=Qi.I.negate(` (L100); `public RationalComplex[][] generationRealInvolution(RationalComplex[][] x){Session107TensorLaws.shape(x,3,3);RationalComplex[][] h=Qi.mul(Qi.adjoint(triplet),triplet);return Qi.scale(Qi.mul(Session107` (L101); `public List<Integer> masks(int d){need(d==2||d==4,"degree2/4");return Collections.unmodifiableList(new ArrayList<>((d==2?plus:minus).keySet()));}` (L102); `public List<RationalComplex[][]> octonionDerivations(){return Session107Operator.copy(oct);}` (L103); `public RationalComplex[][] octonionTriplet(){return Qi.copy(triplet);}` (L104); `public RationalComplex[][] octonionDual(){return Qi.copy(dual);}` (L105); `public RationalComplex[] coordinates(){return c.clone();}` (L110); `public Element apply(RationalComplex[] exterior15){need(exterior15!=null&&exterior15.length==15,"Lambda2 W6 coordinates in actual mask order");RationalComplex[][] x=Qi.zero(56,56);int j=0;for(int mask` (L111); `public Multiplicity generationAction(RationalComplex[][] x){Session107TensorLaws.shape(x,3,3);need(Qi.isZero(Qi.trace(x)),"generation sl3 action");return parent.hom(Qi.apply(x,c));}` (L112); `public static Result construct(Request q){need(q!=null&&q.valid(),"S116 declared algebraic choice, no physical eligibility switch");return new Result(q);}` (L114)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L10; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L11; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L22; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L27; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L28; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L39; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L40; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L43; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L49

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116AdjointTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`

### Session116AdjointSpectral

[groupimp/src/main/java/mathematics/jordan/Session116AdjointSpectral.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116AdjointSpectral.java#L1-L42)

SHA256: `ed290674210a041264b7f91d72407520e71ab13310dfee5e3631695f0c44a6d9`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual ad(h) image/partial inverse on the SAME source E7. The generation Cartan and real trace-zero h are declared choices, NEVER physical eligibility. No Fock/pair/family-number input is required to define this operator.

Methods (signature lines): `public Rational[] eigenvalues(){return lambda.clone();}public boolean valid(){return adjoint.valid();}` (L14); `public boolean valid(){return parents.valid();}public Session116Adjoint.Element cartan(){return h;}public List<Rational> frequencySquares(){return squares;}public int[] algebraicFamilyRanks(){return r` (L24); `public Rational discriminant(){Rational z=Rational.ONE;for(int i=0;i<3;i++){z=z.multiply(l[i]).multiply(l[i]);for(int j=i+1;j<3;j++){Rational x=l[i].subtract(l[j]);z=z.multiply(x).multiply(x);}}return` (L25); `public Session116Adjoint.Element derivative(Session116Adjoint.Element x){return parents.adjoint.source.bracket(h,x);}` (L27); `public RationalComplex innerProduct(Session116Adjoint.Element x,Session116Adjoint.Element y){parents.adjoint.source.same(x);parents.adjoint.source.same(y);return Session116Adjoint.tr(Qi.adjoint(x.matr` (L30); `public Session116Adjoint.Element factoredDerivative(Session116Adjoint.Element x){return factored(x,0);}` (L31); `public Session116Adjoint.Element image(Session116Adjoint.Element x){return factored(x,1);}` (L32); `public Session116Adjoint.Element preimage(Session116Adjoint.Element x){return factored(x,2);}` (L33); `public Session116Adjoint.Element kernel(Session116Adjoint.Element x){parents.adjoint.source.same(x);return parents.adjoint.source.sum(Arrays.asList(x,image(x)),new RationalComplex[]{Qi.ONE,Qi.ONE.nega` (L34); `public Session116Adjoint.Element bracketZeroProjector(Session116Adjoint.Element x){parents.adjoint.source.same(x);Session116Adjoint.Element y=x;for(Rational s:squares)y=parents.adjoint.source.sum(Arra` (L37); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual adjoint spectral request");return new Result(q);}` (L41)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L22; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L39; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L40; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L49

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`

### Session116D7

[groupimp/src/main/java/mathematics/jordan/Session116D7.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116D7.java#L1-L50)

SHA256: `f83628e1b6b5a5d264fc9b25497541d30d5482172d9648da92d86cd5259b9d2a`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> SAME internal family, existing Clifford10 and Lorentz4 only; no dense64/128 representation, no D7-inside-E7 claim. Spin(11,3) is explicit EQUIPMENT.

Methods (signature lines): `public boolean valid(){return family.valid()&&spacetime.valid();}` (L14); `public RationalComplex[][] even(){return Qi.copy(even);}public RationalComplex[][] odd(){return Qi.copy(odd);}` (L21); `public boolean valid(){return parents.valid();}` (L30); `public Half vector(int chirality,RationalComplex[][] even,RationalComplex[][] odd){need(chirality==1||chirality==-1,"actual half-spin chirality");Session107TensorLaws.shape(even,16,2);Session107Tensor` (L31); `public Half clifford(int index,Half h){same(h);need(index>=0&&index<14,"fourteen factored Clifford generators");RationalComplex[][] e=Qi.zero(16,2),o=Qi.zero(16,2);if(index<10){RationalComplex[][] g=g` (L36); `public Half realConjugate(Half h){same(h);RationalComplex[][] e=Qi.zero(16,2),o=Qi.zero(16,2);int se=h.chirality==1?0:2,so=2-se;for(int i=0;i<16;i++)for(int j=0;j<16;j++)for(int a=0;a<2;a++)for(int b=` (L39); `public Half realPart(Half h){Half c=realConjugate(h);return addScale(h,c,Rational.of(1,2));}` (L40); `public Half internalBivector(int a,int b,Half h){need(a>=0&&a<10&&b>=0&&b<10&&a!=b,"internal bivector");return clifford(a,clifford(b,h));}` (L43); `public Half lorentz(RationalComplex[][] sl2,Half h){same(h);RationalComplex[][] g=parents.spacetime.spinLift(sl2);int se=h.chirality==1?0:2,so=2-se;RationalComplex[][] e=Qi.zero(16,2),o=Qi.zero(16,2);` (L44); `public List<RationalComplex[][]> internalClifford(){return Session107Operator.copy(g10);}` (L46); `public RationalComplex[][] internalReality(){return Qi.copy(c10);}public RationalComplex[][] lorentzReality(){return Qi.copy(c4);}` (L47); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual same-family conditional D7 input");return new Result(q);}` (L49)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L15; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L31; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L32; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L45

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116AdjointTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`

### Session116EquippedBridge

[groupimp/src/main/java/mathematics/jordan/Session116EquippedBridge.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116EquippedBridge.java#L1-L49)

SHA256: `a3fb2b3594a8564a2f82ef025df779d0353a1b17dd3ddc151afc807e10c07d6f`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Two explicit completions of the SAME actual even16 inclusion. Fock completion uses the metric/wedge conjugate module; source completion is the UNIQUE extension intertwining actual E7 conjugation with actual tail J. Equality of the two completions/Clifford structures is NOT assumed.

Methods (signature lines): `public boolean valid(){return real.valid()&&tail.valid()&&real.parents.family.parents.pair==tail.targetPair;}` (L15); `public boolean valid(){return parents.valid();}` (L26); `public RationalComplex[][] fockCompletion(){return Qi.copy(bf);}public RationalComplex[][] inverseFockCompletion(){return Qi.copy(bfi);}` (L27); `public RationalComplex[][] sourceCompletion(){return Qi.copy(br);}public RationalComplex[][] inverseSourceCompletion(){return Qi.copy(bri);}` (L28); `public RationalComplex[][] sourceOddConjugate(){return Qi.copy(roe);}` (L29); `public RationalComplex[][] pulledMetric(){return Qi.mul(Qi.adjoint(br),Qi.mul(parents.tail.frame.metric(),br));}` (L30); `public RationalComplex[][] pulledFockMetric(){return Qi.mul(Qi.adjoint(bf),Qi.mul(parents.tail.frame.metric(),bf));}` (L31); `public RationalComplex[][] pulledJ(){return Qi.mul(bri,Qi.mul(parents.tail.frame.realStructure(),Qi.conj(br)));}` (L32); `public RationalComplex[][] pulledGrading(){return Qi.mul(bri,Qi.mul(parents.tail.frame.grading(),br));}` (L33); `public RationalComplex[][] fockRealityDefect(){return Qi.sub(Qi.mul(bf,parents.real.sourceReality()),Qi.mul(parents.tail.frame.realStructure(),Qi.conj(bf)));}` (L34); `public RationalComplex[][] completionDifference(){return Qi.sub(br,bf);}` (L35); `public RationalComplex[] toEquipped(RationalComplex[] v){need(v!=null&&v.length==32,"actual exterior32 domain");return Qi.apply(br,v);}` (L36); `public RationalComplex[] fromEquipped(RationalComplex[] v){need(v!=null&&v.length==32,"actual equipped32 domain");return Qi.apply(bri,v);}` (L37); `public RationalComplex[][] canonicalCliffordToEquipped(){return Qi.mul(br,parents.real.parents.family.inverseCanonicalCliffordFock());}` (L38); `public RationalComplex[][] equippedGauge(RationalComplex[][] weak,RationalComplex[][] colour,Rational theta){RationalComplex[][] x=parents.real.creatorLie(weak,colour,theta);return Qi.mul(br,Qi.mul(pa` (L39); `public RationalComplex[][] sourceArrowTo(Result target){preceding(target);return Qi.mul(target.bri,Qi.mul(target.parents.tail.parents.pairArrow.parents.sourceArrow.incomingPhysical(),br));}` (L41); `public RationalComplex[][] fockArrowTo(Result target){preceding(target);return Qi.mul(target.bfi,Qi.mul(target.parents.tail.parents.pairArrow.parents.sourceArrow.incomingPhysical(),bf));}` (L42); `public RationalComplex[][] sourceArrowRealityDefect(Result target){RationalComplex[][] a=sourceArrowTo(target);return Qi.sub(Qi.mul(target.parents.real.sourceReality(),Qi.conj(a)),Qi.mul(a,parents.rea` (L44); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual parent-bound equipped bridge");return new Result(q);}` (L48)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L18; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L19; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L35; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L36; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L47

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`

### Session116FermionForms

[groupimp/src/main/java/mathematics/jordan/Session116FermionForms.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116FermionForms.java#L1-L62)

SHA256: `20eb7e0172c2da5741a76b4dba1ae77812123d6fc1459a46a3ad2c688b1fb324`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Conditional SAME-carrier four-dimensional currents and exact reality pullbacks. These are maps on existing supplied/equipped representations, not a physical fermion-domain/species/statistics law or a reconstructed source Dirac operator.

Methods (signature lines): `public boolean valid(){return spin.valid()&&bridge.valid()&&spin.parents.family==bridge.parents.real.parents.family;}` (L15); `public RationalComplex[][] equations(){return Qi.copy(equations);}public RationalComplex[][] kernel(){return Qi.copy(basis);}` (L27); `public boolean admits(RationalVector c){need(c!=null&&c.dimension()==20,"real20 coefficient domain, not a physical eligibility predicate");if(equations.length==0)return true;return Qi.isZero(Qi.apply(` (L28); `public boolean valid(){return parents.valid();}` (L43); `public RationalComplex[][] metric(){return Qi.copy(metric);}public RationalComplex[][] simultaneousEven(){return Qi.copy(intersectionEven);}public RationalComplex[][] simultaneousOdd(){return Qi.copy(` (L44); `public int simultaneousRealDimension(){return 2*(intersectionEven[0].length+intersectionOdd[0].length);}` (L45); `public List<RationalComplex[][]> sourceOperatorColumns(){return Session107Operator.copy(sourceOperators);}public List<RationalComplex[][]> fockOperatorColumns(){return Session107Operator.copy(fockOper` (L46); `public RationalComplex[][] sourceMetricRealityDefect(){return Qi.sub(Qi.mul(Qi.adjoint(source),Qi.mul(metric,source)),Qi.conj(metric));}` (L47); `public RationalComplex[][] conventionalMetricRealityDefect(){return Qi.sub(Qi.mul(Qi.adjoint(c10),Qi.mul(metric,c10)),Qi.conj(metric));}` (L48); `public RationalComplex[][] conventionalRealityDifference(){return Qi.sub(source,c10);}` (L49); `public RationalComplex[][] sourceOperator(RationalVector c){need(c!=null&&c.dimension()==20,"actual real20 coefficient vector");return Session111SourceInteraction.linear(sourceOperators,c);}` (L51); `public RationalComplex[][] sourceOperatorRealityDefect(RationalVector c){return defect(sourceOperator(c));}` (L52); `public Session116D7.Half sourceCharge(Session116D7.Half h){parents.spin.same(h);RationalComplex[][] he=h.even(),ho=h.odd(),e=Qi.zero(16,2),o=Qi.zero(16,2);List<Integer> odd=Session116Fock.oddMasks();i` (L54); `public RationalComplex current(int mu,Session116D7.Half a,Session116D7.Half b){parents.spin.same(a);parents.spin.same(b);need(mu>=0&&mu<4&&a.chirality==b.chirality,"same chiral4D current domain");List` (L56); `public Session116D7.Half operatorAction(RationalVector c,Session116D7.Half h){parents.spin.same(h);RationalComplex[][] m=sourceOperator(c),he=h.even(),ho=h.odd(),e=Qi.zero(16,2),o=Qi.zero(16,2);List<I` (L58); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual same-family forms request");return new Result(q);}` (L61)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L20; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L37; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L38; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L48

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`

### Session116Fock

[groupimp/src/main/java/mathematics/jordan/Session116Fock.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116Fock.java#L1-L43)

SHA256: `ea05fff6d53419c877f71029427ac04e9c41393363b672ba4b5be032af695a72`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Choice-relative A4/gauge/Fock comparison on an ACTUAL S114 pair. Line L and determinant sections are LOCAL equipment, never global defaults. The E7 source-real involution is not replaced by compact E7.

Methods (signature lines): `public boolean valid(){return adjoint.valid()&&pair.valid();}` (L15); `public boolean valid(){return parents.valid();}` (L25); `public RationalComplex[][] canonicalCliffordFock(){return Qi.copy(full);}public RationalComplex[][] inverseCanonicalCliffordFock(){return Qi.copy(inverse);}` (L26); `public RationalComplex[][] conjugateEvenToOdd(){return Qi.copy(partner);}public RationalComplex[][] oddToConjugateEven(){return Qi.copy(partnerInverse);}` (L27); `public RationalComplex[] project(Session116Adjoint.Element x,int family){Session116Adjoint.Result a=parents.adjoint;a.source.same(x);need(family>=0&&family<3,"Cartan-labelled family");RationalComplex[` (L29); `public Session116Adjoint.Element include(RationalComplex[] v,int family){need(v!=null&&v.length==32&&family>=0&&family<3,"local exterior32 and Cartan-labelled family");Session116Adjoint.Result a=paren` (L30); `public RationalComplex[][] a4Action(RationalComplex[][] x){Session107TensorLaws.shape(x,5,5);need(Qi.isZero(Qi.trace(x)),"sl5 generator");return exteriorLie(x);}` (L31); `public Session116Adjoint.Element a4(RationalComplex[][] x){Session107TensorLaws.shape(x,5,5);RationalComplex[][] z=Qi.zero(6,6);for(int i=0;i<5;i++)for(int j=0;j<5;j++)z[i][j]=x[i][j];return parents.a` (L32); `public RationalComplex[][] nativeEven(RationalComplex[][] x){RationalComplex[][] e=a4Action(x),b=Qi.zero(16,16);for(int i=0;i<16;i++)for(int j=0;j<16;j++)b[i][j]=e[Session84Base.EVEN[i]][Session84Base` (L34); `public RationalComplex[][] sourceRealityDefect(RationalComplex[][] x){RationalComplex[][] s=a4(x).matrix();return Qi.sub(s,Qi.conj(s));}` (L36); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual parent-bound Fock comparison");return new Result(q);}` (L42)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L29; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L30; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L44

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116AdjointTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`

### Session116RealGauge

[groupimp/src/main/java/mathematics/jordan/Session116RealGauge.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116RealGauge.java#L1-L64)

SHA256: `573ed34ecc0fef39393c5ed19d25f2d2d01e98da8262e6972b90554f71ecc1e5`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual source-real GSM inside the SAME su(3,3), not compact SU5. The e1/A5/Cartan/pair and local determinant sections remain choices. No adjoint-to-fermion or physical-eligibility map is asserted.

Methods (signature lines): `public boolean valid(){return family.valid();}` (L14); `public boolean valid(){return parents.valid();}` (L42); `public RationalComplex[][] chart(){return Qi.copy(s);}public RationalComplex[][] inverseChart(){return Qi.copy(si);}public RationalComplex[][] signature(){return Qi.copy(signature);}` (L43); `public RationalComplex[][] creatorNormalizer(){return Qi.copy(normalizer);}public RationalComplex[][] inverseCreatorNormalizer(){return Qi.copy(normalizerInverse);}` (L44); `public RationalComplex volume(){return volume;}public RationalComplex[][] exteriorChart(){return Qi.copy(t);}public RationalComplex[][] inverseExteriorChart(){return Qi.copy(ti);}public RationalComple` (L45); `public Session116Adjoint.Element include(RationalComplex[] v,int family){need(v!=null&&v.length==32,"actual exterior32 coordinates");return parents.family.include(Qi.apply(t,v),family);}` (L46); `public RationalComplex[] project(Session116Adjoint.Element x,int family){return Qi.apply(ti,parents.family.project(x,family));}` (L47); `public Session116Adjoint.Element complexA4(RationalComplex[][] x){Session107TensorLaws.shape(x,5,5);need(Qi.isZero(Qi.trace(x)),"traceless complex A4");RationalComplex[][] b=Qi.zero(6,6);for(int i=0;i` (L49); `public Session116Adjoint.Element lie(RationalComplex[][] weak,RationalComplex[][] colour,Rational theta){return complexA4(creatorLie(weak,colour,theta));}` (L50); `public RationalComplex[][] creatorLie(RationalComplex[][] weak,RationalComplex[][] colour,Rational theta){Session107TensorLaws.shape(weak,2,2);Session107TensorLaws.shape(colour,3,3);need(theta!=null&&` (L51); `public RationalComplex[][] group(RationalComplex[][] a,RationalComplex[][] b,RationalComplex z){Session107TensorLaws.shape(a,2,2);Session107TensorLaws.shape(b,3,3);need(z!=null&&z.multiply(z.conjugate` (L53); `public Session116Adjoint.Element groupAction(RationalComplex[][] weak,RationalComplex[][] colour,RationalComplex z,Session116Adjoint.Element x){Session116Adjoint.Result a=parents.family.parents.adjoin` (L55); `public Session116Adjoint.Element realFamily(RationalComplex[] even,int k){need(even!=null&&even.length==16,"complete even16 complex coordinates, no physical species assignment");RationalComplex[] v=Qi` (L57); `public RationalComplex[] realRetraction(Session116Adjoint.Element x,int k){Session116Adjoint.Result a=parents.family.parents.adjoint;a.source.same(x);need(Qi.equal(a.source.realConjugate(x).matrix(),x` (L58); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual source-real gauge request");return new Result(q);}` (L63)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L16; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L17; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L33; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L34; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L46

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session116ContinuationTest.java`

### Session116SourceClifford

[groupimp/src/main/java/mathematics/jordan/Session116SourceClifford.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116SourceClifford.java#L1-L67)

SHA256: `16c890288a8ab163baf7dca0a7deaf5e30711c76be3f4237e18d89e8325eb455`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Explicit change of Clifford comparison, NOT an identification of the two previously fixed real structures or a source-selected physical field theory. Only32 internal matrices and two16x2 spacetime branches are used.

Methods (signature lines): `public boolean valid(){return spin.valid()&&bridge.valid()&&spin.parents.family==bridge.parents.real.parents.family;}` (L16); `public List<Session116D7.Half> derivatives(){return new ArrayList<>(partial);}` (L21); `public RationalComplex[][] matrix(int mu){need(mu>=0&&mu<4,"potential component");return Qi.copy(matrices.get(mu));}` (L26); `public RationalComplex[][] weak(int mu){need(mu>=0&&mu<4,"potential component");return Qi.copy(weakComponents.get(mu));}` (L28); `public RationalComplex[][] colour(int mu){need(mu>=0&&mu<4,"potential component");return Qi.copy(colourComponents.get(mu));}` (L29); `public Rational theta(int mu){need(mu>=0&&mu<4,"potential component");return thetaComponents[mu];}` (L30); `public boolean valid(){return parents.valid();}public RationalComplex[][] comparison(){return Qi.copy(a);}public RationalComplex[][] inverseComparison(){return Qi.copy(ai);}public List<RationalComplex` (L41); `public List<RationalComplex[][]> equippedCliffordMetricDefects(){List<RationalComplex[][]> d=new ArrayList<>();for(RationalComplex[][] g:gamma)d.add(Qi.sub(Qi.mul(Qi.adjoint(g),equippedMetric),Qi.mul(` (L42); `public Session116D7.Half toConventional(Session116D7.Half h){return evenAction(a,h);}public Session116D7.Half fromConventional(Session116D7.Half h){return evenAction(ai,h);}` (L44); `public Session116D7.Half sourceCharge(Session116D7.Half h){return fromConventional(parents.spin.realConjugate(toConventional(h)));}` (L45); `public Session116D7.Half clifford(int index,Session116D7.Half h){return fromConventional(parents.spin.clifford(index,toConventional(h)));}` (L46); `public RationalComplex[][] gauge(RationalComplex[][] weak,RationalComplex[][] colour,Rational theta){Session116RealGauge.Result r=parents.bridge.parents.real;return parents.spin.parents.family.a4Actio` (L47); `public Session116D7.Half gaugeAction(RationalComplex[][] weak,RationalComplex[][] colour,Rational theta,Session116D7.Half h){return evenAction(gauge(weak,colour,theta),h);}` (L48); `public Jet jet(Session116D7.Half value,List<Session116D7.Half> partial){return new Jet(this,value,partial);}` (L49); `public Potential potential(List<RationalComplex[][]> weak,List<RationalComplex[][]> colour,Rational[] theta){return new Potential(this,weak,colour,theta);}` (L50); `public Session116D7.Half add(Session116D7.Half x,Session116D7.Half y){parents.spin.same(x);parents.spin.same(y);need(x.chirality==y.chirality,"same half for sum");return parents.spin.vector(x.chiralit` (L51); `public Session116D7.Half scale(Session116D7.Half x,RationalComplex z){parents.spin.same(x);need(z!=null,"nonnull scalar");return parents.spin.vector(x.chirality,Qi.scale(x.even(),z),Qi.scale(x.odd(),z` (L52); `public Session116D7.Half ordinaryGamma(int mu,Session116D7.Half x){need(mu>=0&&mu<4,"four ordinary spacetime generators");Session116D7.Half y=parents.spin.clifford(10+mu,x);return parents.spin.vector(` (L54); `public Session116D7.Half dirac(Jet j,Potential p,Rational[][] omega){need(j!=null&&j.parent==this&&p!=null&&p.parent==this,"IDENTICAL source-Clifford first-jet/potential parents");need(omega!=null&&om` (L58); `public RationalComplex kineticDensity(Session116D7.Half x,Session116D7.Half opposite){parents.spin.same(x);parents.spin.same(opposite);need(x.chirality==-opposite.chirality,"opposite-half first-order ` (L61); `public static Result construct(Request q){need(q!=null&&q.valid(),"same-parent source Clifford comparison request");return new Result(q);}` (L66)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L24; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L25; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L41; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L42; `groupimp/src/main/java/algebra/concrete/CCDRSession116Operations.java` L50

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session116SpectralCliffordTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`

### Session117CartanFamily

[groupimp/src/main/java/mathematics/jordan/Session117CartanFamily.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session117CartanFamily.java#L1-L44)

SHA256: `e8ca064cbd675a0f01316d2de4fde5e845f86e77fbae6375637b875b78c1a375`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Concrete SAME-E7 support comparison and actual torus/sector characters. No physical eligibility, source-selected Cartan or common family is assumed.

Methods (signature lines): `public boolean valid(){return real.valid()&&from.valid()&&to.valid()&&from.parents.adjoint==to.parents.adjoint&&from.parents.adjoint==real.parents.family.parents.adjoint&&Arrays.equals(support(from),s` (L18); `public boolean valid(){return parents.valid();}` (L27); `public int[] supportSignature(){return signature.clone();}` (L28); `public Session116Adjoint.Element imageTransport(Session116Adjoint.Element x){Session116Adjoint.Result a=parents.from.parents.adjoint;a.source.same(x);need(Qi.equal(parents.from.image(x).matrix(),x.mat` (L30); `public Session116Adjoint.Element kernelTransport(Session116Adjoint.Element x){Session116Adjoint.Result a=parents.from.parents.adjoint;a.source.same(x);need(Qi.isZero(parents.from.image(x).matrix()),"e` (L31); `public int[][] characters(int degree){need(degree==0||degree==2||degree==4,"neutral, ten or five-bar exterior degree");int[][] w={{1,0},{-1,1},{0,-1}},o=new int[3][2];for(int k=0;k<3;k++)for(int a=0;a` (L33); `public RationalComplex[][] intertwinerEquations(int fromDegree,int toDegree){int[][] f=characters(fromDegree),t=characters(toDegree);RationalComplex[][] e=Qi.zero(18,9);for(int a=0;a<2;a++)for(int i=0` (L35); `public List<RationalComplex[][]> intertwiners(int fromDegree,int toDegree){List<RationalComplex[][]> out=new ArrayList<>();for(RationalComplex[] v:Qi.kernel(intertwinerEquations(fromDegree,toDegree)))` (L36); `public Session116Adjoint.Element torusAction(RationalComplex[] input,Session116Adjoint.Element x){RationalComplex[] z=phases(input);Session116Adjoint.Result a=parents.from.parents.adjoint;a.source.sam` (L39); `public RationalComplex[][] evenAction(RationalComplex[] input,int family){RationalComplex[] z=phases(input);need(family>=0&&family<3,"actual Cartan-labelled family");RationalComplex[][] x=Qi.zero(16,1` (L41); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual matching-support Cartan comparison");return new Result(q);}` (L43)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L10; `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L11; `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L17; `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L18; `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L24

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`

### Session117FoldDescent

[groupimp/src/main/java/mathematics/jordan/Session117FoldDescent.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session117FoldDescent.java#L1-L89)

SHA256: `bd349a7850c5ea0fcb1bf7025a81193b7847fbe031778977b1b58ddb9ffde70c`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual canonical source-fold Fourier/domain maps. Neither physical matter admission nor native D_CDT nor a selected three-family quotient is claimed.

Methods (signature lines): `public boolean valid(){return source.valid()&&weyl.valid();}` (L20); `public RationalComplex[][][] coefficients(){return copy(coefficients);}` (L27); `public boolean valid(){return parents.valid();}` (L35); `public Rational frequency(int k){need(k>=0,"nonnegative Fourier harmonic");Rational a=parents.spinStructure==SpinStructure.PERIODIC?Rational.ZERO:Rational.of(1,2);return Rational.of(k).add(a).divide(p` (L36); `public RationalComplex[][] parity(){return Qi.copy(parity);}` (L37); `public RationalComplex[][] projector(int sign){need(sign==1||sign==-1,"actual parity eigenvalue +/-1");return Qi.scale(Qi.add(Qi.identity(8),Qi.scale(parity,Qi.of(sign,0))),Rational.of(1,2));}` (L38); `public RationalComplex[][] derivative(int k){Rational n=frequency(k);RationalComplex[][] d=Qi.zero(8,8);for(int i=0;i<4;i++){d[i][4+i]=new RationalComplex(n,Rational.ZERO);d[4+i][i]=d[i][4+i].negate()` (L39); `public RationalComplex[][] normalMatrix(int k){RationalComplex[][] d=derivative(k),g=Qi.zero(8,8);for(int b=0;b<2;b++)for(int i=0;i<4;i++)for(int j=0;j<4;j++)g[4*b+i][4*b+j]=g5[i][j].negate();return Q` (L40); `public RationalComplex[][] kernelEquations(int k){RationalComplex[][] n=normalMatrix(k),p=Qi.sub(parity,Qi.identity(8)),e=Qi.zero(frequency(k).signum()==0?20:16,8);for(int i=0;i<8;i++){e[i]=n[i].clone` (L42); `public RationalComplex[][] kernelInclusion(int k){return Qi.columns(Qi.kernel(kernelEquations(k)),8);}` (L43); `public RationalComplex[][] zeroInclusion(){return Qi.copy(zeroBasis);}` (L44); `public int zeroSpinDimension(){return zeroBasis[0].length;}` (L45); `public int zeroComplexDimension(){return zeroSpinDimension()*parents.source.dimension;}` (L46); `public int rawFamilyMultiplicity(){return parents.source.multiplicity;}` (L47); `public RationalComplex[][] bulkGamma(int a){need(a>=0&&a<5,"five Lorentzian bulk Clifford indices");return a==4?Qi.scale(g5,Qi.I):parents.weyl.gamma().get(a);}` (L48); `public RationalComplex[][] weylProjector(){return Qi.scale(Qi.add(Qi.identity(4),Qi.scale(g5,Qi.of(parents.orientation,0))),Rational.of(1,2));}` (L49); `public RationalComplex[][] chiralityDiracBilinear(){RationalComplex[][] q=weylProjector();return Qi.mul(Qi.adjoint(q),Qi.mul(parents.weyl.gamma().get(0),q));}` (L50); `public RationalComplex[][] chiralityChargeBilinear(){RationalComplex[][] q=weylProjector();return Qi.mul(Qi.transpose(q),Qi.mul(parents.weyl.chargeBilinear(),q));}` (L51); `public Mode mode(int k,RationalComplex[][][] c){frequency(k);need(c!=null&&c.length==8,"eight factored Fourier spin rows");for(RationalComplex[][] row:c)Session107TensorLaws.shape(row,16,parents.sourc` (L52); `public Mode parity(Mode x){return linear(x,parity);}` (L55); `public Mode project(Mode x,int sign){return linear(x,projector(sign));}` (L56); `public Mode normal(Mode x){own(x);return linear(x,normalMatrix(x.harmonic));}` (L57); `public Mode derivative(Mode x){own(x);return linear(x,derivative(x.harmonic));}` (L58); `public Mode massSquared(Mode x){own(x);return linear(x,Qi.scale(Qi.identity(8),frequency(x.harmonic).pow(2)));}` (L59); `public boolean isZero(Mode x){own(x);for(RationalComplex[][] row:x.coefficients)if(!Qi.isZero(row))return false;return true;}` (L60); `public boolean equal(Mode x,Mode y){own(x);own(y);if(x.harmonic!=y.harmonic)return false;for(int i=0;i<8;i++)if(!Qi.equal(x.coefficients[i],y.coefficients[i]))return false;return true;}` (L61); `public Mode includeZero(RationalComplex[][][] coordinates){need(coordinates!=null&&coordinates.length==zeroSpinDimension(),"actual computed normal-kernel coordinate domain, not desired family dimensio` (L63); `public RationalComplex[][][] extractZero(Mode x){own(x);need(x.harmonic==0&&isZero(normal(x))&&equal(project(x,1),x),"actual kept normal-zero mode required");RationalComplex[][][] out=new RationalComp` (L64); `public Mode spinAction(Mode x,RationalComplex[][] sl2){RationalComplex[][] s=parents.weyl.spinLift(sl2),a=Qi.zero(8,8);for(int k=0;k<2;k++)for(int i=0;i<4;i++)for(int j=0;j<4;j++)a[4*k+i][4*k+j]=s[i][` (L66); `public Mode internal(Mode x,RationalComplex[][] a){own(x);Session107TensorLaws.shape(a,16,16);RationalComplex[][][] c=new RationalComplex[8][][];for(int i=0;i<8;i++)c[i]=Qi.mul(a,x.coefficients[i]);re` (L68); `public Mode pullback(Session109SourceMultiplicity.Restriction r,Result target,Mode x){need(r!=null&&r.valid()&&target!=null&&r.parents.from==parents.source&&r.parents.to==target.parents.source&&parent` (L70); `public ChargeTensor polarization(Session110Polarization.Result p){need(p!=null&&p.valid()&&p.parent==parents.source.parent,"identical actual source-incidence/polarization parent");return new ChargeTen` (L71); `public List<List<List<RationalComplex[]>>> splitZero(Session114SourceSections.Result sectors,Mode x){need(sectors!=null&&sectors.valid()&&sectors.parents.source==parents.source,"identical actual cocha` (L72); `public RationalComplex[][] spinForm(){return Qi.copy(spin);}` (L80); `public RationalComplex[][] internalForm(RationalComplex[] dual){need(dual!=null&&dual.length==10,"actual native vector-dual coefficient domain, not a physical Higgs selector");RationalComplex[][] t=Qi` (L81); `public RationalComplex[][] oddForm(RationalComplex[] dual){RationalComplex[][] t=internalForm(dual),a=Qi.zero(16*spin.length,16*spin.length);for(int r=0;r<spin.length;r++)for(int s=0;s<spin.length;s++` (L83); `public RationalComplex[] pointwise(RationalComplex[] dual,Mode x,Mode y){RationalComplex[][] t=internalForm(dual);RationalComplex[][][] a=parent.extractZero(x),b=parent.extractZero(y);RationalComplex[` (L86); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual canonical-fold request");return new Result(q);}` (L88)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L15; `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L22; `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L23

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session117FoldDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118GeneratedSourceTest.java`

### Session117OrdinaryKinetics

[groupimp/src/main/java/mathematics/jordan/Session117OrdinaryKinetics.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session117OrdinaryKinetics.java#L1-L59)

SHA256: `35e1295fba592235df5d57ed22cad9218abf2f7a9c0e554358f35e38b4b033f0`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Finite gauge first jets and ORIGINAL-equipped-metric ordinary4D pairing. Reuses S116 dirac/Jet/Potential; no new operator, connection law adoption or metric.

Methods (signature lines): `public boolean valid(){return source.valid();}` (L16); `public boolean valid(){return parents.valid();}` (L24); `public RationalComplex[][] metric(){return Qi.copy(metric);}` (L26); `public RationalComplex[][] sourceMetricDefect(){return Qi.copy(realityDefect);}` (L27); `public List<RationalComplex[][]> gaugeMetricDefects(){return Session107Operator.copy(gaugeDefects);}` (L28); `public RationalComplex kineticDensity(Session116D7.Half x,Session116D7.Half opposite){Session116D7.Result s=parents.source.parents.spin;s.same(x);s.same(opposite);need(x.chirality==-opposite.chirality` (L31); `public Transition transition(RationalComplex[][] weak,RationalComplex[][] colour,RationalComplex phase,List<RationalComplex[][]> xiWeak,List<RationalComplex[][]> xiColour,Rational[] xiTheta){return ne` (L33); `public RationalComplex[][] matrix(){return Qi.copy(matrix);}public RationalComplex[][] inverseMatrix(){return Qi.copy(inverse);}` (L43); `public RationalMatrix vector(){Session114SourcePairStandardModel.PairCore p=parent.parents.source.parents.spin.parents.family.parents.pair;RationalComplex[][] frame=Session112SourceFlag.join(p.creator` (L45); `public RationalVector operatorCoefficients(RationalVector c){need(c!=null&&c.dimension()==20,"actual diagnostic real20 coefficient domain, not physical scalar species");Rational[] a=new Rational[10],b` (L48); `public RationalComplex[][] rightDerivative(int mu){need(mu>=0&&mu<4,"four gauge derivative directions");return Qi.copy(logs.get(mu));}` (L49); `public Session116D7.Half field(Session116D7.Half h){return parent.action(matrix,h);}` (L50); `public Session116SourceClifford.Jet jet(Session116SourceClifford.Jet j){need(j!=null&&j.parent==parent.parents.source,"IDENTICAL actual source first-jet parent");Session116D7.Half y=field(j.value);Lis` (L51); `public Session116SourceClifford.Potential potential(Session116SourceClifford.Potential a){need(a!=null&&a.parent==parent.parents.source,"IDENTICAL actual source potential parent");List<RationalComplex` (L52); `public Transition then(Transition next){need(next!=null&&next.parent==parent,"IDENTICAL actual finite-jet comparison parent");List<RationalComplex[][]> aw=new ArrayList<>(),ac=new ArrayList<>();Ration` (L54); `public Transition inverse(){List<RationalComplex[][]> aw=new ArrayList<>(),ac=new ArrayList<>();Rational[] at=new Rational[4];for(int mu=0;mu<4;mu++){aw.add(Qi.scale(Qi.mul(Qi.adjoint(weak),Qi.mul(dw.` (L55); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual original-metric finite-jet comparison");return new Result(q);}` (L58)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L19; `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L20; `groupimp/src/main/java/algebra/concrete/CCDRSession117Operations.java` L25

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session117SourceSelectionTest.java`

### Session118GeneratedSource

[groupimp/src/main/java/mathematics/jordan/Session118GeneratedSource.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session118GeneratedSource.java#L1-L77)

SHA256: `231f47ace45610430c42fa851b432d1b5dcad9192a43fea63f5d4fa32dd97bdd`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual cyclic source module Hom(span{p_v},S+), not a physical admission axiom. Source state, action, row relations and quadratic moments determine every map. No external multiplicity, desired rank, family identification or scalar flag.

Methods (signature lines): `public boolean valid(){return source.valid()&&polarization.valid();}` (L15); `public boolean valid(){return parents.valid();}` (L30); `public int[] pivotVertices(){return pivots.clone();}public int[][] symmetricPairs(){int[][] a=new int[symmetricPairs.length][];for(int i=0;i<a.length;i++)a[i]=symmetricPairs[i].clone();return a;}` (L31); `public RationalComplex[][] labels(){return Qi.copy(labels);}public RationalComplex[][] inclusion(){return Qi.copy(inclusion);}public RationalComplex[][] retraction(){return Qi.copy(retraction);}public` (L32); `public RationalComplex[][] span(){return Qi.copy(span);}public RationalComplex[][] spanRetraction(){return Qi.copy(spanRetraction);}public RationalComplex[][] moments(){return Qi.copy(moments);}public` (L33); `public List<RationalComplex[]> evaluate(RationalComplex[][] c){Session107TensorLaws.shape(c,16,familyRank);return parents.source.reconstruct(Qi.mul(c,Qi.transpose(inclusion)));}` (L34); `public RationalComplex[][] inverse(List<RationalComplex[]> section){RationalComplex[][] x=parents.source.coordinates(section);need(Qi.isZero(Qi.mul(x,Qi.transpose(constraint))),"actual source-generate` (L35); `public RationalComplex[][] operatorLift(RationalComplex[][] c){Session107TensorLaws.shape(c,16,familyRank);return Qi.mul(c,spanRetraction);}` (L38); `public List<RationalComplex[]> actOnSeed(RationalComplex[][] a){Session107TensorLaws.shape(a,16,16);return parents.source.reconstruct(Qi.mul(a,labels));}` (L39); `public RationalComplex[] unitDefect(){RationalComplex[] one=Qi.zeros(vertices);Arrays.fill(one,Qi.ONE);return Qi.apply(constraint,one);}` (L40); `public RationalComplex[] productDefect(RationalComplex[] a,RationalComplex[] b){need(a!=null&&b!=null&&a.length==familyRank&&b.length==familyRank,"actual generated family profile coordinates");for(int` (L41); `public Session117FoldDescent.Mode includeZero(Session117FoldDescent.Result fold,RationalComplex[][][] c){sameFold(fold);need(c!=null&&c.length==fold.zeroSpinDimension(),"computed normal-zero spin rows` (L42); `public RationalComplex[][][] extractZero(Session117FoldDescent.Result fold,Session117FoldDescent.Mode x){sameFold(fold);RationalComplex[][][] a=fold.extractZero(x),out=new RationalComplex[a.length][][` (L43); `public List<List<List<RationalComplex[]>>> splitZero(Session114SourceSections.Result sectors,Session117FoldDescent.Result f,Session117FoldDescent.Mode x){extractZero(f,x);need(sectors!=null&&sectors.v` (L45); `public SectorSeed sectorSeed(Session114SourceSections.Result sectors,int b){need(sectors!=null&&sectors.valid()&&sectors.parents.source==parents.source&&b>=0&&b<sectors.parents.pair.branches.size(),"i` (L48); `public Coefficients coefficients(RationalComplex[][] raw){Session107TensorLaws.shape(raw,vertices,10);return new Coefficients(this,raw);}` (L49); `public Arrow arrowTo(Result target,Session109SourceMultiplicity.Restriction f){need(target!=null&&target.valid()&&f!=null&&f.valid()&&f.parents.from==parents.source&&f.parents.to==target.parents.sourc` (L50); `public RationalComplex[][] projectedSeed(){return Qi.copy(projected);}public RationalComplex[][] inclusion(){return Qi.copy(inclusion);}public RationalComplex[][] retraction(){return Qi.copy(retractio` (L56); `public List<RationalComplex[]> evaluate(RationalComplex[][] c){Session107TensorLaws.shape(c,dimension,multiplicity);RationalComplex[][] raw=multiplicity==0?Qi.zero(dimension,parent.vertices):Qi.mul(c,` (L57); `public RationalComplex[][] inverse(List<RationalComplex[]> section){RationalComplex[][] raw=parent.parents.source.coordinates(section);Session114SourcePairStandardModel.Branch br=sectors.parents.pair.` (L58); `public RationalComplex[][] familyMap(){return Qi.copy(family);}public RationalComplex[][] kernel(){return Qi.copy(kernel);}` (L63); `public RationalComplex[][] pullback(RationalComplex[][] c){Session107TensorLaws.shape(c,16,to.familyRank);return Qi.mul(c,Qi.transpose(family));}` (L64); `public Arrow then(Arrow next){need(next!=null&&to==next.from,"identical generated middle parent");int[] f=sourceArrow.parents.vertices(),g=next.sourceArrow.parents.vertices(),h=new int[f.length];for(i` (L65); `public RationalComplex[][] raw(){return Qi.copy(raw);}public RationalComplex[][] symmetricCoordinates(){return Qi.copy(symmetric);}` (L70); `public RationalComplex[][] familyMatrix(int a){need(a>=0&&a<10,"actual vector-dual coordinate");RationalComplex[][] y=Qi.zero(parent.familyRank,parent.familyRank);for(int k=0;k<parent.symmetricPairs.l` (L71); `public RationalComplex[][] oddBlock(Session117FoldDescent.Result fold,int s,int t){parent.sameFold(fold);need(s>=0&&s<parent.familyRank&&t>=0&&t<parent.familyRank,"computed generated family block");Ra` (L73); `public Coefficients push(Arrow f){need(f!=null&&f.from==parent,"identical actual generated coefficient arrow");return f.to.coefficients(Qi.mul(Qi.transpose(f.sourceArrow.multiplicityMap()),raw));}` (L74); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual source label section and native action/polarization request");return new Result(q);}` (L76)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L4; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L16; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L17; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L27; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L28; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L29

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session120SourceFermionActionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119VariationalDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122NativeIsotropyTest.java`; `groupimp/src/test/java/mathematics/jordan/Session118GeneratedSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119SourceDomainTest.java`

### Session118SourceDescent

[groupimp/src/main/java/mathematics/jordan/Session118SourceDescent.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session118SourceDescent.java#L1-L129)

SHA256: `8d06fdfd7c3a43489c6a34c64c29548cd245ade935b3f387aeff738a2b3c2374`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Actual source-ARROW image, kernel-pair constraint and odd coefficient maps. No physical admission, desired-rank input, selected SM family or scalar law. See IMG/MOR/ALG/ODD/IDEAL/NAT118 in the canonical proof.

Methods (signature lines): `public boolean valid(){return arrow.valid()&&fromFold.valid()&&toFold.valid()&&polarization.valid();}` (L22); `public boolean valid(){return parents.valid();}` (L43); `public int[] support(){return support.clone();}public int[] fibre(){return fibre.clone();}public int[] fibreSizes(){return sizes.clone();}` (L44); `public RationalComplex[][] quotient(){return Qi.copy(quotient);}public RationalComplex[][] extension(){return Qi.copy(extension);}` (L45); `public RationalComplex[][] inclusion(){return Qi.copy(inclusion);}public RationalComplex[][] retraction(){return Qi.copy(retraction);}` (L46); `public RationalComplex[][] constraint(){return Qi.copy(constraint);}` (L47); `public RationalComplex[] include(RationalComplex[] a){scalar(a,factorDimension);return Qi.apply(inclusion,a);}` (L49); `public RationalComplex[] extract(RationalComplex[] a){scalar(a,sourceVertices);need(Qi.isZero(Qi.apply(constraint,a)),"source function satisfies actual kernel-pair constraint");return Qi.apply(retract` (L50); `public RationalComplex[] quotient(RationalComplex[] a){scalar(a,targetVertices);return Qi.apply(quotient,a);}` (L51); `public RationalComplex[] multiply(RationalComplex[] a,RationalComplex[] b){scalar(a,factorDimension);scalar(b,factorDimension);RationalComplex[] c=Qi.zeros(factorDimension);for(int s=0;s<c.length;s++)` (L52); `public RationalComplex[] multiplicationDefect(RationalComplex[] a,RationalComplex[] b){scalar(a,sourceVertices);scalar(b,sourceVertices);RationalComplex[] ab=Qi.zeros(sourceVertices);for(int x=0;x<ab.` (L54); `public List<RationalComplex[]> evaluate(RationalComplex[][] coordinates){Session107TensorLaws.shape(coordinates,16,factorDimension);return parents.arrow.parents.from.reconstruct(Qi.mul(coordinates,Qi.` (L56); `public RationalComplex[][] inverse(List<RationalComplex[]> section){RationalComplex[][] a=parents.arrow.parents.from.coordinates(section);need(Qi.isZero(Qi.mul(a,Qi.transpose(constraint))),"actual adm` (L57); `public List<RationalComplex[]> pullback(List<RationalComplex[]> section){RationalComplex[][] a=parents.arrow.parents.to.coordinates(section);return evaluate(Qi.mul(a,Qi.transpose(quotient)));}` (L59); `public Session117FoldDescent.Mode includeZero(RationalComplex[][][] coordinates){need(coordinates!=null&&coordinates.length==parents.fromFold.zeroSpinDimension(),"actual computed zero-spin rows, inclu` (L60); `public RationalComplex[][][] extractZero(Session117FoldDescent.Mode x){RationalComplex[][][] c=parents.fromFold.extractZero(x),out=new RationalComplex[c.length][][];for(int s=0;s<c.length;s++)out[s]=i` (L61); `public List<List<List<RationalComplex[]>>> splitZero(Session114SourceSections.Result sectors,Session117FoldDescent.Mode x){extractZero(x);return parents.fromFold.splitZero(sectors,x);}` (L62); `public Coefficients coefficients(RationalComplex[][] dualBySourceVertex){Session107TensorLaws.shape(dualBySourceVertex,sourceVertices,10);return new Coefficients(this,dualBySourceVertex);}` (L65); `public Result then(Result next){need(next!=null&&next.valid()&&parents.arrow.parents.to==next.parents.arrow.parents.from&&parents.toFold==next.parents.fromFold,"identical actual middle source and fold` (L67); `public RationalComplex[][] raw(){return Qi.copy(raw);}public RationalComplex[][] reduced(){return Qi.copy(reduced);}` (L73); `public RationalComplex[][] familyMatrix(int a){need(a>=0&&a<10,"native vector-dual coordinate");RationalComplex[][] y=Qi.zero(parent.factorDimension,parent.factorDimension);for(int s=0;s<y.length;s++)` (L74); `public List<RationalComplex[][]> oddBlocks(){List<RationalComplex[][]> out=new ArrayList<>();for(int s=0;s<parent.factorDimension;s++)out.add(parent.charge.oddForm(reduced[s]));return Collections.unmo` (L76); `public RationalComplex value(RationalComplex[][][] x,RationalComplex[][][] y){int z=parent.parents.fromFold.zeroSpinDimension();need(x!=null&&y!=null&&x.length==z&&y.length==z,"actual zero-spin family` (L78); `public boolean valid(){return image.valid()&&normal.valid();}` (L85); `public boolean valid(){return parents.valid();}` (L102); `public int[] vectorRows(){return vectorRows.clone();}public int[] spinColumns(){return spinColumns.clone();}public int[] inputColumns(){return inputColumns.clone();}` (L103); `public RationalComplex[][] scalarConstraint(){return Qi.copy(scalarConstraint);}public RationalComplex[][] scalarInverse(){return Qi.copy(scalarInverse);}` (L104); `public RationalComplex[][] reducedConstraint(){return Qi.copy(reduced);}public RationalComplex[][] leftInverse(){return Qi.copy(leftInverse);}public RationalComplex[][] coreInclusion(){return Qi.copy(` (L105); `public List<RationalComplex[]> normalValues(RationalComplex[][] familyCoordinates){return parents.normal.evaluate(parents.image.evaluate(familyCoordinates));}` (L106); `public SectorCore sectorCore(Session114SourceSections.Result sectors,int branch){need(sectors!=null&&sectors.valid()&&sectors.parents.source==parents.image.parents.arrow.parents.from,"identical actual` (L107); `public RationalComplex[][] tangentWitness(int vertex){need(vertex>=0&&vertex<parents.image.sourceVertices,"actual source vertex");RationalComplex[][] w=Qi.zero(16,parents.image.factorDimension);Ration` (L109); `public RationalComplex[][] matrixUnitWitness(int vertex){need(vertex>=0&&vertex<parents.image.sourceVertices,"actual source vertex");RationalComplex[][] w=Qi.zero(16,parents.image.factorDimension);w[s` (L110); `public List<RationalComplex[][]> restrictions(){List<RationalComplex[][]> r=new ArrayList<>();for(RationalComplex[][] a:restrictions)r.add(Qi.copy(a));return Collections.unmodifiableList(r);}` (L122); `public RationalComplex[][] constraint(){return Qi.copy(constraint);}public RationalComplex[][] inclusion(){return Qi.copy(inclusion);}` (L123); `public List<RationalComplex[]> evaluate(RationalComplex[][] c){int r=sectors.parents.pair.branches.get(branchIndex).dimension;Session107TensorLaws.shape(c,r,factorDimension);RationalComplex[][] w=fact` (L124); `public RationalComplex[][] inverse(List<RationalComplex[]> v){RationalComplex[][] w=parent.parents.image.inverse(v);Session114SourcePairStandardModel.Branch b=sectors.parents.pair.branches.get(branchI` (L125); `public static TangentCore tangentCore(TangentRequest q){need(q!=null&&q.valid(),"actual source-image/pure-tangent comparison request");return new TangentCore(q);}` (L127); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual source-arrow descent request");return new Result(q);}` (L128)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L3; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L15; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L22; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L24; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L25; `groupimp/src/main/java/algebra/concrete/CCDRSession118Operations.java` L26

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session118SourceDescentTest.java`

### Session119SourceDomain

[groupimp/src/main/java/mathematics/jordan/Session119SourceDomain.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session119SourceDomain.java#L1-L165)

SHA256: `5e2755c846ceff236b59cfaa7a7fafb3d7122c93a1126270af6ecdfd99adda09`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Exact local operator stabilizer and leakage of the actual S118 generated source. Neither an off-shell physical admission law nor a choice of physical Dirac operator. All equations, component masks and restricted moments are derived from its labels.

Methods (signature lines): `public boolean valid(){return parent!=null&&parent.valid();}` (L56); `public RationalComplex[][] multiplierEquations(){return Qi.copy(equations);}` (L57); `public RationalComplex[][] componentMasks(){return Qi.copy(masks);}` (L58); `public RationalComplex[][] componentRetraction(){return Qi.copy(maskRetraction);}` (L59); `public RationalComplex[][] multiplierDefect(){return Qi.copy(maskDefect);}` (L60); `public int[] componentOf(){return componentOf.clone();}` (L61); `public RationalComplex[][] restrictedMoments(){return Qi.copy(restrictedMoments);}` (L62); `public RationalComplex[][] momentKernel(){return Qi.copy(momentKernel);}` (L63); `public RationalComplex[][] momentImage(){return Qi.copy(momentImage);}` (L64); `public RationalComplex[][] momentImageConstraint(){return Qi.copy(momentConstraint);}` (L65); `public RationalComplex[][] intrinsicPhaseEquations(){return Qi.copy(phaseEquations);}` (L68); `public RationalComplex[][] intrinsicMetric(){return Qi.copy(intrinsicMetric);}` (L70); `public RationalComplex[] multiplierCoordinates(RationalComplex[] a){` (L72); `public Session118GeneratedSource.Coefficients multiplierCoefficients(RationalComplex[][] a){` (L78); `public Compression compress(RationalComplex[][] b){Session107TensorLaws.shape(b,vertices,vertices);return new Compression(this,b);}` (L83); `public Compression incidenceLaplacian(){` (L86); `public LocalAction localAction(List<RationalComplex[][]> local){` (L95); `public Arrow arrowTo(Result target,Session118GeneratedSource.Arrow arrow){` (L100); `public RationalComplex[][] raw(){return Qi.copy(raw);}` (L110); `public RationalComplex[][] reduced(){return Qi.copy(reduced);}` (L111); `public RationalComplex[][] leakage(){return Qi.copy(leakage);}` (L112); `public boolean invariant(){return Qi.isZero(leakage);}` (L113); `public RationalComplex[] restrict(RationalComplex[] x){need(invariant(),"nonzero operator leakage forbids invariant-domain restriction");need(x!=null&&x.length==parent.familyRank,"derived family coord` (L114); `public Compression then(Compression next){need(next!=null&&next.parent==parent,"identical source-domain parent for operator composition");return parent.compress(Qi.mul(next.raw,raw));}` (L115); `public RationalComplex[][] entries(){return Qi.copy(entries);}` (L129); `public RationalComplex[][] reduced(){return Qi.copy(reduced);}` (L130); `public RationalComplex[][] leakage(){return Qi.copy(leakage);}` (L131); `public boolean invariant(){return Qi.isZero(leakage);}` (L132); `public RationalComplex[][] apply(RationalComplex[][] coordinates){` (L133); `public RationalComplex[][] multiplierPullback(){return Qi.copy(multiplierPullback);}` (L156); `public RationalComplex[][] dualDomainDefect(){return Qi.copy(dualDomainDefect);}` (L158); `public RationalComplex[][] visibleDomainDefect(){return Qi.copy(visibleDomainDefect);}` (L160); `public RationalComplex[][] metricAdjoint(){return Qi.copy(metricAdjoint);}` (L161); `public RationalComplex[][] kernelProjector(){return Qi.copy(kernelProjector);}` (L162); `public static Result construct(Session118GeneratedSource.Result p){need(p!=null&&p.valid(),"actual accepted source-generated parent, not supplied U/rank/admission flag");return new Result(p);}` (L164)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L3; `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L13; `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L22

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session120SourceFermionActionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119VariationalDescentTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119SourceDomainTest.java`

### Session119SourceFoldJets

[groupimp/src/main/java/mathematics/jordan/Session119SourceFoldJets.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session119SourceFoldJets.java#L1-L72)

SHA256: `5b72ec5f8b5c72d5afd733cfa4fcf87a002f015c0f31193f3fc269d01ec30202`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Consequences of the source-conditional orbifold parity, BEFORE any normal operator, global spin structure, Hilbert domain or zero-mode restriction. Ordinary spin rows only: the column factor is arbitrary, not a selected B. Reuses the existing gamma dictionary; no Clifford or Fourier engine is added.

Methods (signature lines): `public boolean valid(){return (orientation==1||orientation==-1)&&order>=0;}` (L17); `public List<RationalComplex[][]> derivatives(){return copy(derivatives);}` (L23); `public boolean valid(){return parents!=null&&parents.valid();}` (L43); `public int chirality(int k){need(k>=0,"nonnegative normal derivative degree");return ((k&1)==0?1:-1)*parents.orientation;}` (L45); `public RationalComplex[][] gamma5(){return Qi.copy(gamma5);}` (L46); `public RationalComplex[][] constraint(int k){degree(k);return Qi.copy(constraints.get(k&1));}` (L47); `public RationalComplex[][] inclusion(int k){degree(k);return Qi.copy(inclusions.get(k&1));}` (L48); `public RationalComplex[][] retraction(int k){degree(k);return Qi.copy(retractions.get(k&1));}` (L49); `public RationalComplex[][] projector(int k){degree(k);return Qi.mul(inclusions.get(k&1),retractions.get(k&1));}` (L50); `public long spinJetDimension(){return 2L*((long)parents.order+1);}` (L51); `public long zeroTraceSpinJetDimension(){return 2L*parents.order;}` (L52); `public Jet jet(List<RationalComplex[][]> derivatives){int c=shape(derivatives,4);for(int k=0;k<=parents.order;k++)need(Qi.isZero(Qi.mul(constraints.get(k&1),derivatives.get(k))),"actual source parity ` (L54); `public Jet include(List<RationalComplex[][]> coordinates){shape(coordinates,2);List<RationalComplex[][]> a=new ArrayList<>();for(int k=0;k<=parents.order;k++)a.add(Qi.mul(inclusions.get(k&1),coordinat` (L55); `public List<RationalComplex[][]> coordinates(Jet a){own(a);List<RationalComplex[][]> b=new ArrayList<>();for(int k=0;k<=parents.order;k++)b.add(Qi.mul(retractions.get(k&1),a.derivatives.get(k)));retur` (L57); `public Jet project(List<RationalComplex[][]> raw){shape(raw,4);List<RationalComplex[][]> a=new ArrayList<>();for(int k=0;k<=parents.order;k++)a.add(Qi.mul(projector(k),raw.get(k)));return jet(a);}` (L59); `public RationalComplex[][] trace(Jet a){own(a);return Qi.copy(a.derivatives.get(0));}` (L60); `public boolean hasZeroTrace(Jet a){return Qi.isZero(trace(a));}` (L61); `public Jet differentiate(Jet a,Result target){own(a);need(parents.order>0&&target!=null&&target.valid()&&target.parents.order==parents.order-1&&target.parents.orientation==-parents.orientation,"normal` (L65); `public Jet zeroTracePrimitive(Jet a,Result target){own(a);need(target!=null&&target.valid()&&(long)target.parents.order==(long)parents.order+1&&target.parents.orientation==-parents.orientation,"zero-v` (L68); `public Jet truncate(Jet a,Result target){own(a);need(target!=null&&target.valid()&&target.parents.orientation==parents.orientation&&target.parents.order<=parents.order,"same-parity lower jet parent, n` (L69); `public static Result construct(Request q){need(q!=null&&q.valid(),"actual source-parity jet request");return new Result(q);}` (L71)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L5; `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L15; `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L16; `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L25; `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L26; `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L27

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session119SourceFoldJetsTest.java`

### Session119VariationalDescent

[groupimp/src/main/java/mathematics/jordan/Session119VariationalDescent.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session119VariationalDescent.java#L1-L127)

SHA256: `d8848666d18ef92f5bce85ef747d4123819973fc47b2d42cdb97e532d8e42835`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Off-shell quadratic action pullback, actual stationary elimination and functional descent on the SAME generated source. The counting form and graph Laplacian are explicit mathematical diagnostics, NOT physical kinetics or D_CDT. No field-admission, desired-rank or eligibility flag is accepted.

Methods (signature lines): `public boolean valid(){return parent!=null&&parent.valid();}` (L32); `public RationalComplex[][] inclusion(){return Qi.copy(inclusion);}` (L33); `public RationalComplex[][] complement(){return Qi.copy(complement);}` (L34); `public RationalComplex[][] split(){return Qi.copy(split);}` (L35); `public RationalComplex[][] inverseSplit(){return Qi.copy(inverseSplit);}` (L36); `public RationalComplex[][] countingGram(){return Qi.copy(countingGram);}` (L38); `public RationalComplex[][] countingRetraction(){return Qi.copy(countingRetraction);}` (L39); `public Action action(RationalComplex[][] coefficient,Kind kind){check(coefficient,vertices,kind);return new Action(this,coefficient,kind);}` (L40); `public Form form(RationalComplex[][] coefficient,Kind kind){check(coefficient,families,kind);return new Form(this,coefficient,kind);}` (L41); `public Action graphEnergy(){return action(parent.incidenceLaplacian().raw(),Kind.HERMITIAN);}` (L43); `public RationalComplex[][] raw(){return Qi.copy(raw);}` (L56); `public RationalComplex[][] lightComplement(){return Qi.copy(lightComplement);}` (L57); `public RationalComplex[][] complementLight(){return Qi.copy(complementLight);}` (L58); `public RationalComplex[][] normal(){return Qi.copy(normal);}` (L59); `public Form restricted(){return new Form(parent,light,kind);}` (L60); `public RationalComplex[][] stationaryEmbeddingDefect(){return Qi.copy(stationaryEmbeddingDefect);}` (L63); `public boolean stationaryEmbedding(){return Qi.isZero(stationaryEmbeddingDefect);}` (L64); `public boolean noOffShellComplementForcing(){return Qi.isZero(complementLight);}` (L65); `public RationalComplex[][] countingCompression(){return Qi.mul(parent.countingRetraction,Qi.mul(raw,parent.inclusion));}` (L67); `public Elimination eliminate(){need(parent.complementDimension==0||Qi.rank(normal)==parent.complementDimension,"actual invertible complement coefficient required; no gap/inverse/three-family assumptio` (L68); `public Pencil withLinearCoupling(Action interaction){need(interaction!=null&&interaction.parent==parent&&interaction.kind==kind,"identical source and pairing for interaction pencil");need(Qi.isZero(in` (L71); `public Form constant(){return constant;}public Form linear(){return linear;}public Form quadratic(){return quadratic;}` (L81); `public Form at(RationalComplex z){scalar(z);return new Form(base.parent,Qi.add(constant.coefficient,Qi.add(Qi.scale(linear.coefficient,z),Qi.scale(quadratic.coefficient,z.multiply(z)))),base.kind);}` (L83); `public Action sourceAt(RationalComplex z){scalar(z);return base.parent.action(Qi.add(base.raw,Qi.scale(interaction.raw,z)),base.kind);}` (L84); `public RationalComplex[][] inverseNormal(){return Qi.copy(inverseNormal);}` (L96); `public RationalComplex[][] correction(){return Qi.copy(correction);}` (L97); `public RationalComplex[][] lift(){return Qi.copy(lift);}` (L98); `public Form effective(){return effective;}` (L99); `public RationalComplex[][] lightKernel(){return Qi.copy(lightKernel);}` (L100); `public RationalComplex[][] fullKernel(){return Qi.copy(fullKernel);}` (L101); `public RationalComplex[][] coefficient(){return Qi.copy(coefficient);}` (L106); `public RationalComplex[] gradient(RationalComplex[] x){need(x!=null&&x.length==parent.families,"actual reduced off-shell coordinate domain");for(RationalComplex z:x)need(z!=null,"exact reduced field c` (L107); `public Descent descend(Result coarse,Session119SourceDomain.Arrow arrow){need(coarse!=null&&coarse.valid()&&arrow!=null&&arrow.to==parent.parent&&arrow.from==coarse.parent,"identical fine/coarse gener` (L108); `public RationalComplex[][] defect(){return Qi.copy(defect);}` (L120); `public RationalComplex[][] rightVertical(){return Qi.copy(rightVertical);}` (L121); `public RationalComplex[][] leftVertical(){return Qi.copy(leftVertical);}` (L122); `public boolean descends(){return Qi.isZero(defect);}` (L123); `public Form descended(){need(descends(),"quadratic functional does not descend: nonzero vertical dependence; a coisometry is not action equality");return candidate;}` (L124); `public static Result construct(Session119SourceDomain.Result p){need(p!=null&&p.valid(),"identical accepted S119 source-domain parent, not supplied physical admission or desired rank");return new Resu` (L126)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L4; `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L14; `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession119Operations.java` L24

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session119VariationalDescentTest.java`

### Session120FullSourceArrow

[groupimp/src/main/java/mathematics/jordan/Session120FullSourceArrow.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120FullSourceArrow.java#L1-L45)

SHA256: `05e2596001d8604c268198cee105792c6e2a1645d0dc75b57cc5ee72f7046584`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> The existing native cochain pullback tensored with the SAME untouched coefficient space, expressed in actual local X frames. Not an invented physical Spin/gauge/P7 comparison; every compatibility defect is computed.

Methods (signature lines): `public boolean valid(){return coarse.valid()&&fine.valid();}` (L15); `public boolean valid(){return parents!=null&&parents.valid();}` (L35); `public RationalComplex[][] rawMap(){return Qi.copy(rawMap);}public RationalComplex[][] familyMap(){return Qi.copy(familyMap);}` (L36); `public RationalComplex[][] inclusionDefect(){return Qi.copy(inclusionDefect);}public RationalComplex[][] operatorDefect(){return Qi.copy(operatorDefect);}public RationalComplex[][] realDefect(){return` (L37); `public boolean fullActionCompatible(){return Qi.isZero(hessianDefect);}public boolean reducedActionCompatible(){return Qi.isZero(reducedHessianDefect);}` (L38); `public RationalComplex normalizationDifference(){return parents.fine.parents.normalization.subtract(parents.coarse.parents.normalization);}` (L39); `public RationalComplex[][] descendedReduced(){need(reducedActionCompatible(),"actual reduced odd action must descend, not merely the source/family incidence");return Session120SingularFermionDescent.f` (L40); `public Result then(Result next){need(next!=null&&parents.fine==next.parents.coarse,"identical actual full-action middle object");Session118GeneratedSource.Arrow a=parents.source.sourceArrow.then(next.` (L41); `public static Result construct(Request p){need(p!=null&&p.valid(),"actual full native source-arrow request");return new Result(p);}` (L44)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L6; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L22; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L23; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L51; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L52; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L53

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`

### Session120ScalarActionRadical

[groupimp/src/main/java/mathematics/jordan/Session120ScalarActionRadical.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120ScalarActionRadical.java#L1-L64)

SHA256: `6a19831ac9d040311e31263b016b57adb57d647e729ccec83248c4fe3f938451`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Maximal arbitrary-local-scalar-field invisibility for the SPECIFIED finite affine-fermion + quadratic-scalar-kinetic + polynomial-potential action. Uses the full source odd Hessians, not just their profile/Yukawa image. Invisible directions remain fields unless the physical source grants a quotient. No Higgs count or actual full-SM action completeness is asserted.

Methods (signature lines): `public boolean valid(){return base!=null&&base.valid();}public RationalComplex[][] kinetic(){return Qi.copy(kinetic);}` (L27); `public boolean valid(){return parents!=null&&parents.valid();}` (L51); `public RationalComplex[][] fermionEquations(){return Qi.copy(fermionEquations);}public RationalComplex[][] potentialEquations(){return Qi.copy(potentialEquations);}public RationalComplex[][] equations` (L52); `public List<List<Integer>> derivativeMonomials(){return derivativeMonomials;}` (L53); `public RationalComplex[][] radical(){return Qi.copy(radical);}public RationalComplex[][] quotient(){return Qi.copy(quotient);}public RationalComplex[][] section(){return Qi.copy(section);}public Ratio` (L54); `public List<RationalComplex[][]> quotientFermions(){List<RationalComplex[][]> copy=new ArrayList<>();for(RationalComplex[][] h:quotientFermions)copy.add(Qi.copy(h));return Collections.unmodifiableList` (L55); `public Optional<MultivariatePolynomial> quotientPotential(){return Optional.ofNullable(quotientPotential);}` (L58); `public Rational constantPotential(){return parents.potential.constantPart();}` (L59); `public boolean invisible(Rational[] direction){need(direction!=null&&direction.length==scalars,"one real coordinate per source scalar");RationalComplex[] x=Qi.zeros(scalars);for(int j=0;j<scalars;j++)` (L60); `public Rational[] project(Rational[] fields){need(fields!=null&&fields.length==scalars,"actual original scalar coordinates");RationalComplex[] f=Qi.zeros(scalars);for(int j=0;j<scalars;j++){need(field` (L61); `public static Result construct(Request p){need(p!=null&&p.valid(),"actual SAME full-source finite scalar action request");return new Result(p);}` (L63)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L7; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L24; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L25; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L54; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L55; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L56

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`

### Session120SingularFermionDescent

[groupimp/src/main/java/mathematics/jordan/Session120SingularFermionDescent.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120SingularFermionDescent.java#L1-L74)

SHA256: `da621991dfa48207c364767ee6a6fcd102e31bc214da79729a1862226e0203df`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Exact partial elimination of the FULL alternating S120 Hessian, retaining every null-normal multiplier. The existing counting complement is diagnostic equipment, not a physical heavy split or a deletion of off-shell fields.

Methods (signature lines): `public boolean valid(){return parent!=null&&parent.valid();}` (L54); `public int[] normalPivots(){return normalPivots.clone();}` (L55); `public RationalComplex[][] raw(){return Qi.copy(raw);}public RationalComplex[][] split(){return Qi.copy(split);}public RationalComplex[][] inverseSplit(){return Qi.copy(inverseSplit);}` (L56); `public RationalComplex[][] light(){return Qi.copy(light);}public RationalComplex[][] cross(){return Qi.copy(cross);}public RationalComplex[][] normal(){return Qi.copy(normal);}` (L57); `public RationalComplex[][] partialInverse(){return Qi.copy(partialInverse);}` (L60); `public RationalComplex[][] normalKernel(){return Qi.copy(normalKernel);}public RationalComplex[][] compatibility(){return Qi.copy(compatibility);}` (L61); `public RationalComplex[][] schur(){return Qi.copy(schur);}public RationalComplex[][] saddle(){return Qi.copy(saddle);}public RationalComplex[][] stationaryLift(){return Qi.copy(lift);}` (L62); `public RationalComplex[][] kernel(){return Qi.copy(kernel);}public RationalComplex[][] fullKernel(){return Qi.copy(fullKernel);}` (L63); `public boolean normalNullFieldsDecouple(){return retainedNormalDimension==0||Qi.isZero(compatibility);}` (L64); `public RationalComplex[][] liftStationary(RationalComplex[][] x){need(x!=null&&x.length==effectiveDimension&&x[0]!=null,"actual retained light-plus-null domain");Session107TensorLaws.shape(x,effective` (L65); `public RationalComplex[][] stationaryCoordinates(RationalComplex[][] fields){` (L66); `public static Result construct(Session120SourceFermionAction.Result a){need(a!=null&&a.valid(),"actual SAME S120 full odd coefficient result");return new Result(a);}` (L73)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L5; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L21; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L49; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L50

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`

### Session120SourceFermionAction

[groupimp/src/main/java/mathematics/jordan/Session120SourceFermionAction.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120SourceFermionAction.java#L1-L123)

SHA256: `7cb0a486a8f664d4b5760515743c4b1ca7b48724bfc879c32d08fbcd0c7973fe`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Finite, equipped full-coefficient transfer on the SAME S118/S119 source. All coefficient indices are retained in blocks: they are NOT identified with spin, internal states or families by their size. A nonlocal D is allowed. This computes action pullback even when D or J does not preserve the profile. It neither defines the physical source nor adopts a metric/J/domain.

Methods (signature lines): `public boolean valid(){return source!=null&&source.valid();}` (L35); `public RationalComplex[][] real(int v){return Qi.copy(real[v]);}` (L36); `public RationalComplex[][] metric(int v){return Qi.copy(metric[v]);}` (L37); `public RationalComplex[][] frame(int v){return Qi.copy(frames[v]);}` (L38); `public RationalComplex[][] operator(int v,int w){return Qi.copy(operator[v][w]);}` (L39); `public Request inFrame(RationalComplex[][][] t){` (L42); `public boolean valid(){return parents!=null&&parents.valid();}` (L91); `public RationalComplex[][] raw(int v,int w){return Qi.copy(raw[v][w]);}` (L92); `public RationalComplex[][] hessian(int v,int w){return Qi.copy(hessian[v][w]);}` (L94); `public RationalComplex[][] reducedRaw(int a,int b){return Qi.copy(reducedRaw[a][b]);}` (L95); `public RationalComplex[][] reducedHessian(int a,int b){return Qi.copy(reducedHessian[a][b]);}` (L96); `public RationalComplex[][] reducedOperator(int a,int b){return Qi.copy(reducedOperator[a][b]);}` (L97); `public RationalComplex[][] reducedReal(int a,int b){return Qi.copy(reducedReal[a][b]);}` (L98); `public RationalComplex[][] operatorLeakage(int v,int a){return Qi.copy(operatorLeakage[v][a]);}` (L99); `public RationalComplex[][] realLeakage(int v,int a){return Qi.copy(realLeakage[v][a]);}` (L100); `public boolean operatorPreserves(){for(RationalComplex[][][] row:operatorLeakage)for(RationalComplex[][] b:row)if(!Qi.isZero(b))return false;return true;}` (L101); `public boolean realPreserves(){for(RationalComplex[][][] row:realLeakage)for(RationalComplex[][] b:row)if(!Qi.isZero(b))return false;return true;}` (L102); `public RationalComplex[][] include(RationalComplex[][] c){` (L103); `public RationalComplex[][] coordinates(RationalComplex[][] fields){` (L107); `public RationalComplex[][] gradient(RationalComplex[][] c){` (L113); `public RationalComplex[][] restrict(RationalComplex[][] c){` (L117); `public static Result construct(Request p){need(p!=null&&p.valid(),"actual equipped finite source-action request");return new Result(p);}` (L122)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L4; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L19; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L20; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L46; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L47; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L48

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session120SourceFermionActionTest.java`; `groupimp/src/test/java/mathematics/jordan/Session120ContinuationTest.java`; `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`

### Session121ActionSymmetry

[groupimp/src/main/java/mathematics/jordan/Session121ActionSymmetry.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session121ActionSymmetry.java#L1-L89)

SHA256: `3723e8793dcfbc6e273048bbe1e7cd36ac41a1ab98259601ec32a20c8e3aa9aa`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Exact simultaneous LINEAR symmetries of the SAME specified S120 finite affine odd-fermion / real-scalar action. No gauge group, particle list, charge, multiplicity, vacuum, physical quotient or connection is input. X is block-local on the entire off-shell coefficient carrier, S acts on all supplied real scalars. The action-only kernel is deliberately distinct from the strict D/J/pairing/profile-compatible kernel. Neither is a proof of physical gauging, spacetime-local invariance, or source completeness.

Methods (signature lines): `public boolean valid(){return parents!=null&&parents.valid();}` (L64); `public RationalComplex[][] unpackFields(RationalComplex[] u){need(u!=null&&u.length==ambientDimension,"all ambient real coordinates required");for(RationalComplex z:u)need(z!=null&&z.imaginary.signum(` (L66); `public RationalComplex[][] unpackScalars(RationalComplex[] u){unpackFields(u);RationalComplex[][] s=Qi.zero(scalars,scalars);int k=2*labels*coefficientDimension*coefficientDimension;for(int i=0;i<scal` (L67); `public RationalComplex[] pack(RationalComplex[][] x,RationalComplex[][] s){Session107TensorLaws.shape(x,fieldDimension,fieldDimension);Session107TensorLaws.shape(s,scalars,scalars);need(Qi.isRational(` (L68); `public Map<String,RationalComplex[]> defects(RationalComplex[][] x,RationalComplex[][] s){pack(x,s);Map<String,RationalComplex[]> out=new LinkedHashMap<>();` (L69); `public RationalComplex[][] fieldGenerator(int a){need(a>=0&&a<dimension,"actual derived basis index");return unpackFields(Qi.column(basis,a));}` (L76); `public RationalComplex[][] scalarGenerator(int a){need(a>=0&&a<dimension,"actual derived basis index");return unpackScalars(Qi.column(basis,a));}` (L77); `public RationalComplex[][] equations(){return Qi.copy(equations);}public RationalComplex[][] actionEquations(){return Qi.copy(actionEquations);}public RationalComplex[][] basis(){return Qi.copy(basis)` (L78); `public RationalComplex[][] law(String name){need(laws.containsKey(name),"named computed compatibility law");return Qi.copy(laws.get(name));}public Set<String> lawNames(){return laws.keySet();}public L` (L79); `public RationalComplex[] bracket(int a,int b){need(a>=0&&a<dimension&&b>=0&&b<dimension,"derived bracket indices");return brackets[a][b].clone();}` (L80); `public RationalComplex[] coordinates(RationalComplex[][] x,RationalComplex[][] s){RationalComplex[] u=pack(x,s);need(Qi.isZero(Qi.apply(equations,u)),"failed actual generators are rejected, never proj` (L81); `public static Result construct(Session120ScalarActionRadical.Request p){need(p!=null&&p.valid(),"actual SAME full finite affine-action parents");return new Result(p);}` (L88)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L8; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L26; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L57; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L58

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122NativeIsotropyTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`

### Session121GradedAnomalies

[groupimp/src/main/java/mathematics/jordan/Session121GradedAnomalies.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session121GradedAnomalies.java#L1-L43)

SHA256: `a2747dbcaeeb3cc68ad66fd0450e57911c8c3af2ef2a044165891098c2f72787`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Perturbative four-dimensional Weyl-representation trace tensors on the ACTUAL derived coefficient action, conditional on an explicit commuting grading. The grading is supplied equipment, not derived physical chirality. No claim about Pfaffian/reality factors, boundary inflow, non-Spin domains, global groups, or global anomalies follows from these local traces.

Methods (signature lines): `public boolean valid(){return symmetry!=null&&symmetry.valid();}public RationalComplex[][] chirality(){return Qi.copy(chirality);}` (L22); `public boolean valid(){return parents!=null&&parents.valid();}public RationalComplex[] mixedGravitational(){return linear.clone();}public RationalComplex cubic(int a,int b,int c){need(a>=0&&a<generato` (L39); `public boolean localTracesVanish(){return mixedGravitationalZero&&cubicZero;}` (L40); `public static Result construct(Request p){need(p!=null&&p.valid(),"actual same representation and commuting grading");return new Result(p);}` (L42)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L9; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L27; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L28; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L59; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L60; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L61

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session121ActionSymmetryTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`

### Session122ConnectionWilson

[groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L1-L127)

SHA256: `9531e227b9c5ad0ef526a3d14af29edcbec9f32eee92b290e768d5625ddee211`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Structural assembly on the ACTUAL S109 graph retained by the S119 parent. Links and odd edge coefficients are explicit additional equipment, NOT the native projector comparisons, a canonical connection, or adopted dynamics. No full Wilson matrix, family count or gauge algebra is supplied as input.

Methods (signature lines): `public boolean valid(){return equipment!=null&&equipment.valid();}` (L41); `public RationalComplex[][] gamma(int v){return Qi.copy(grading[v]);}public RationalComplex[][] link(int e){return Qi.copy(links[e]);}public RationalComplex[][] odd(int e){return Qi.copy(odd[e]);}publi` (L42); `public Request inFrame(RationalComplex[][][] t){` (L43); `public boolean valid(){return parents!=null&&parents.valid()&&wilson!=null&&wilson.valid();}` (L98); `public RationalComplex[][] metric(){return Qi.copy(metric);}public RationalComplex[][] grading(){return Qi.copy(grading);}public RationalComplex[][] incidence(){return Qi.copy(incidence);}public Ratio` (L99); `public RationalComplex[][] parallelEndomorphism(RationalComplex[] a){` (L101); `public RationalComplex[][] hermitianKernelSquare(Rational mass){need(mass!=null,"actual mass");RationalComplex[][] r=Qi.sub(Qi.scale(laplacian,parents.wilsonWeight),Qi.scale(Qi.identity(dimension),mas` (L108); `public boolean valid(){return source!=null&&source.valid();}` (L113); `public static Session122OverlapSource.Request overlapInput(OverlapRequest p){need(p!=null&&p.valid(),"actual assembled connection-to-overlap request");return new Session122OverlapSource.Request(p.sour` (L115); `public boolean valid(){return source!=null&&source.valid();}` (L119); `public static Result transport(TransportRequest p){need(p!=null&&p.valid(),"actual all-equipment connection transport");Result b=construct(p.source.parents.inFrame(p.frames));RationalComplex[][] t=Ses` (L121); `public static Result construct(Request p){need(p!=null&&p.valid(),"actual source-edge connection request");return new Result(p);}` (L126)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L11; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L33; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L34; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L35; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L36; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L70; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L71; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L72; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L73; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L74; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L75; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L76

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122NativeIsotropyTest.java`

### Session122NativeIsotropy

[groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java#L1-L80)

SHA256: `c096a9e31b876214d3ba6380a1f9f6b15640cb0a5d0726012f2a42dc3dcc8053`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Native finite configuration isotropy, NOT a physical gauge-selection axiom. Only the actual S118 source, its original pure spinors and existing compact Spin(10) action enter. No link, operator, charge or requested dimension input. The induced Hom action is kept distinct from the existing left-only action.

Methods (signature lines): `public boolean valid(){return parents!=null&&parents.valid();}` (L43); `public RationalComplex[][] generator(int a){need(a>=0&&a<rayDimension,"actual native basis index");return linear(spin(),Qi.column(ray,a));}` (L44); `public RationalComplex[][] seedGenerator(int a){need(a>=0&&a<rayDimension,"actual seed basis index");return Qi.copy(seedActions.get(a));}` (L45); `public RationalComplex[][] act(int a,RationalComplex[][] c){Session107TensorLaws.shape(c,16,seedRank);return Qi.sub(Qi.mul(generator(a),c),Qi.mul(c,seedGenerator(a)));}` (L47); `public RationalComplex[] coordinates(RationalComplex[] v){need(v!=null&&v.length==45,"full native D5 coordinate vector");real(v);need(Qi.isZero(Qi.apply(rayEquations,v)),"failed native stabilizers rej` (L48); `public RationalComplex[][] labels(){return Qi.copy(labels);}public RationalComplex[][] rayEquations(){return Qi.copy(rayEquations);}public RationalComplex[][] pointEquations(){return Qi.copy(pointEqua` (L49); `public static Result construct(Session118GeneratedSource.Result p){need(p!=null&&p.valid(),"actual native S118 source-generated parent");return new Result(p);}` (L51); `public boolean valid(){return from.valid()&&to.valid();}` (L55); `public boolean valid(){return parents.valid();}public RationalComplex[][] lieMap(){return Qi.copy(lie);}public RationalComplex[][] seedMap(){return Qi.copy(seed);}public RationalComplex[][] pullback(R` (L60); `public static Arrow restrict(ArrowRequest p){need(p!=null&&p.valid(),"actual native isotropy restriction");return new Arrow(p);}` (L62); `public boolean valid(){return source.valid();}` (L66); `public boolean valid(){return parents.valid();}public RationalComplex[][] rawBasis(){return Qi.copy(raw);}public RationalComplex[][] orthogonalBasis(){return Qi.copy(orthogonal);}public RationalComple` (L77); `public static EdgeComparison compare(EdgeRequest p){need(p!=null&&p.valid(),"actual native/marked edge comparison");return new EdgeComparison(p);}` (L79)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L12; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L37; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L38; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L39; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L40; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L41; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L77; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L78; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L79; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L80; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L81; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L82; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L83; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L84

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session122NativeIsotropyTest.java`

### Session122OverlapSource

[groupimp/src/main/java/mathematics/jordan/Session122OverlapSource.java](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122OverlapSource.java#L1-L97)

SHA256: `0539d288e0c37e0f9d9297d0cf8bfbba57118d52e0f21a2e9b25a157a13662a2`. `SOURCE_INDEXED / NOT_ASSERTED_BY_CATALOGUE`.

> Certified rational functional calculus on an existing FULL S120 source. Uses the existing exact Hermitian-inertia engine, not a second spectral engine. A sign polynomial is a CHECKED certificate, never an assumed spectral flag. This finite equipped construction does not select physical geometry, gamma, Wilson coefficients, a gauge group, families, a continuum limit or a domain.

Methods (signature lines): `public boolean valid(){return wilson!=null&&wilson.valid();}` (L27); `public RationalComplex[][] gamma(){return Qi.copy(gamma);}public Rational[] polynomial(){return polynomial.clone();}` (L28); `public Request inFrame(RationalComplex[][][] t){` (L31); `public boolean valid(){return parents!=null&&parents.valid()&&action.valid();}` (L67); `public RationalComplex[][] metric(){return Qi.copy(metric);}public RationalComplex[][] kernel(){return Qi.copy(kernel);}public RationalComplex[][] sign(){return Qi.copy(sign);}public RationalComplex[]` (L68); `public RationalComplex[][] selfAdjointDouble(){RationalComplex[][] b=Qi.zero(2*dimension,2*dimension),sharp=Qi.mul(Session107Effective.inverse(metric),Qi.mul(Qi.adjoint(operator),metric));Session120Si` (L71); `public RationalComplex[][] doubledMetric(){RationalComplex[][] b=Qi.zero(2*dimension,2*dimension);Session120SingularFermionDescent.put(b,0,0,metric);Session120SingularFermionDescent.put(b,dimension,di` (L72); `public RationalComplex spectralPolynomial(Rational[] c){need(c!=null&&c.length>0,"actual nonempty finite polynomial cutoff coefficients");RationalComplex[][] f=Qi.zero(dimension,dimension),id=Qi.ident` (L75); `public boolean valid(){return source!=null&&source.valid();}` (L80); `public static Result transport(TransportRequest p){need(p!=null&&p.valid(),"actual overlap transport request");Result b=construct(p.source.parents.inFrame(p.frames));RationalComplex[][] t=local(p.fram` (L82); `public boolean valid(){return overlap!=null&&overlap.valid()&&symmetry!=null&&symmetry.valid();}` (L89); `public static Session121GradedAnomalies.Request anomalyInput(AnomalyRequest p){need(p!=null&&p.valid(),"actual overlap and symmetry parents");return new Session121GradedAnomalies.Request(p.symmetry,p.` (L91); `public static Result construct(Request p){need(p!=null&&p.valid(),"actual source-parented overlap request");return new Result(p);}` (L96)

Registration: `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L10; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L29; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L30; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L31; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L32; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L62; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L63; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L64; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L66; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L67; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L68; `groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java` L69

Mentioning tests: `groupimp/src/test/java/mathematics/jordan/Session122ConnectionWilsonTest.java`; `groupimp/src/test/java/mathematics/jordan/Session122OverlapSourceTest.java`

