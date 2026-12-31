---
title: "Jordan-Algebraic Foundations and Nine Structural Paths Toward the Standard Model"
subtitle: "A source-verified mathematical reconstruction of CCDR — ARTICLE122-R1"
author: "Rakovskyi Dmytro"
lang: en-GB
---

# Abstract

We reconstruct the implemented algebraic content of the CCDR programme at repository commit `b5a6450dc4cd123c876fe92e3cc0b2163e0c4711`. The nine routes are the Cartesian product of three source geometries—CDT, CST and CFS—and three algebraic foundations—DA/O, Two-Tier and Exceptional Jordan Pair (EJP). Their mathematical contents and maturity are unequal. The exceptional route contains explicit rational Albert-algebra and bi-Cayley Jordan-pair constructions, Peirce decompositions, represented stabilizer chains, Clifford intertwiners and conditional graded extensions. Recent source-generated modules and full finite fermion actions lead to exact symmetry, local trace-anomaly, graph-Wilson and overlap constructions. We give proofs for selected general consequences of these definitions and separate them from finite exported controls. A native-isotropy comparison shows that equal-dimensional candidate algebras need not define equivalent representations: a reference pair has central moments $7/48$ and $19/120$. Older placeholder methods are excluded as evidence. None of these results establishes a source-selected global physical Standard Model, its connection, three physical generations or its continuum quantum field theory. This edition provides a substantial reconstruction and a machine-readable source index; it does not certify exhaustive semantic reconstruction of every operation in the repository. Java/Maven and TeX compilation are unavailable in the present runtime, so historical Java receipts and fresh independent Python replays are reported separately.

# 1. Introduction and scope

The mathematical question is narrower than whether an exceptional algebra can accommodate Standard Model representations. It is whether the actual CCDR source objects, their admissible arrows and their stated reduction mechanism force those structures. An embedding establishes accommodation. A selection theorem additionally identifies the embedding from source data. A physical derivation must also supply fields, a domain, a real structure and dynamics with the required compatibility.

The public research branch is `ccdr-derivation-audit`. Its remote head equals the reference head supplied for this assignment; its parent is `d1dd91b36927ae159f0ba1cca4fdd12b22aef04c`. No advancement from the supplied head was observed. The article branch is `article/ccdr-nine-path-jordan-derivation`. The source used below is the pinned public tree, not the older session101 checkout already present in the workspace. No production derivation code was changed.

The article distinguishes reconstructed statements from indexed sources. The supplement provides proofs, path dossiers and a recent-class contract inventory. The catalogue supplies file hashes, method-signature locations, registration references and test-file references. Those references establish traceability, not the truth of every comment in a file.

# 2. Research question and epistemic conventions

A statement labelled `GENERAL_PROVED` has an explicit argument valid for its stated algebraic category. `CONDITIONAL_PROVED` adds genuine hypotheses or equipment. `FINITE_EXACT` concerns a fixed exact carrier or an exhaustive finite coefficient computation; `FINITE_CONTROL` is an instance or regression, not an exhaustion theorem. `PHENOMENOLOGICAL_INPUT`, `ANALYTIC_ONLY`, `HISTORICAL`, `UNREGISTERED`, `QUARANTINED`, `UNDERDETERMINED` and `OBSTRUCTED` retain their literal meanings. Several labels can apply at different levels: an exact input-dependent algorithm may realize a conditional theorem and be exercised only by finite controls.

A constructor that accepts a desired family rank does not derive that rank. A method named `deriveConnection` does not establish a connection if its body returns an empty list. A complete mathematical classification of a fixed external lift does not derive that lift. These distinctions are operational throughout the article.

Theorem-register identifiers J01–J08 and T01 onward refer to the accompanying machine-readable registers. Their classifications concern the stated result, not an entire path or the whole programme. Negative and missing results are recorded independently of positive constructions.

# 3. Core invariant and dimensional reduction

The governing CCDR mechanism is **local asynchronous, one-dimension-at-a-time dimensional reduction with local saturation $\chi_D^{\mathrm{sat}}\to1$**. The author manuscript CCDR v7.10, §§1.1–1.2 and 3, introduces a dimension-dependent entropy-to-bound ratio. Synthesis v3.9 retains the local asynchronous core. These are author-level physical premises, not consequences of the finite Jordan computations.

Local saturation is not the condition that a density matrix has rank one. Jordan rank reduction is not automatically spatial dimension reduction. A completed fold is not automatically a physical field identification. Likewise, operationally assuming one source event at a time does not derive its rate, trigger or orientation. The article does not replace the mechanism by a simultaneous global collapse or oscillatory crystallization.

The finite CDT curvature-fold functional is an instructive narrower result. Its stationary directions are eigenvectors of a supplied positive quadratic form, and a simple lowest eigenvalue selects a line rather than an oriented vector. On loop-free simplices the functional vanishes and selects nothing. This is a conditional local variational statement, not a derivation of the full cascade. [CDTRefinementDynamics:11–22](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/CDTRefinementDynamics.java#L11-L22)

# 4. Coefficients, products and notation

The main exact fields are $\mathbb Q$ and $K=\mathbb Q(i)$, with specified multiquadratic extensions handled by `Session94Field` and later adapters. Extending a rational identity to $K$ or $\mathbb C$ is justified by multilinearity or polynomial coefficient identities; positivity requires a chosen real embedding and does not follow from complexification.

We write $A^T$ for transpose, $A^\dagger=\overline A^T$ for adjoint and $A^\sharp=G^{-1}A^\dagger G$ only when $G$ is nonsingular. The S120 pairing can be degenerate or indefinite; the S122 spectral-sign construction separately requires $G>0$. Confusing these domains would invalidate its spectral argument.

$S^+=\Lambda^{\mathrm{even}}K^5$ has dimension 16. A full exterior module has dimension 32. $W$ denotes the source-label span only in the source-module sections; in the older bi-Cayley literature it also denotes the 16-dimensional triple carrier. The glossary records this overloaded notation. A source map and a coordinate-frame change are different arrows even when represented by matrices of equal size.

# 5. Executable architecture and evidence

The retained architecture is $\mathrm{Algebra}\to$ concrete registered operation $\to\mathrm{MathTool}\to$ typed flow $\to$ verification. The article does not replace it with a parallel derivation engine. `Session105TypedGraph` describes orchestration rather than new mathematics; later session graphs retain the same separation. [Session105TypedGraph:1–44](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session105TypedGraph.java#L1-L44) [MathTool:1–58](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/algebra/imp/MathTool.java#L1-L58)

S121 and S122 do not have separate concrete operation owners in the pinned tree. Their operations are registered on the initialized S120 owner. For example, `certified-source-overlap-s122`, `source-edge-wilson-s122-c1` and `native-source-isotropy-s122-c2` are actual registered names. Same-parent checks prevent attaching an equal-sized but unrelated action. [CCDRSession120Operations:44–84](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/algebra/concrete/CCDRSession120Operations.java#L44-L84)

The four evidence categories are executable definition, mathematical consequence, verification evidence and physical interpretation. A passing test belongs to the third category. A source comment is not automatically in the second. This matters especially for older exploratory Higgs classes and for historical documents that use “complete” to describe a proposed chain.

# 6. Jordan-algebra foundations

A Jordan algebra over a field of characteristic zero is a commutative algebra $(J,\circ)$ satisfying

$$x^2\circ(x\circ y)=x\circ(x^2\circ y),\qquad x^2=x\circ x.$$

The repository's rational Albert carrier is not a name-only reference to this definition. It stores 27 coordinates $(a,b,c,x[8],y[8],z[8])$ representing

$$A=\begin{pmatrix}a&x&y\\\bar x&b&z\\\bar y&\bar z&c\end{pmatrix},\qquad A\circ B=\tfrac12(AB+BA).$$

Each matrix multiplication here uses only pairwise products in the native division-octonion algebra. No associativity of octonionic matrices is assumed. Hermiticity is explicitly checked after multiplication. [AlbertJordanElement:8–28](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/linear/AlbertJordanElement.java#L8-L28)

The conventional Jordan identity is a polynomial identity, not proved by testing a few random elements. The implemented pair-identity checker instead checks all basis five-tuples for its fixed structure tensors; because that identity is multilinear, such an exhaustive successful certificate extends to every vector over the coefficient field. Constructor acceptance alone does not perform that validation. [JordanPairStructure:128–172](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/JordanPairStructure.java#L128-L172)

Power-associativity and the abstract structure theory belong to Jordan-algebra theory, not to the meaning of a Java class name. The present article uses only explicit polynomial operations or stated Jordan hypotheses when taking powers. Jacobson and Loos provide the background conventions [B2–B3].

# 7. Trace, cubic norm, adjoint and Peirce data

For the displayed Albert coordinates, the implemented trace and norm are

$$t(A)=a+b+c,$$
$$N(A)=abc-a\lVert z\rVert^2-b\lVert y\rVert^2-c\lVert x\rVert^2+2\operatorname{Re}((xz)\bar y).$$

Parentheses in the last term are part of the convention. Define $s(A)=\tfrac12(t(A)^2-t(A\circ A))$ and $A^\#=A\circ A-t(A)A+s(A)1$. The code constructs $A^{-1}=A^\#/N(A)$ only for $N(A)\ne0$ and exposes the residual of $A^3-t(A)A^2+s(A)A-N(A)1$. The residual operation makes a proposed identity testable; its existence alone does not prove that it always vanishes. [AlbertJordanElement:26–34](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/linear/AlbertJordanElement.java#L26-L34)

The diagonal idempotents form a concrete Jordan frame. For a diagonal primitive idempotent, the Albert Peirce dimensions are $1,16,10$ for eigenvalues $1,1/2,0$. The bi-Cayley minimal-tripotent Peirce dimensions are instead $1,10,5$. They concern different carriers and must not be interchanged. Peirce projectors and joint sectors are constructed by `JordanTripleAnalysis` and consumed by the represented Standard Model chain. [JordanTripleAnalysis:1–178](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/JordanTripleAnalysis.java#L1-L178) [BiCayleyStandardModelChain:64–90](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/BiCayleyStandardModelChain.java#L64-L90)

# 8. Exceptional Jordan pairs: the exact meaning of EJP

EJP means **Exceptional Jordan Pair**, as explicitly stated in the P7–P9 path records and in the factories. A pair has two distinct carriers $V^+,V^-$ and products $\{x,y,z\}_\sigma$ with $x,z\in V^\sigma$, $y\in V^{-\sigma}$. Its optional involution $\kappa$ exchanges those carriers antilinearly. It is not a bilinear identification of opposite grades. [JordanPairStructure:11–26](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/JordanPairStructure.java#L11-L26)

For the Albert pair, both carriers are scalar extensions of the native Albert algebra and

$$\{x,y,z\}=(x\circ y)\circ z+(z\circ y)\circ x-(x\circ z)\circ y.$$

The bi-Cayley pair uses octonionic rows and columns of length two. Its row expression is right-parenthesized, while its column expression is left-parenthesized. The literal alternative column reading is retained as a reproducible failing control. Retrofitting associative matrix manipulations would change the structure. [ExceptionalJordanPairs:13–24](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/ExceptionalJordanPairs.java#L13-L24) [ExceptionalJordanPairs:137–188](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/ExceptionalJordanPairs.java#L137-L188)

The exact chain is therefore native composition-algebra data $\to$ Jordan product $\to$ independently stored pair tensors $\to$ inner operators and Peirce modules. The first arrows are implementations. Identities require the corresponding coefficient proof or exhaustive certificate. Physical particle names occur later and are not part of the pair axioms.

# 9. TKK, exceptional Lie structures and Freudenthal layers

For a Jordan pair define $D(x,y)z=\{x,y,z\}$ and $\delta(x,y)=(D(x,y),-D(y,x))$. Its identity is equivalent to

$$[D(a,b),D(c,d)]=D(D(a,b)c,d)-D(c,D(b,a)d).$$

This proves closure of the inner-operator span under commutators. It supports the three-graded TKK construction with opposite pair grades and a degree-zero inner algebra. The repository computes these blocks rather than inferring a Lie type from dimension alone. [JordanPairStructure:91–103](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/JordanPairStructure.java#L91-L103) [JordanPairStructure:175–210](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/JordanPairStructure.java#L175-L210) [ExceptionalLieCertificates:1–238](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/ExceptionalLieCertificates.java#L1-L238)

The bi-Cayley graded source has dimensions $16+46+16=78$. Later maps to an externally admitted exceptional target are conditional embeddings, not native E8 induction. In S110 the fixed-D5 contraction criterion is $\phi(u)=1$ with an actual vector and its independent dual covector; a Hermitian identification $\phi=u^\dagger$ is not silently inserted. [Session110Graded:69–90](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Graded.java#L69-L90)

The FTS/E7 layer is an additional actual implementation. S116 uses an existing S71 Freudenthal parent and introduces explicit A5/A2 comparisons with chosen octonion subfield, Cartan and determinant data. It does not prove that those choices are source-selected physical families. Nor does the D7 Clifford comparison prove a D7-inside-E7 inclusion. [Session116Adjoint:1–115](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116Adjoint.java#L1-L115) [Session116D7:6–25](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116D7.java#L6-L25)

![Jordan dependency chain: dashed arrows do not denote proved physical bridges.](figures/jordan_chain.png)

# 10. Division-algebra/Dixon foundation

The implemented crossed coefficient algebra is

$$A=(K\otimes_{\mathbb Q}\mathbb H_{\mathbb Q}\otimes_{\mathbb Q}\mathbb O_{\mathbb Q})\rtimes C_2.$$

It stores two 32-entry $K$ blocks $a+bu$, hence 64 complex or 128 rational coordinates. The octonion grading automorphism $\alpha$ fixes the quaternionic slice and negates its complementary four coordinates. With $u^2=1$ and $ua=\alpha(a)u$, multiplication is

$$(a+bu)(c+du)=(ac+b\alpha(d))+(ad+b\alpha(c))u.$$

The products remain nonassociative. The conjugation, parity projections and regular multiplication matrices are explicit operations. A regular matrix is a linear multiplication map, not an associative faithful algebra embedding of the full nonassociative product. [RationalDixonZ2:9–14](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/RationalDixonZ2.java#L9-L14) [RationalDixonZ2:130–177](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/RationalDixonZ2.java#L130-L177)

DA/O calculations include genuine commutants, compact-subalgebra and module problems. Their geometric coupling is path-specific. A common internal algebra can be transported identically to a different regulator without transferring its chiral Dirac theorem, selected hypercharge ray or physical connection. [DAOCommutantDerivation:1–1001](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/DAOCommutantDerivation.java#L1-L1001) [DAOHyperchargeAnomalyAnalysis:1–56](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/DAOHyperchargeAnomalyAnalysis.java#L1-L56)

# 11. Two-Tier foundation

Two-Tier keeps the nonassociative coefficient/boundary construction distinct from the associative twisted-lattice/operator target. The operational boundary folding is additive and can be surjective without preserving multiplication. Quaternionic or complex restrictions survive even when the claimed full embedding does not. [TwoTierAlgebra:1–699](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/TwoTierAlgebra.java#L1-L699) [RationalTwistedLatticeAlgebra:1–173](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/RationalTwistedLatticeAlgebra.java#L1-L173) [TwoTierBoundaryFoldAnalysis:1–77](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/TwoTierBoundaryFoldAnalysis.java#L1-L77)

The obstruction is elementary and general: if $f:A\hookrightarrow B$ is injective and multiplicative and $B$ is associative, then $f((ab)c-a(bc))=0$ forces every associator in $A$ to vanish. The repository retains nonzero native associators, so that full embedding is impossible. This does not forbid linear representations, smaller associative slices, or different ternary structures. The older ordinary-derivation obstruction must not be extended to a larger ternary envelope without a new argument. [TwoTierAssociatorOperatorAlgebra:1–1104](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/TwoTierAssociatorOperatorAlgebra.java#L1-L1104) [FullTwoTierDerivationAlgebra:1–1044](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/FullTwoTierDerivationAlgebra.java#L1-L1044)

The path records distinguish actual finite tensor actions from early four-valued bridges. A superseded statement that no such action exists is historical, whereas the full multiplicative-embedding obstruction remains valid. This is an example of preserving a negative theorem without freezing all subsequent mathematics.

# 12. Source geometries and nine-path architecture

CDT denotes causal dynamical triangulations; its finite data include simplices, foliation/time labels, incidence, face transports and specified metrics. CST is the causal-set-theory route, represented by finite partial orders, links, intervals and incidence operators. CFS is the causal-fermion-system route, represented in finite models by self-adjoint operators, spectral weights, measures and constraints. These meanings are supported by the author documents and the executable finite carriers. None of the finite carriers alone is the full continuum theory. [FiniteCausalTriangulation:1–373](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/FiniteCausalTriangulation.java#L1-L373) [FiniteCausalSet:1–850](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/FiniteCausalSet.java#L1-L850) [FiniteCausalFermionSystem:1–964](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/FiniteCausalFermionSystem.java#L1-L964)

| Source | DA/O | Two-Tier | EJP |
|---|---|---|---|
| CDT | P1 | P4 | P7 |
| CST | P2 | P5 | P8 |
| CFS | P3 | P6 | P9 |

The following nine dossiers keep their sources and terminal limitations independent. “Finite exact” means that a mathematical construction exists on the specified carrier, not that every physical dependency has been derived. Historical path ledgers are dated evidence inside the current source tree; their age is not concealed by the current commit identifier.

![Architecture matrix, not an equivalence theorem.](figures/nine_path_matrix.png)

# 13. Path P1 — CDT / DA/O

**Mathematical status: `FINITE_EXACT + CONDITIONAL_PROVED; PHYSICAL_UNRESOLVED`.**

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


Pinned historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CDT_DAO/PATH_STATUS.md

# 14. Path P2 — CST / DA/O

**Mathematical status: `FINITE_EXACT; OBSTRUCTED[faithful incidence map]; PHYSICAL_UNRESOLVED`.**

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


Pinned historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CST_DAO/PATH_STATUS.md

# 15. Path P3 — CFS / DA/O

**Mathematical status: `FINITE_EXACT[Pauli map]; UNDERDETERMINED[selection]; PHYSICAL_UNRESOLVED`.**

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


Pinned historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CFS_DAO/PATH_STATUS.md

# 16. Path P4 — CDT / Two-Tier

**Mathematical status: `FINITE_EXACT[operator/selector]; OBSTRUCTED[full embedding]; PHYSICAL_UNRESOLVED`.**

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


Pinned historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CDT_TWOTIER/PATH_STATUS.md

# 17. Path P5 — CST / Two-Tier

**Mathematical status: `FINITE_CONTROL + DECLARED_INPUT; OBSTRUCTED[full embedding]; PHYSICAL_UNRESOLVED`.**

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


Pinned historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CST_TWOTIER/PATH_STATUS.md

# 18. Path P6 — CFS / Two-Tier

**Mathematical status: `FINITE_EXACT[Pauli operator map]; FROZEN/HISTORICAL; PHYSICAL_UNRESOLVED`.**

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


Pinned historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CFS_TWOTIER/PATH_STATUS.md

# 19. Path P7 — CDT / EJP

**Mathematical status: `FINITE_EXACT + CONDITIONAL_PROVED; LOCAL_SM_DERIVED_OVER[B89_scoped + e_A1 + o]; PHYSICAL_UNRESOLVED`.**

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


Pinned historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CDT_EJP/PATH_STATUS.md

# 20. Path P8 — CST / EJP

**Mathematical status: `FINITE_EXACT[fibres/maps]; UNDERDETERMINED[selector]; PHYSICAL_UNRESOLVED`.**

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


Pinned historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CST_EJP/PATH_STATUS.md

# 21. Path P9 — CFS / EJP

**Mathematical status: `FINITE_EXACT[Jordan embeddings]; UNDERDETERMINED[unit/minimizer]; PHYSICAL_UNRESOLVED`.**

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


Pinned historical path ledger: https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/docs/derivations/CFS_EJP/PATH_STATUS.md

# 22. Cross-path equivalence and non-transfer

The pointwise section pair over a finite base $B$ is $V\otimes K^B$. For base matrices $A,B_-$ on the two grades, its homomorphism condition contains

$$A_{xv}(B_-)_{xw}A_{xu}=\delta_{v=w=u}A_{xv}.$$

This follows by inserting three sections supported at individual base vertices. It is implemented as a complete coefficient check. Permutation/restriction pullbacks can preserve the pair, whereas averages and multi-link sums generally do not. Thus an ordinary linear source operator is not automatically a Jordan-pair map. [Session69CausalJordanPaths:12–60](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session69CausalJordanPaths.java#L12-L60)

An identity on the internal DA/O factor establishes only that identity. It supplies no map between a CDT cochain Dirac operator and a CST retarded operator. Similarly, a CFS embedding into Albert coordinates does not identify its minimizing measure with a P7 local event. The comparison matrix uses `IMPORTED_PROVED_MAP` only for the structure actually preserved. Physical equivalence of P1–P9 is not established.

![Source geometries and separate path dependencies; physical completion is not transferred.](figures/nine_path_dependencies.png)

# 23. Jordan-to-Clifford and representation bridges

The S110 bridge starts from the actual bi-Cayley pair and a pure vacuum. Its annihilator $L$ has dimension five. It constructs an isotropic dual creation frame $R$ normalized by $L^TFR=I$ and $R^TFR=0$, then evaluates the 32 creation monomials on that vacuum. The even and odd column maps each have rank 16. Every actual Clifford generator is checked against both chiral maps. This is stronger than matching dimensions. [Session110JordanBridge:10–24](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110JordanBridge.java#L10-L24)

The opposite pair grade is identified through a nondegenerate bilinear trace pairing; $\kappa$ is not substituted for this duality. A chosen ordered determinant section trivializes a line that need not be canonically trivial on every source. S116 Fock comparisons remain local and choice-relative. A correct module isomorphism does not, on its own, provide an eligible physical field functor or a global spin structure. [Session110Polarization:1–82](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Polarization.java#L1-L82) [Session116Fock:6–36](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116Fock.java#L6-L36)

# 24. D5/A2, generated quotients and centralizers

S106 constructs a quotient using an admitted external parabolic and compares it with the existing Clifford/local module. The resulting coefficient multiplicities are generated from that quotient; they are not all native source selections. S110–S111 add actual graded-map and centralizer computations rather than a new exceptional-type census. [Session106Parabolic:1–103](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Parabolic.java#L1-L103) [Session106Generated:1–49](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Generated.java#L1-L49) [Session110Centralizer:1–26](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Centralizer.java#L1-L26)

Fixing a D5 action does not fix every central component of its embedding. S110 retains the full central-image parameters and checks necessary and sufficient bracket equations. A normalization derived from actual brackets must not be replaced by a convenient scalar chosen to fit a target. A successful external extension is therefore `CONDITIONAL_PROVED` at the map level. It does not close AD-229's native induction problem or prove a physical three-family origin. [Session110Graded:98–110](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session110Graded.java#L98-L110) [Session111Equivalence:1–69](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session111Equivalence.java#L1-L69)



| Carrier | Field / dimension | Mathematical content | Physical boundary |
|---|---|---|---|
| Albert | Q; 27 | Hermitian octonion matrices | not a spacetime field |
| bi-Cayley | K; 16 | exceptional Jordan pair | marking / real form required |
| S⁺ | K; 16 | even exterior algebra on five directions | Lorentz equipment required |
| Hom(W,S⁺) | K; 16r | actual cyclic source module | r is not generations without a theorem |
| S120 field | K; nq | all odd coefficient slots | q and equipment supplied |

# 25. Source interaction, selection and reduction: S105–S115

S105 provides typed access to conditional theorem infrastructure. S106 supplies forms, line equations, coefficient arrows, generated quotients and descent on supplied presentations. S107 separates full fixed-lift first-order operators from later scalar reductions and includes exact law-frame naturality. S108 expands accepted family orbit factors and carries locus descent; it does not repeatedly solve a different kernel under the same name. [Session107OperatorFamily:1–106](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107OperatorFamily.java#L1-L106) [Session108FamilyFluctuations:1–69](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session108FamilyFluctuations.java#L1-L69)

S109 constructs cochain incidence, central support and source multiplicity. S110 adds polarization, normal/deformation sequences, the Jordan bridge and graded maps. S111–S112 classify interaction/reduction and target-free source flags or diagnostic Clifford channels. S113 classifies allowed local operators on equipped fields. S114–S115 build source-pair modules, labelled factorization fibres and actual semilinear/equipped arrows. Each is a distinct mathematical object, not a new physical adoption. [Session109CentralSupport:1–24](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session109CentralSupport.java#L1-L24) [Session112SourceFlag:1–109](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session112SourceFlag.java#L1-L109) [Session114FactorizationFibres:1–52](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session114FactorizationFibres.java#L1-L52) [Session115SemilinearTail:1–76](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session115SemilinearTail.java#L1-L76)

The supplement records every recent class in these groups with its contract and entry points. A diagnostic envelope contains possible coefficients; it is not itself an admissible physical interaction space. A field-count filter would reverse the logic of derivation.

# 26. Lorentz and spacetime structures

`Session113Lorentz` is explicitly a Lorentzian dictionary and conditional associated-field construction, not a source-to-spacetime functor. S116 combines internal Clifford10 with supplied Lorentz4 data. Its fourteen generators use $\gamma_{10}\otimes1$ and $\Gamma_{10}\otimes\gamma_L$, giving an equipped Spin$(11,3)$ comparison. A positive total half branches as $(16,2_L)+(\overline{16},2_R)$. This is not a four-dimensional Majorana–Weyl spinor. [Session113Lorentz:1–45](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session113Lorentz.java#L1-L45) [Session116D7:25–39](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116D7.java#L25-L39)

The source-compatible Clifford comparison explicitly changes an intertwiner to reconcile two real structures. It does not prove that the old real structures were equal. The pointwise first-jet operator requires supplied gauge and spin connections and four derivatives in an orthonormal frame. It is not a global $D_{\mathrm{CDT}}$, a closed PDE domain or a theorem deriving Lorentz signature from saturation. [Session116SourceClifford:32–61](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session116SourceClifford.java#L32-L61)

# 27. Full finite fermionic action: S120

Let $n$ be the actual number of source labels and $q>0$ the supplied coefficient dimension. The off-shell odd carrier has $nq$ generators. At label $v$, $J_v\psi=M_v\bar\psi$ satisfies $M_v\bar M_v=\pm I$; $G_v$ is Hermitian and obeys $M_v^\dagger G_vM_v=\bar G_v$. Local inclusion frames $X_v$ are invertible. Nonlocal blocks $D_{vw}$ are allowed. [Session120SourceFermionAction:20–45](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120SourceFermionAction.java#L20-L45)

The implementation exactly uses

$$B_{vw}=M_v^\dagger G_vD_{vw},\qquad H_{vw}=\alpha(B_{vw}-B_{wv}^{T}),$$
$$S_F=\tfrac12\sum_{v,w}\psi_v^TH_{vw}\psi_w=\alpha\sum_{v,w}\psi_v^TB_{vw}\psi_w.$$

The transpose, rather than an adjoint, in the alternating Hessian follows from independent Grassmann generators. The adjoint is already in $B$. Profile pullback is a congruence by the actual moving inclusion, not compression of $D$ alone. The code computes separate $D$- and $J$-leakage, so the action can pull back even when neither operator restricts. [Session120SourceFermionAction:55–102](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120SourceFermionAction.java#L55-L102)

S120 singular descent retains null-normal multipliers during partial elimination. Neither an operator kernel nor an invisible scalar direction is silently deleted from the off-shell field space. [Session120SingularFermionDescent:1–74](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120SingularFermionDescent.java#L1-L74) [Session120ScalarActionRadical:1–64](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session120ScalarActionRadical.java#L1-L64)

![From raw labels to module and equipped action; rank is not automatically generation count.](figures/source_to_module.png)

# 28. Local Standard Model algebra and module

The bi-Cayley chain defines a compact inner algebra, a first trace/ray stabilizer and a second Peirce-trace/ray stabilizer. Its local final algebra is represented as $\mathfrak{su}(3)\oplus\mathfrak{su}(2)\oplus\mathfrak u(1)$ under the stated selected/marked-pair hypotheses. Joint Peirce projectors give six inequivalent sectors of dimensions $1,1,2,3,3,6$, summing to 16. Center eigenvalues supply the hypercharge ratios; a particle naming convention is a later identification. [BiCayleyStandardModelChain:10–20](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/BiCayleyStandardModelChain.java#L10-L20) [BiCayleyStandardModelChain:141–212](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/BiCayleyStandardModelChain.java#L141-L212)

The P7 local terminal remains scoped to `B89_scoped + e_A1 + o`. An actual source edge, its orientation and the algebraic reading of its marking are hypotheses. S122 shows that preserving two raw nonorthogonal source rays need not give the old marked representation. This qualifies the source interpretation of the local result without erasing its exact algebraic content.

The represented central-kernel computation can establish a $\mathbb Z_6$ quotient for its specified compact representation and integral circle. It does not derive the physical global bundle, all allowed charges or a unique physical gauge group on an unconstructed spacetime. [BiCayleyStandardModelChain:213–240](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/BiCayleyStandardModelChain.java#L213-L238)

# 29. Chirality, hypercharge and anomaly conditions

The conventional left-Weyl labelling of the local 16-state module gives $(Q,u^c,d^c,L,e^c,\nu^c)$ with $6Y=(1,-4,2,-3,6,0)$ and dimensions $(6,3,3,2,1,1)$. The charge convention depends on orientation; it is not a new source orientation theorem. Exact weighted sums give $\operatorname{Tr}Y=\operatorname{Tr}Y^3=0$. Mixed nonabelian traces require the actual represented generators, not just this dimension table.

S121 computes more general same-representation tensors

$$\ell_a=\operatorname{Tr}(\Gamma T_a),\qquad A_{abc}=\operatorname{Tr}(\Gamma T_a\{T_b,T_c\}).$$

The supplied complex-linear grading obeys $\Gamma^2=I$ and commutes with every computed generator. Ward identities and symmetry of the cubic tensor are checked algebraically. A vanishing local trace tensor is not a theorem about global anomalies, Pfaffian factors, boundary inflow or non-Spin backgrounds. [Session121GradedAnomalies:6–38](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session121GradedAnomalies.java#L6-L38)

An earlier representation-specific extension argument is present in S107 and must be assessed under its own ordinary-Spin and connected-quotient hypotheses. It is not a consequence of the S121 local test, nor a global theorem for every candidate representation. [Session107GlobalAnomaly:1–35](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107GlobalAnomaly.java#L1-L35)

# 30. Family origin and generation count

S118 is a genuine source-generated construction. Given original spinor labels $p_v\in S^+$, put $W=\operatorname{span}\{p_v\}$ and $r=\dim W$. Row relations and pivot retractions identify the cyclic module with $\operatorname{Hom}(W,S^+)$. Its multiplicity is computed rather than requested. Its label evaluation uses the actual profile inclusion. [Session118GeneratedSource:6–45](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session118GeneratedSource.java#L6-L45)

That theorem does not identify $r$ with physical generations. The fixed sixteen-source catalogue has ranks that vary; the CX-LINE4 reference has rank two. Other counts—parabolic multiplicity, source components, kernel dimension and spectral index—are different invariants. A Cartan-labelled triplication or a one-line-per-star correspondence cannot replace a theorem selecting three equivalent eligible physical families.

The frame-dependent history carrier and absence of a common family factor remain separate from finite arrow naturality. The family terminal `UNDERDETERMINED[C_ext ∪ C_label]` is not closed by a favourable exported rank-three example. AD-229 forbids importing the missing induction from an externally selected E8 target. [Session109SourceMultiplicity:1–68](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session109SourceMultiplicity.java#L1-L68) [Session117CartanFamily:1–44](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session117CartanFamily.java#L1-L44)

# 31. Scalar/Higgs content and historical audit

The repository contains both useful scalar mathematics and misleading older placeholders. `HiggsRepresentationDerivation` returns `true` without computing its three advertised predicates. `HiggsSymmetryBreaking.getVacuumManifold` returns an empty list. These bodies are `QUARANTINED`, not Higgs theorems. The similarly named `DAOHiggsDirectionDerivation` does perform a rank-span test, a commutator test and membership in a supplied metric-skew span, but it requires an actual supplied Dirac operator. Its commutator image is not the complete spectral-triple fluctuation space. [HiggsRepresentationDerivation:31–56](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/HiggsRepresentationDerivation.java#L31-L56) [HiggsSymmetryBreaking:27–34](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/HiggsSymmetryBreaking.java#L27-L34) [DAOHiggsDirectionDerivation:38–85](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/DAOHiggsDirectionDerivation.java#L38-L85)

The separate `mathematics/numbers/HiggsSectorDerivation.java` lies outside `groupimp/src/main/java` and is not production evidence merely because it exists. Later scalar-orbit and colour-fixed-module constructions are actual operations. They distinguish a representation, an invariant ring and a supplied nonzero doublet from a selected physical potential or vacuum. [HiggsSectorDerivation:1–87](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/mathematics/numbers/HiggsSectorDerivation.java#L1-L87) [Session106Scalar:1–39](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session106Scalar.java#L1-L39) [Session107ScalarOrbit:1–37](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session107ScalarOrbit.java#L1-L37)

Historical P1 records include multiple native doublets and degenerate spectral minima in a specified class. Those obstructions cannot be repaired by renaming one finite minimum “electroweak symmetry breaking”. A full Higgs potential, its admissible parameters and vacuum selection remain obligations.

# 32. Kinetic and gauge dynamics

`GaugeDynamicsAnalysis.deriveConnection` and `computeCurvature` return empty lists; `constructKineticTerm` returns a zero $1\times1$ matrix; `getCouplingConstant` returns one without derivation. These are not finite confirmations of physical dynamics. [GaugeDynamicsAnalysis:29–72](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/numbers/GaugeDynamicsAnalysis.java#L29-L72)

Other classes contain real finite dynamics: CDT curvature quadratic forms, holonomy-dependent fold frustration, canonical running-vacuum equations and first-jet kinetic covariance. Their hypotheses differ. `RunningVacuumDynamics` reconstructs a supplied phenomenological ansatz and audits dimensions; it does not derive all coefficients from the Jordan structure. The fold-transport negative result is scoped to the tested transport-compatible class and slabs. [RunningVacuumDynamics:11–36](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/RunningVacuumDynamics.java#L11-L36) [FoldTransportDynamics:8–38](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/topology/FoldTransportDynamics.java#L8-L38)

The label-edge fold-transport connection no-go remains `CONNECTION_NO_GO_SCOPED[label-edge fold transport]`. S122 supplied graph links are a different equipped construction. They are not a relabelled proof that the old missing physical connection has become native. Exact finite spectral moments are likewise not heat-kernel asymptotics or a continuum Yang–Mills action.

# 33. Source domains and variational descent: S117–S119

S117 constructs Fourier/fold maps in a source-conditional domain. S118 generates a cyclic source module and its actual arrow image. S119 tests preservation of that domain rather than confusing compression with restriction. If $I$ is an inclusion, $R I=1$ and $P=IR$, an operator $D$ restricts precisely when

$$(1-P)DI=0;\qquad D_{\mathrm{red}}=RDI.$$

Without the zero-leakage equation, $RDI$ is only a compression. This distinction is enforced by the `restrict` guard. [Session117FoldDescent:1–89](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session117FoldDescent.java#L1-L89) [Session118SourceDescent:1–129](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session118SourceDescent.java#L1-L129) [Session119SourceDomain:96–119](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session119SourceDomain.java#L96-L119)

A quadratic action can nevertheless be pulled back along $I$ even if $D$ leaks. Stationary elimination has stronger conditions, especially when the normal block is singular. S119 finite jets store derivatives, so their differentiation shift has no factorial multiplier and reverses parity. None of these facts constructs a global Hilbert domain, proves physical admission of the profile subspace or turns normal zero modes into the only off-shell fields. [Session119VariationalDescent:1–127](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session119VariationalDescent.java#L1-L127) [Session119SourceFoldJets:1–72](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session119SourceFoldJets.java#L1-L72)

# 34. Same-object action symmetry: S121

The simultaneous symmetry calculation uses the same S120 affine odd action, all supplied real scalars, their kinetic matrix and the complete polynomial potential. Its ambient real dimension is $2nq^2+s^2$: real and imaginary parts of each local complex generator plus real scalar mixing. It solves the full coefficient equations, not a requested Lie-algebra type. [Session121ActionSymmetry:7–36](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session121ActionSymmetry.java#L7-L36)

The action-only kernel imposes invariance of the base/affine odd Hessians, scalar kinetics and potential. The strict kernel additionally imposes $D$, $J$, pairing and profile compatibility. For example, $X^TH_0+H_0X=0$, $X^\dagger G+GX=0$ and $M\bar X-XM=0$ are different equations. Closure, brackets, Jacobi and an invariant trace form are computed on the accepted strict kernel. A positive invariant form is a compact-type certificate in this representation, not a physical gauging law. [Session121ActionSymmetry:39–101](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session121ActionSymmetry.java#L39-L89)

These are infinitesimal linear symmetries. Integrating their connected matrix group requires the appropriate real/complex extension. Identifying the full finite symmetry group, including disconnected parts, is a separate task; it must not be inferred solely from the Lie kernel.

# 35. S122 overlap, graph Wilson and native isotropy

## 35.1 Certified sign and overlap

On the actual full finite source let $H_W=\gamma(D_W-mI)$ be $G$-self-adjoint, with $G>0$, $\gamma^2=I$ and $\gamma^\sharp=\gamma$. A rational polynomial certificate gives $\epsilon=p(H_W)$. The implementation requires

$$\epsilon^2=I,\quad\epsilon^\dagger G=G\epsilon,\quad[H_W,\epsilon]=0,\quad GH_W\epsilon>0.$$

Similarity by $G^{1/2}$ makes $H_W$ Hermitian. Commuting self-adjoint involution $\epsilon$ is diagonalizable on every spectral subspace, and positivity forces its eigenvalue to be the sign of the nonzero $H_W$ eigenvalue. Thus it is the unique spectral sign. Failure of one rational polynomial certificate does not prove absence of the spectral sign or an overlap operator. [Session122OverlapSource:40–54](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122OverlapSource.java#L40-L54)

For $a>0$, $D=(I+\gamma\epsilon)/a$ and $\widehat\gamma=\gamma(I-aD)=-\epsilon$ satisfy

$$\gamma D+D\gamma=aD\gamma D,\qquad D^\sharp=\gamma D\gamma,$$
$$\widehat\gamma^2=I,\quad D\widehat\gamma=-\gamma D,\quad[D,D^\sharp]=0.$$

These follow by multiplying involutions; ordinary anticommutation is not substituted for the GW identity. Domain grading $\widehat\gamma$ and codomain grading $\gamma$ differ. The finite index is

$$\frac{\operatorname{Tr}\gamma-\operatorname{Tr}\epsilon}{2}=\operatorname{Tr}\!\left[\gamma\left(I-\frac{aD}{2}\right)\right]=\operatorname{Tr}(\gamma|_{\ker D}).$$

The last equality follows from normal spectral decomposition; only zero modes contribute. It is not a derived physical generation count. The actual action is reconstructed using S120's $M^\dagger GD$, with the same parents; coordinate naturality moves all equipment. [Session122OverlapSource:55–99](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122OverlapSource.java#L55-L97)

## 35.2 Source-graph Wilson construction

For supplied isometric links $U_e:K^q_t\to K^q_s$, positive weights $w_e$, endpoint metrics and compatible gradings, define

$$(B\psi)_e=\psi_s-U_e\psi_t,\quad W_e=w_eG_s,\quad L=G^{-1}B^\dagger WB.$$

The odd coefficient $C_e$ is $G_s$-self-adjoint and anticommutes with $\gamma_s$. The actual forward block is $Q_{st}\mathrel{+}=w_eC_eU_e$ and the reverse block is $Q_{ts}\mathrel{+}=-(w_eC_eU_e)^\sharp$, with endpoint metrics in the adjoint. Consequently $Q^\sharp=-Q$, $\{Q,\gamma\}=0$, $L^\sharp=L$, $[L,\gamma]=0$ and $\langle\psi,L\psi\rangle_G=\lVert B\psi\rVert_W^2\ge0$. Set $D_W=Q+rL$, $r\ge0$. [Session122ConnectionWilson:21–42](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L21-L42) [Session122ConnectionWilson:61–77](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L61-L77)

With $R=rL-mI$ one must retain

$$H_W^2=(R-Q)(R+Q)=R^2-Q^2+[R,Q].$$

No commutativity of $L$ and $Q$ is assumed. A spanning forest expresses parallel sections as $E z$ in root variables. All residual edge holonomies give equations $Zz=0$, so $\ker L=\ker B=E\ker Z$. Parallel endomorphisms are simultaneous commutants of these supplied holonomies, not automatically a physical gauge algebra. [Session122ConnectionWilson:78–115](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L78-L115) [Session122ConnectionWilson:126–129](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122ConnectionWilson.java#L126-L127)

## 35.3 Native point/ray/span isotropy

Unlike supplied graph links, the native construction uses the original pure-spinor labels and original 45 compact D5 generators. It computes

$$\mathfrak g_p=\{X:Xp_v=0\},\quad\mathfrak g_r=\{X:Xp_v\in Kp_v\},\quad\mathfrak g_W=\{X:XW\subset W\}.$$

The ray condition is equivalent to preserving each pure-spinor annihilator projector in the vector representation. Ray characters satisfy $Xp_v=i\lambda_v(X)p_v$ and $\ker\lambda=\mathfrak g_p$; nonorthogonal labels have equal characters. Their rank is bounded by Gram-graph components, not source-graph components. [Session122NativeIsotropy:26–45](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java#L26-L45)

On $\operatorname{Hom}(W,S^+)$ the induced action is $L_X(C)=XC-CX_W$, not the old left-only action. Its trace is $-16\operatorname{Tr}_W X_W$. For CX-LINE4, point/ray/span dimensions are $11/12/15$. On its first edge, raw, orthogonal-ray and marked dimensions are $12/13/12$, with intersection 11. The raw and marked centers satisfy

$$\frac{\operatorname{Tr}Z^4}{(\operatorname{Tr}Z^2)^2}=\frac7{48}\ne\frac{19}{120}.$$

This invariant survives representation-basis changes and nonzero center rescaling, proving inequivalence of these represented candidates. It does not prohibit every other physical gauge reading or select one as nature's gauge group. [Session122NativeIsotropy:47–50](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java#L47-L50) [Session122NativeIsotropy:66–79](https://github.com/rakovpublic/algebraphysicsflows/blob/b5a6450dc4cd123c876fe92e3cc0b2163e0c4711/groupimp/src/main/java/mathematics/jordan/Session122NativeIsotropy.java#L66-L79)

# 36. What is actually derived

The strongest source-supported achievements are exact algebraic carriers, structure tensors and maps; a conditional local Standard Model algebra/module chain; actual source-generated cyclic modules; full finite action pullbacks and compatibility diagnostics; and finite equipped overlap/Wilson constructions with independent coefficient replay. Selected universal consequences have explicit proofs in the supplement. The native raw-versus-marked representation distinction is a positive exact result, not merely a report that work is missing.

These results have different domains. Shared Jordan identities apply wherever the same certified pair is used. P7's selected local chain does not become a P8 or P9 source theorem without a preserving map. Generic S120–S122 equipment can be used on an admitted source object without proving that each of the nine geometries canonically supplies that equipment.

The physical terminal remains `UNRESOLVED_ACTUAL_SOURCE[PHYSICAL_GEOMETRY_WILSON_DOMAIN_FIELDS_J_GLOBAL_SOURCE_COMPARISON]`. Historical STRICT, SPLIT_ALL, LOCAL and CASCADE terminals are retained in the status register as separate scoped statements, not collapsed into a percentage of “Standard Model derived”.

# 37. Governing decisions and unresolved obligations

The effective carried-forward answers are AD-224 “YES — retain the default”; AD-225 “SOURCE_CONDITIONAL”; AD-226 “SEQUENTIAL CORE RETAINED”; AD-227 “FIXED-ATLAS RECONCILIATION REQUIRED”; AD-228 “REPORT BOTH; ADOPT NEITHER”; AD-229 “NO IMPORTED E8 INDUCTION”. AD-230–237 deny premature update-law, spectral-flag, universal-transporter and metric/tensor adoption while authorizing controlled, independently justified revision. The exact decision text and scopes are reproduced in the supplement from the committed S120 execution ledger.

AD-150 remains at fixed $(A,J)$: adding $D$ to an irreducibility test does not repair a factorized invariant-family-line obstruction at the original stage. Completed-S-only equipment elimination is unproved. Conditional cascade premises are not newly adopted physical laws. No newer allocation of AD-238 was found in the inspected current decision material; that is a bounded source statement, not an assertion about unseen communications.

Outstanding physical obligations include a global source spacetime/domain, a source-selected connection/Wilson operator and real structure, a Lorentz-compatible eligible field functor, physical three-family origin, the full scalar potential/vacuum, Yukawa/flavour selection, global anomaly consistency and the continuum quantum field theory. They are not all one missing arrow.



| Obligation | Status | Missing result |
|---|---|---|
| Physical geometry / global domain | UNDERDETERMINED | native field/domain functor and admissibility |
| Physical gauge connection | OBSTRUCTED / DECLARED_INPUT | independently proved mechanism beyond scoped no-go |
| Three generations | UNDERDETERMINED | physical family-selection theorem |
| Higgs / flavour | CONDITIONAL / OPEN | potential, vacuum, Yukawa coefficients |
| Continuum QFT | OPEN | limiting theory and quantum consistency |

# 38. Falsifiability and discriminating tests

A mathematical reconstruction is falsifiable by exact counterexamples and provenance failures. Useful next tests ask whether a proposed source arrow preserves the same structure, whether a stabilizer uses the raw or marked source object, whether its full representation has the advertised center character, and whether action congruence survives a nonunitary moving frame. Wrong-sign spectral certificates and forged equal-dimensional representations should be rejected rather than projected into an accepted answer.

Physical falsifiability requires additional independently specified predictions, domains and observables. The present finite identities alone do not predict measured masses or family count. A proposed dynamics becomes testable only after its parameters and admissibility rules are fixed without fitting its desired algebraic output. Failure of one scoped construction is evidence against that construction, not a proof that no future CCDR completion can work.

# 39. Verification, source recovery and limitations

Fresh independent Python replay of the pinned committed overlap export reproduces 287 matrix equalities, 25,760 entries and 585 assertions. The graph-Wilson replay reproduces 967 equalities, 19,232 entries and 1,442 assertions. The native-isotropy replay reproduces 1,781 equalities, 74,111 entries and 34,764 assertions, with nine corruptions rejected. Separate overlap and connection checks reject 14 and 17 corruptions respectively. These numbers are not summed: later replays reuse earlier arithmetic and controls.

Historical focused Java receipts report overlap tests and 110 regressions, a continuation1 29-test pass and a continuation2 18-test pass. They are not fresh Maven runs. Java and Maven are absent here; the whole module, CI, Lean and Java8 runtime were not run. The prior full-module attempt timed out after 434 tests/46 classes at 1,800 seconds; its timeout and historical heap issue are not converted to success by focused passes.

CCDR v7.10 and Synthesis v3.9 were recovered from supplied DOCX files. Synthesis §21.2 describes a seven-stage computational chain, not an executed proof of every arrow. The named companion DOCX files and older TeX manuscript were not recovered as primary files in this run; their existence is not denied. Their prompt-reported statements remain unverified historical evidence. The semantic catalogue is broad but not an exhaustive proof audit. No venue-ready completeness claim is made.

# 40. Conclusion

The implementation supports a substantial programme of exact exceptional/Jordan algebra, conditional representation theory and finite source-action mathematics. It does not support the statement that CCDR has derived the complete physical Standard Model across nine equivalent routes. The nine paths have distinct geometry, maps and obstructions; EJP is an implemented pair foundation rather than a decorative exceptional-algebra label.

The mathematical advance is clearest when every arrow is kept at its actual level: construction, coefficient theorem, conditional embedding, finite replay or physical identification. Keeping these levels separate preserves both the positive results and the missing physics. This edition supplies readable bilingual documents and reproducible source records while explicitly leaving exhaustive semantic verification and unavailable toolchain checks open.

# Bibliographic and source conventions

[B1] J. C. Baez, “The Octonions”, *Bulletin of the American Mathematical Society* 39 (2002), 145–205, DOI 10.1090/S0273-0979-01-00934-X. OpenAlex records the online year as 2001; the journal issue is 2002.

[B2] N. Jacobson, *Structure and Representations of Jordan Algebras*, AMS Colloquium Publications 39, 1968, DOI 10.1090/coll/039.

[B3] O. Loos, *Jordan Pairs*, Lecture Notes in Mathematics 460, Springer, 1975, DOI 10.1007/BFb0080843.

[B4] P. H. Ginsparg and K. G. Wilson, “A remnant of chiral symmetry on the lattice”, *Physical Review D* 25 (1982), 2649–2657, DOI 10.1103/PhysRevD.25.2649.

[B5] H. Neuberger, “Exactly massless quarks on the lattice”, *Physics Letters B* 417 (1998), 141–144, DOI 10.1016/S0370-2693(97)01368-3.

[B6] Rakovskyi Dmytro, *CCDR v7.10*, supplied DOCX, §§1.1–1.2, 3 and 3.7. [B7] Rakovskyi Dmytro, *Synthesis v3.9*, supplied DOCX, §§21.2 and 21.9. These are versioned author manuscripts, not verified external publications. File hashes and primary-source recovery limits are in `SOURCE_MANIFEST.json` and `REPRODUCTION.md`.

All implementation links are pinned to the stated source commit and line ranges. A pinned document link proves provenance, not independent verification of its contents. The bibliography is limited to checked metadata; no unverified foundational citation has been invented to fill a gap.
