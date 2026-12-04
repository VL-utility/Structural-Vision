# Formal result: rank-complete shared polynomial acquisition

## Finite-field construction

Fix one action \(a\). The original trace leaves an affine coefficient family
for each output coordinate. Let \(N_{a,1},\ldots,N_{a,k}\) be a basis of the
common coefficient nullspace. The commonality follows because every output
coordinate was fitted at the same input states and therefore uses the same
design matrix \(A_a\).

For newly acquired input states \(x_1,\ldots,x_m\), define the exact response
matrix

\[
R_a \in GF(p)^{m\times k},\qquad
(R_a)_{ij}=N_{a,j}(x_i).
\]

A nullspace coefficient vector \(c\in GF(p)^k\) changes the candidate law by
the response vector \(R_a c\). Thus \(R_a c=0\) means that this direction is
still invisible to every acquired query.

The acquisition is rank-complete exactly when

\[
\operatorname{rank}(R_a)=k.
\]

Equivalently, the linear map \(c\mapsto R_a c\) is injective, so

\[
\ker(R_a)=\{0\}.
\]

For each output coordinate \(\ell\), the newly returned transition value is
the original candidate's prediction plus the evaluation of its nullspace
direction. Subtracting the original prediction gives the same response
operator \(R_a\) applied to that coordinate's own coefficient vector.
Consequently every coordinate's nullspace coefficient is uniquely determined
by the observations. The acquired successor vector contains every output
coordinate, so one action/state acquisition supplies a row to all coordinates
at once.

## Lean formalization

formal/VLObserver/PolynomialAcquisition.lean encodes the response map
abstractly, without importing a matrix or finite-field library. The exact
finite-field implementation constructs the concrete map \(c\mapsto R_a c\);
the formal kernel proves the identifiability consequence for any such map
provided with a left-inverse certificate.

The central contract is RankCompleteResponse. Its recoverResponse field is
the certificate that the response vector determines its coefficient vector.
The library proves:

1. RankCompleteResponse.response_injective: a left-invertible response map
   is injective.
2. RankCompleteResponse.kernel_eq_zero: only the distinguished zero
   coefficient can have the same response as that zero coefficient.
3. fullColumnRank_iff_leftInverse: for an inhabited coefficient type,
   injectivity is equivalent to existence of a left inverse.
4. SharedPolynomialAcquisition.coordinateResponse_injective: when all
   output coordinates use the same acquired response operator, each
   coordinate inherits injectivity.
5. SharedPolynomialAcquisition.identifies_every_output_coordinate: equal
   acquired responses imply equal nullspace coefficient vectors for every
   output coordinate.

The full-column-rank convention is the standard linear-map characterization
of rank \(k\) for a \(k\)-column matrix. The file formalizes the algebraic
consequence and the shared-coordinate argument. It does not reimplement
Gaussian elimination or formally verify the Python RREF routine; the latter
remains tested by the exact finite-field Python implementation and its
independent replay.

## Constructive pivot-row decoder

For a rank-complete response matrix R in GF(p)^(m x k), the planner now
exports an explicit decoder rather than only the rank value. It finds
independent rows by computing pivot columns of R^T. Let the selected row
indices be i_1,...,i_k, and let B in GF(p)^(k x k) be the corresponding
square submatrix. Since these rows are independent, B is invertible. If P_I
selects those rows, the planner constructs

    L = B^(-1) P_I in GF(p)^(k x m),      L R = I_k.

The exported certificate contains the pivot row indices, their acquisition
names, and every entry of L. The implementation verifies both B^(-1) B = I_k
and L R = I_k with exact prime-field matrix multiplication before accepting
the certificate. The decoder for an acquired response y = R c is therefore
L y = c. Non-pivot observations are not needed for identifiability once the
selected square subsystem is invertible.

The Lean module adds `PivotRowResponseCertificate`. Its pivot-index map is
injective, and its square-subsystem decoder reconstructs every coefficient.
`toRankCompleteResponse` extends that decoder to the full response by
restricting observations to the selected pivot rows. Lean proves that this
extension is injective and that the pivot-restricted response is injective.

The arithmetic boundary is deliberately explicit: Lean verifies the
logical consequence of a valid pivot decoder, but does not yet derive the
inverse matrix from the serialized modular entries or prove the Python RREF
algorithm. The Python planner computes and independently replays those exact
identities. A future formal arithmetic layer can replace this trusted
certificate boundary without changing the identifiability theorem.

## Evidence boundary

The theorem says nothing about whether caller-supplied successor vectors
were genuinely measured by physical hardware. That is the separate evidence
and provenance boundary of the observation-reconciliation layer.

## Active experiment discovery

The scalable weighted acquisition and full-carrier polynomial insight engines are documented in [polynomial-insight-engine.md](polynomial-insight-engine.md). They build on the response-matrix and pivot-decoder results above, expose the unresolved polynomial modes at each step, and use exact weighted linear-matroid greedy selection over the declared candidate set.
