/-
  Exact rank-complete acquisition for polynomial transition identification.

  A coefficient vector describes one direction in the ambiguity/nullspace
  family left by the original trace. Its response is the vector of evaluations
  at the newly acquired input states. In finite-field linear algebra this
  response operator is the matrix map c ↦ R*c, where
  R[i,j] = N_j(x_i).

  Full column rank (rank k for k nullspace directions) is characterized by
  injectivity of that response map. A left inverse is a constructive
  certificate of the same property. This file proves the identifiability
  consequence and the sharing result across output coordinates.
-/

namespace VLObserver

universe u v w x

/-- The response map of a finite set of acquisition queries.

Coefficient is the parameter space of a nullspace combination and
Responses is the vector of its evaluations at the selected queries. The
field arithmetic used to construct this map is intentionally abstract here:
the theorem only needs the exact response map and a left-inverse certificate.
-/
structure RankCompleteResponse
    (Coefficient : Type u) (Responses : Type v) where
  response : Coefficient → Responses
  recover : Responses → Coefficient
  recoverResponse : ∀ coefficient,
    recover (response coefficient) = coefficient

namespace RankCompleteResponse

variable {Coefficient : Type u} {Responses : Type v}

/-- A left-invertible response map has full column rank: no two coefficient
vectors can produce the same acquired response vector. -/
theorem response_injective
    (certificate : RankCompleteResponse Coefficient Responses) :
    Function.Injective certificate.response := by
  intro left right sameResponse
  calc
    left = certificate.recover (certificate.response left) :=
      (certificate.recoverResponse left).symm
    _ = certificate.recover (certificate.response right) :=
      congrArg certificate.recover sameResponse
    _ = right := certificate.recoverResponse right

/-- The response kernel is trivial in the equality-based formulation: any
coefficient whose response equals the zero coefficient's response is zero.
The caller supplies the distinguished zero coefficient, so this theorem
does not impose an algebraic hierarchy on the parameter representation. -/
theorem kernel_eq_zero
    (certificate : RankCompleteResponse Coefficient Responses)
    (zeroCoefficient : Coefficient)
    (coefficient : Coefficient)
    (sameResponse :
      certificate.response coefficient =
        certificate.response zeroCoefficient) :
    coefficient = zeroCoefficient :=
  certificate.response_injective sameResponse

end RankCompleteResponse

/-- A pivot-row certificate records a selected set of distinct acquisition
rows and a decoder for the resulting square response. The response is stored
as its individual query coordinates, so restricting an observation to the
selected rows is an explicit operation.

The correctness field is the square-subsystem inverse contract: decoding the
selected rows of every response reconstructs the original coefficient. In
the Python finite-field realization, the decoder is materialized as the
left-inverse matrix L and checked by the exact identity L * R = I.
-/
structure PivotRowResponseCertificate
    (Scalar : Type u) (Coefficient : Type v)
    (QueryCount PivotCount : Nat) where
  response : Coefficient → Fin QueryCount → Scalar
  pivotRows : Fin PivotCount → Fin QueryCount
  pivotRowsInjective : Function.Injective pivotRows
  decodePivotRows : (Fin PivotCount → Scalar) → Coefficient
  decodePivotRows_correct : ∀ coefficient,
    decodePivotRows
      (fun pivot => response coefficient (pivotRows pivot)) = coefficient

namespace PivotRowResponseCertificate

variable {Scalar : Type u} {Coefficient : Type v}
variable {QueryCount PivotCount : Nat}

/-- A decoder for the selected square subsystem extends to a decoder for the
full acquired response by ignoring all non-pivot rows.
-/
def toRankCompleteResponse
    (certificate :
      PivotRowResponseCertificate Scalar Coefficient QueryCount PivotCount) :
    RankCompleteResponse Coefficient (Fin QueryCount → Scalar) where
  response := fun coefficient query =>
    certificate.response coefficient query
  recover := fun observations =>
    certificate.decodePivotRows
      (fun pivot => observations (certificate.pivotRows pivot))
  recoverResponse := by
    intro coefficient
    exact certificate.decodePivotRows_correct coefficient

/-- The full response is injective whenever its selected pivot rows admit an
exact decoder.
-/
theorem fullResponse_injective
    (certificate :
      PivotRowResponseCertificate Scalar Coefficient QueryCount PivotCount) :
    Function.Injective certificate.response :=
  certificate.toRankCompleteResponse.response_injective

/-- The pivot-restricted response is itself injective. -/
theorem pivotResponse_injective
    (certificate :
      PivotRowResponseCertificate Scalar Coefficient QueryCount PivotCount) :
    Function.Injective
      (fun coefficient pivot =>
        certificate.response coefficient (certificate.pivotRows pivot)) := by
  intro left right samePivotResponse
  calc
    left = certificate.decodePivotRows
        (fun pivot => certificate.response left (certificate.pivotRows pivot)) :=
      (certificate.decodePivotRows_correct left).symm
    _ = certificate.decodePivotRows
        (fun pivot => certificate.response right (certificate.pivotRows pivot)) :=
      congrArg certificate.decodePivotRows samePivotResponse
    _ = right := certificate.decodePivotRows_correct right

end PivotRowResponseCertificate

/-- For a coefficient-response map, full column rank means injectivity.

For a finite-field evaluation matrix R : GF(p)^(m×k), this is the standard
linear-map characterization of rank R = k: the only vector in the kernel
of c ↦ R*c is the zero vector.
-/
def hasFullColumnRank
    {Coefficient : Type u} {Responses : Type v}
    (response : Coefficient → Responses) : Prop :=
  Function.Injective response

/-- A left inverse implies full column rank. -/
theorem fullColumnRank_of_leftInverse
    {Coefficient : Type u} {Responses : Type v}
    (response : Coefficient → Responses)
    (recover : Responses → Coefficient)
    (recoverResponse : ∀ coefficient,
      recover (response coefficient) = coefficient) :
    hasFullColumnRank response := by
  intro left right sameResponse
  calc
    left = recover (response left) := (recoverResponse left).symm
    _ = recover (response right) := congrArg recover sameResponse
    _ = right := recoverResponse right

/-- Over any inhabited coefficient type, an injective response admits a
left inverse. Classical choice is used only to select a preimage when one
exists; values outside the image decode to the declared default coefficient.

For finite-dimensional vector spaces over a field, this is the abstract
split-monomorphism characterization of full column rank.
-/
noncomputable def leftInverseOfFullColumnRank
    {Coefficient : Type u} {Responses : Type v}
    [Inhabited Coefficient]
    (response : Coefficient → Responses)
    (fullRank : hasFullColumnRank response) :
    Responses → Coefficient := by
  classical
  exact fun observed =>
    if existsPreimage : ∃ coefficient, response coefficient = observed then
      Classical.choose existsPreimage
    else
      default

/-- The chosen left inverse exactly reconstructs every coefficient vector. -/
theorem leftInverseOfFullColumnRank_spec
    {Coefficient : Type u} {Responses : Type v}
    [Inhabited Coefficient]
    (response : Coefficient → Responses)
    (fullRank : hasFullColumnRank response)
    (coefficient : Coefficient) :
    leftInverseOfFullColumnRank response fullRank
      (response coefficient) = coefficient := by
  classical
  let existsPreimage : ∃ candidate, response candidate = response coefficient :=
    ⟨coefficient, rfl⟩
  have chosen_eq : Classical.choose existsPreimage = coefficient :=
    fullRank (Classical.choose_spec existsPreimage)
  simp [leftInverseOfFullColumnRank, existsPreimage, chosen_eq]

/-- Injectivity and existence of a left inverse are equivalent when the
coefficient space is inhabited. This gives the formal correspondence between
the full-column-rank condition and the acquisition recovery certificate. -/
theorem fullColumnRank_iff_leftInverse
    {Coefficient : Type u} {Responses : Type v}
    [Inhabited Coefficient]
    (response : Coefficient → Responses) :
    hasFullColumnRank response ↔
      ∃ recover : Responses → Coefficient,
        ∀ coefficient, recover (response coefficient) = coefficient := by
  constructor
  · intro fullRank
    exact ⟨leftInverseOfFullColumnRank response fullRank,
      leftInverseOfFullColumnRank_spec response fullRank⟩
  · rintro ⟨recover, recoverResponse⟩
    exact fullColumnRank_of_leftInverse response recover recoverResponse

/-- One shared acquisition set induces the same nullspace-response operator
for every output coordinate. coordinateResponse is the response of one
coordinate's nullspace coefficient vector; coordinateResponseUsesSharedRows
states that all coordinates evaluate those directions at the same acquired
input states, hence use the same matrix R.
-/
structure SharedPolynomialAcquisition
    (Coordinate : Type u) (Coefficient : Type v) (Responses : Type w) where
  commonResponse : RankCompleteResponse Coefficient Responses
  coordinateResponse : Coordinate → Coefficient → Responses
  coordinateResponseUsesSharedRows : ∀ coordinate coefficient,
    coordinateResponse coordinate coefficient =
      commonResponse.response coefficient

namespace SharedPolynomialAcquisition

variable {Coordinate : Type u}
variable {Coefficient : Type v}
variable {Responses : Type w}

/-- Every output coordinate inherits injectivity from the shared
rank-complete response operator. -/
theorem coordinateResponse_injective
    (acquisition :
      SharedPolynomialAcquisition Coordinate Coefficient Responses)
    (coordinate : Coordinate) :
    Function.Injective (acquisition.coordinateResponse coordinate) := by
  intro left right sameObserved
  apply acquisition.commonResponse.response_injective
  calc
    acquisition.commonResponse.response left =
        acquisition.coordinateResponse coordinate left :=
      (acquisition.coordinateResponseUsesSharedRows coordinate left).symm
    _ = acquisition.coordinateResponse coordinate right := sameObserved
    _ = acquisition.commonResponse.response right :=
      acquisition.coordinateResponseUsesSharedRows coordinate right

/-- A complete shared acquisition identifies the nullspace coefficient
vector of every output coordinate independently. No output coordinate needs
a separate acquisition matrix or a separately charged query set. -/
theorem identifies_every_output_coordinate
    (acquisition :
      SharedPolynomialAcquisition Coordinate Coefficient Responses) :
    ∀ coordinate left right,
      acquisition.coordinateResponse coordinate left =
        acquisition.coordinateResponse coordinate right →
      left = right := by
  intro coordinate left right sameObserved
  exact acquisition.coordinateResponse_injective coordinate sameObserved

end SharedPolynomialAcquisition

end VLObserver
