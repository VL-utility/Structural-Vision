import VLObserver.WeightedResidual

namespace VLObserver

universe u v w x

/-- Pointwise addition on scalar-valued state functions. -/
def pointwiseAdd
    {State : Type u} {Scalar : Type v}
    (add : Scalar → Scalar → Scalar)
    (left right : State → Scalar) :
    State → Scalar :=
  fun state => add (left state) (right state)

/-- Pointwise scalar action on scalar-valued state functions. -/
def pointwiseScale
    {State : Type u} {Scalar : Type v}
    (multiply : Scalar → Scalar → Scalar)
    (coefficient : Scalar)
    (function : State → Scalar) :
    State → Scalar :=
  fun state => multiply coefficient (function state)

/-- Koopman pullback: precomposition of an observable with a source action. -/
def koopmanPullback
    {State : Type u} {Action : Type w} {Scalar : Type v}
    (step : State → Action → State)
    (action : Action)
    (observable : State → Scalar) :
    State → Scalar :=
  fun state => observable (step state action)

/-- Koopman pullback is linear with respect to pointwise addition.
No linearity of the state transition is required. -/
theorem koopmanPullback_add
    {State : Type u} {Action : Type w} {Scalar : Type v}
    (step : State → Action → State)
    (action : Action)
    (add : Scalar → Scalar → Scalar)
    (left right : State → Scalar) :
    koopmanPullback step action (pointwiseAdd add left right) =
      pointwiseAdd add
        (koopmanPullback step action left)
        (koopmanPullback step action right) := by
  funext state
  rfl

/-- Koopman pullback commutes with pointwise scalar multiplication.
This expresses scalar-linearity without imposing a particular field
implementation on the abstract theorem. -/
theorem koopmanPullback_scale
    {State : Type u} {Action : Type w} {Scalar : Type v}
    (step : State → Action → State)
    (action : Action)
    (multiply : Scalar → Scalar → Scalar)
    (coefficient : Scalar)
    (observable : State → Scalar) :
    koopmanPullback step action
        (pointwiseScale multiply coefficient observable) =
      pointwiseScale multiply coefficient
        (koopmanPullback step action observable) := by
  funext state
  rfl

/-- Two successive pullbacks preserve source action order exactly. -/
theorem koopmanPullback_compose
    {State : Type u} {Action : Type w} {Scalar : Type v}
    (step : State → Action → State)
    (first second : Action)
    (observable : State → Scalar) :
    koopmanPullback step first
        (koopmanPullback step second observable) =
      fun state => observable (step (step state first) second) := by
  rfl

/-- A finite polynomial feature realization is a residual-coordinate contract:
its exact feature update and decoder preserve every finite action word.
The concrete sparse prime-field basis is constructed and replay-checked by
the Python implementation. -/
abbrev PolynomialKoopmanRealization
    (State : Type u) (Action : Type v) (Feature : Type w)
    (Output : Type x) :=
  WeightedResidualContract State Action Feature Output

theorem polynomialKoopman_predicts_all_words
    {State : Type u} {Action : Type v} {Feature : Type w} {Output : Type x}
    (realization :
      PolynomialKoopmanRealization State Action Feature Output)
    (state : State) (word : List Action) :
    realization.observe
        (runWeighted realization.step state word) =
      realization.readout
        (runResidual realization.advance (realization.coordinate state) word) :=
  weightedResidual_predicts_all_words realization state word

end VLObserver
