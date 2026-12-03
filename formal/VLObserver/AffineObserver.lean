import VLObserver.WeightedResidual

namespace VLObserver

universe u v w x

/-- A finite-dimensional affine observer map commutes with every source
action after projecting source states into a quotient coordinate space.

The quotient action explicitly consists of a linear part and a bias term.
The theorem below does not assume that the source action maps commute with
each other; the order of the action word is preserved. -/
structure AffineObserverContract
    (State : Type u) (Action : Type v) (Coordinate : Type w)
    (Output : Type x) [AddCommMonoid Coordinate] where
  step : State → Action → State
  coordinate : State → Coordinate
  linearPart : Action → Coordinate → Coordinate
  linearAdditive : ∀ action first second,
    linearPart action (first + second) =
      linearPart action first + linearPart action second
  bias : Action → Coordinate
  observe : State → Output
  readout : Coordinate → Output
  outputFactors : ∀ state, observe state = readout (coordinate state)
  transitionCommutes : ∀ state action,
    coordinate (step state action) =
      linearPart action (coordinate state) + bias action

def runAffineState
    {State : Type u} {Action : Type v}
    (step : State → Action → State) :
    State → List Action → State
  | state, [] => state
  | state, action :: rest =>
      runAffineState step (step state action) rest

def runAffineCoordinate
    {Coordinate : Type w} {Action : Type v}
    [AddCommMonoid Coordinate]
    (linearPart : Action → Coordinate → Coordinate)
    (bias : Action → Coordinate) :
    Coordinate → List Action → Coordinate
  | coordinate, [] => coordinate
  | coordinate, action :: rest =>
      runAffineCoordinate linearPart bias
        (linearPart action coordinate + bias action) rest

/-- The affine quotient state after any action word is the projection of the
source Ground after the same ordered action word. -/
theorem affineObserver_run_commutes
    {State : Type u} {Action : Type v} {Coordinate : Type w} {Output : Type x}
    [AddCommMonoid Coordinate]
    (contract : AffineObserverContract State Action Coordinate Output) :
    ∀ state word,
      contract.coordinate (runAffineState contract.step state word) =
        runAffineCoordinate contract.linearPart contract.bias
          (contract.coordinate state) word := by
  intro state word
  induction word generalizing state with
  | nil =>
      rfl
  | cons action rest inductionHypothesis =>
      change
        contract.coordinate
          (runAffineState contract.step (contract.step state action) rest) =
        runAffineCoordinate contract.linearPart contract.bias
          (contract.linearPart action (contract.coordinate state) +
            contract.bias action) rest
      calc
        _ = runAffineCoordinate contract.linearPart contract.bias
              (contract.coordinate (contract.step state action)) rest :=
          inductionHypothesis (contract.step state action)
        _ = runAffineCoordinate contract.linearPart contract.bias
              (contract.linearPart action (contract.coordinate state) +
                contract.bias action) rest := by
          rw [contract.transitionCommutes]

/-- Every future source observation is recovered from the affine quotient
coordinates, with the exact bias retained at each action. -/
theorem affineObserver_predicts_all_words
    {State : Type u} {Action : Type v} {Coordinate : Type w} {Output : Type x}
    [AddCommMonoid Coordinate]
    (contract : AffineObserverContract State Action Coordinate Output)
    (state : State) (word : List Action) :
    contract.observe (runAffineState contract.step state word) =
      contract.readout
        (runAffineCoordinate contract.linearPart contract.bias
          (contract.coordinate state) word) := by
  calc
    _ = contract.readout
          (contract.coordinate (runAffineState contract.step state word)) :=
      contract.outputFactors _
    _ = contract.readout
          (runAffineCoordinate contract.linearPart contract.bias
            (contract.coordinate state) word) :=
      congrArg contract.readout
        (affineObserver_run_commutes contract state word)

end VLObserver
