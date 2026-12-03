import VLObserver.ObserverQuotient

namespace VLObserver

universe u v w x

/-- A residual observer factors a state output through coordinates and
represents every state transition by an action on those coordinates. -/
structure WeightedResidualContract
    (State : Type u) (Action : Type v) (Coordinate : Type w)
    (Output : Type x) where
  step : State → Action → State
  coordinate : State → Coordinate
  advance : Action → Coordinate → Coordinate
  observe : State → Output
  readout : Coordinate → Output
  outputFactors : ∀ state, observe state = readout (coordinate state)
  transitionCommutes :
    ∀ state action, coordinate (step state action) =
      advance action (coordinate state)

def runWeighted
    {State : Type u} {Action : Type v}
    (step : State → Action → State) :
    State → List Action → State
  | state, [] => state
  | state, action :: rest => runWeighted step (step state action) rest

def runResidual
    {Coordinate : Type w} {Action : Type v}
    (advance : Action → Coordinate → Coordinate) :
    Coordinate → List Action → Coordinate
  | coordinate, [] => coordinate
  | coordinate, action :: rest =>
      runResidual advance (advance action coordinate) rest

/-- Coordinate dynamics commute with arbitrary finite action sequences. -/
theorem weightedResidual_run_commutes
    {State : Type u} {Action : Type v} {Coordinate : Type w} {Output : Type x}
    (contract : WeightedResidualContract State Action Coordinate Output) :
    ∀ state word,
      contract.coordinate (runWeighted contract.step state word) =
        runResidual contract.advance (contract.coordinate state) word := by
  intro state word
  induction word generalizing state with
  | nil =>
      rfl
  | cons action rest inductionHypothesis =>
      change
        contract.coordinate
          (runWeighted contract.step (contract.step state action) rest) =
        runResidual contract.advance
          (contract.advance action (contract.coordinate state)) rest
      calc
        _ = runResidual contract.advance
              (contract.coordinate (contract.step state action)) rest := by
          exact congrArg
            (fun coordinate =>
              runResidual contract.advance coordinate rest)
            (inductionHypothesis (contract.step state action))
        _ = runResidual contract.advance
              (contract.advance action (contract.coordinate state)) rest := by
          rw [contract.transitionCommutes]

/-- The reduced-coordinate readout reproduces every future output. -/
theorem weightedResidual_predicts_all_words
    {State : Type u} {Action : Type v} {Coordinate : Type w} {Output : Type x}
    (contract : WeightedResidualContract State Action Coordinate Output)
    (state : State) (word : List Action) :
    contract.observe (runWeighted contract.step state word) =
      contract.readout
        (runResidual contract.advance (contract.coordinate state) word) := by
  calc
    _ = contract.readout
          (contract.coordinate (runWeighted contract.step state word)) :=
      contract.outputFactors _
    _ = contract.readout
          (runResidual contract.advance (contract.coordinate state) word) :=
      congrArg contract.readout
        (weightedResidual_run_commutes contract state word)

end VLObserver
