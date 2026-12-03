import Mathlib.Data.Rat.Basic
import VLObserver.ObserverQuotient

namespace VLObserver

universe u v w

/-- A residual observer factors a scalar state output through coordinates and
represents every state transition by an action on those coordinates. -/
structure WeightedResidualContract
    (State : Type u) (Action : Type v) (Coordinate : Type w) where
  step : State → Action → State
  coordinate : State → Coordinate
  advance : Action → Coordinate → Coordinate
  observe : State → ℚ
  readout : Coordinate → ℚ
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
    {State : Type u} {Action : Type v} {Coordinate : Type w}
    (contract : WeightedResidualContract State Action Coordinate) :
    ∀ state word,
      contract.coordinate (runWeighted contract.step state word) =
        runResidual contract.advance (contract.coordinate state) word := by
  intro state word
  induction word generalizing state with
  | nil =>
      rfl
  | cons action rest inductionHypothesis =>
      simp [runWeighted, runResidual, contract.transitionCommutes,
        inductionHypothesis]

/-- The reduced-coordinate readout reproduces every future scalar output. -/
theorem weightedResidual_predicts_all_words
    {State : Type u} {Action : Type v} {Coordinate : Type w}
    (contract : WeightedResidualContract State Action Coordinate)
    (state : State) (word : List Action) :
    contract.observe (runWeighted contract.step state word) =
      contract.readout
        (runResidual contract.advance (contract.coordinate state) word) := by
  rw [contract.outputFactors]
  rw [weightedResidual_run_commutes]

end VLObserver
