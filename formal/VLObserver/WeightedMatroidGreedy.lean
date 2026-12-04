/-
  Weighted greedy optimality from a basis-exchange certificate.

  This module isolates the exact exchange principle behind the weighted
  matroid greedy theorem. A greedy basis is optimal when every non-terminal
  competing basis admits a basis exchange that strictly decreases a natural
  distance to the greedy basis without increasing cost. Induction on an upper
  bound for that distance proves global minimum cost.

  The finite-field acquisition engine supplies the concrete independent-row
  selection and replay evidence. Deriving this exchange certificate directly
  from the RREF implementation and the vector-matroid axioms remains a
  separate formal refinement.
-/

namespace VLObserver

universe u

/-- A weighted greedy system together with the exchange law that characterizes
a greedy basis.

`distance` measures how far a competing basis is from the greedy basis. The
`exchangeStep` field is the weighted basis-exchange property: unless the
competitor is already at distance zero, a valid basis exchange moves strictly
closer to the greedy basis without increasing total cost.

Costs are natural numbers here. Exact rational runtime costs can be scaled to
natural numbers by multiplying by a common positive denominator.
-/
structure WeightedGreedyExchangeSystem (Element : Type u) where
  IsBasis : List Element → Prop
  greedyBasis : List Element
  totalCost : List Element → Nat
  distance : List Element → Nat
  greedyBasis_isBasis : IsBasis greedyBasis
  terminalOptimal : ∀ basis, IsBasis basis →
    distance basis = 0 → totalCost greedyBasis ≤ totalCost basis
  exchangeStep : ∀ basis, IsBasis basis →
    distance basis ≠ 0 →
    ∃ nextBasis,
      IsBasis nextBasis ∧
      distance nextBasis < distance basis ∧
      totalCost nextBasis ≤ totalCost basis

namespace WeightedGreedyExchangeSystem

variable {Element : Type u}

/-- The weighted exchange law implies that the greedy basis has minimum cost
among all bases.

We prove the stronger statement that every basis whose distance is at most
the chosen bound costs at least as much as the greedy basis. At successor
bounds, one exchange strictly decreases the distance, bringing the next
basis within the previous bound. Ordinary induction on the bound therefore
proves termination without relying on an imported strong-induction theorem.
-/
theorem greedyBasis_minimumCost
    (system : WeightedGreedyExchangeSystem Element) :
    ∀ basis, system.IsBasis basis →
      system.totalCost system.greedyBasis ≤ system.totalCost basis := by
  have descend :
      ∀ bound,
        ∀ candidate,
          system.distance candidate ≤ bound →
          system.IsBasis candidate →
          system.totalCost system.greedyBasis ≤ system.totalCost candidate := by
    intro bound
    induction bound with
    | zero =>
      intro candidate distanceBound candidate_isBasis
      have distanceZero : system.distance candidate = 0 := by
        cases distance : system.distance candidate with
        | zero => rfl
        | succ value => simp [distance] at distanceBound
      exact system.terminalOptimal candidate candidate_isBasis distanceZero
    | succ bound inductionHypothesis =>
      intro candidate distanceBound candidate_isBasis
      by_cases distanceZero : system.distance candidate = 0
      · exact system.terminalOptimal candidate candidate_isBasis distanceZero
      · obtain ⟨nextBasis, next_isBasis, next_distance, next_cost⟩ :=
          system.exchangeStep candidate candidate_isBasis distanceZero
        have next_lt_succ : system.distance nextBasis < Nat.succ bound :=
          Nat.lt_of_lt_of_le next_distance distanceBound
        have next_within_bound : system.distance nextBasis ≤ bound :=
          Nat.le_of_lt_succ next_lt_succ
        exact le_trans
          (inductionHypothesis nextBasis next_within_bound next_isBasis)
          next_cost
  intro basis basis_isBasis
  exact descend (system.distance basis) basis (Nat.le_refl _) basis_isBasis

/-- The greedy basis is itself a basis, so the minimum-cost theorem always
compares members of the same feasible basis family.
-/
theorem greedyBasis_feasible
    (system : WeightedGreedyExchangeSystem Element) :
    system.IsBasis system.greedyBasis :=
  system.greedyBasis_isBasis

end WeightedGreedyExchangeSystem

end VLObserver
