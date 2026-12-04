/-
  Weighted greedy optimality from a basis-exchange certificate.

  This module isolates the exact exchange principle behind the weighted
  matroid greedy theorem. A greedy basis is optimal when every non-terminal
  competing basis admits a basis exchange that strictly decreases a natural
  distance to the greedy basis without increasing cost. Strong induction on
  that distance proves global minimum cost.

  The finite-field acquisition engine supplies the concrete independent-row
  selection and replay evidence. Deriving this exchange certificate directly
  from the RREF implementation and the vector-matroid axioms remains a
  separate formal refinement.
-/

namespace VLObserver

universe u v

/-- A weighted greedy system together with the exchange law that characterizes
a greedy basis.

`distance` measures how far a competing basis is from the greedy basis. The
`exchangeStep` field is the weighted basis-exchange property: unless the
competitor is already at distance zero, a valid basis exchange moves strictly
closer to the greedy basis without increasing total cost.

This interface is independent of a particular cost representation. For the
Python acquisition engine, rational costs can be mapped to natural costs by
multiplying by a common positive denominator.
-/
structure WeightedGreedyExchangeSystem
    (Element : Type u) (Cost : Type v) [Preorder Cost] where
  IsBasis : List Element → Prop
  greedyBasis : List Element
  totalCost : List Element → Cost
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

variable {Element : Type u} {Cost : Type v} [Preorder Cost]

/-- The weighted exchange law implies that the greedy basis has minimum cost
among all bases.

The proof repeatedly exchanges toward the greedy basis. Each exchange keeps
the candidate inside the basis family, strictly decreases the natural
distance, and does not increase cost. The process terminates because Nat is
well-founded.
-/
theorem greedyBasis_minimumCost
    (system : WeightedGreedyExchangeSystem Element Cost) :
    ∀ basis, system.IsBasis basis →
      system.totalCost system.greedyBasis ≤ system.totalCost basis := by
  intro basis basis_isBasis
  have descend :
      ∀ distanceValue,
        ∀ candidate,
          system.distance candidate = distanceValue →
          system.IsBasis candidate →
          system.totalCost system.greedyBasis ≤ system.totalCost candidate := by
    intro distanceValue
    induction distanceValue using Nat.strong_induction_on with
    | h distanceValue smaller =>
      intro candidate candidate_distance candidate_isBasis
      by_cases terminal : distanceValue = 0
      · subst distanceValue
        exact system.terminalOptimal candidate candidate_isBasis candidate_distance
      · have nonterminal : system.distance candidate ≠ 0 := by
          rw [candidate_distance]
          exact terminal
        obtain ⟨nextBasis, next_isBasis, next_distance, next_cost⟩ :=
          system.exchangeStep candidate candidate_isBasis nonterminal
        have next_is_smaller : system.distance nextBasis < distanceValue := by
          simpa [candidate_distance] using next_distance
        exact le_trans
          (smaller (system.distance nextBasis) next_is_smaller
            nextBasis rfl next_isBasis)
          next_cost
  exact descend (system.distance basis) basis rfl basis_isBasis

/-- The greedy basis is itself a basis, so the minimum-cost theorem always
compares members of the same feasible basis family.
-/
theorem greedyBasis_feasible
    (system : WeightedGreedyExchangeSystem Element Cost) :
    system.IsBasis system.greedyBasis :=
  system.greedyBasis_isBasis

end WeightedGreedyExchangeSystem

end VLObserver
