# Weighted matroid greedy theorem

The formal kernel exports WeightedGreedyExchangeSystem and proves
greedyBasis_minimumCost by strong induction over an exchange distance.
The exchange contract states that every non-terminal feasible basis can be
moved to another feasible basis with strictly smaller distance and no greater
cost, while distance zero is already optimal.

The theorem uses Nat costs. Exact rational acquisition costs can be scaled
to naturals with a common positive denominator without changing the ordering
or the selected minimum-cost basis.

The concrete RREF-to-exchange instantiation remains an open proof obligation;
the theorem proves the optimality consequence of the exchange law rather
than claiming that the Python rank-growth implementation has been verified
inside Lean.

Build all formal modules with `cd formal && lake build`.