# Weighted matroid greedy theorem

The formal kernel exports WeightedGreedyExchangeSystem and proves
greedyBasis_minimumCost by strong induction over an exchange distance.
The concrete RREF-to-exchange instantiation is intentionally recorded as
an open proof obligation.

Build all formal modules with `cd formal && lake build`.