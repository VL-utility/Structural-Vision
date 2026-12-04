# Weighted matroid greedy theorem

The formal kernel exports WeightedGreedyExchangeSystem and proves
greedyBasis_minimumCost by induction over an exchange-distance bound.
The system carries an explicit cost comparison relation and a proof of its
transitivity, so the kernel requires no external order/typeclass dependency.

The exchange contract states that every non-terminal feasible basis can be
moved to another feasible basis with strictly smaller distance and no greater
cost, while distance zero is already optimal.

The theorem proves global minimum cost from that weighted exchange law.
The concrete RREF-to-exchange instantiation remains an open proof obligation;
this theorem does not yet claim that the Python rank-growth implementation
has been verified inside Lean.

Build all formal modules with `cd formal && lake build`.