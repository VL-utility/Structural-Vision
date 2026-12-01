namespace VLObserver

universe u v w

theorem fiber_factorization_iff
    {alpha : Type u} {beta : Type v} {gamma : Type w}
    (q : alpha → beta) (f : alpha → gamma) (hq : Function.Surjective q) :
    (∃ g : beta → gamma, ∀ x, f x = g (q x)) ↔
      ∀ x y, q x = q y → f x = f y := by
  constructor
  · rintro ⟨g, hg⟩ x y hxy
    rw [hg x, hg y, hxy]
  · intro h
    classical
    refine ⟨fun b => f (Classical.choose (hq b)), ?_⟩
    intro x
    have hpre : q (Classical.choose (hq (q x))) = q x :=
      Classical.choose_spec (hq (q x))
    exact h x (Classical.choose (hq (q x))) hpre.symm

end VLObserver
