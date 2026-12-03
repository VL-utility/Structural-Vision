import VLObserver.ObserverQuotient

namespace VLObserver

universe u v w

/-- States are equivalent when every action word up to the declared length
produces the same observation. This is a bounded claim, not an all-future one. -/
def BoundedFutureEq {S : Type u} {A : Type v} {O : Type w}
    (step : S → A → S) (observe : S → O) (horizon : Nat)
    (left right : S) : Prop :=
  ∀ word : List A, word.length ≤ horizon →
    observe (run step left word) = observe (run step right word)

def boundedFutureSetoid {S : Type u} {A : Type v} {O : Type w}
    (step : S → A → S) (observe : S → O) (horizon : Nat) : Setoid S where
  r := BoundedFutureEq step observe horizon
  iseqv := {
    refl := by
      intro state word _bound
      rfl
    symm := by
      intro left right h word hbound
      exact (h word hbound).symm
    trans := by
      intro first second third h₁ h₂ word hbound
      exact (h₁ word hbound).trans (h₂ word hbound)
  }

/-- A stronger horizon implies every weaker finite-horizon equivalence. -/
theorem boundedFutureEq_monotone
    {S : Type u} {A : Type v} {O : Type w}
    (step : S → A → S) (observe : S → O)
    {small large : Nat} (bound : small ≤ large) :
    ∀ {left right},
      BoundedFutureEq step observe large left right →
      BoundedFutureEq step observe small left right := by
  intro left right h word hlength
  exact h word (Nat.le_trans hlength bound)

/-- One action consumes one unit of the remaining observation horizon. -/
theorem boundedFutureEq_after_step
    {S : Type u} {A : Type v} {O : Type w}
    (step : S → A → S) (observe : S → O)
    (horizon : Nat) (action : A) :
    ∀ {left right},
      BoundedFutureEq step observe (horizon + 1) left right →
      BoundedFutureEq step observe horizon
        (step left action) (step right action) := by
  intro left right h word hlength
  have hword : (action :: word).length ≤ horizon + 1 := by
    simpa using Nat.succ_le_succ hlength
  simpa [run] using h (action :: word) hword

/-- The finite-horizon transition is well-defined between adjacent layers:
the source uses horizon n+1 and the destination uses horizon n. -/
def boundedQuotientStep
    {S : Type u} {A : Type v} {O : Type w}
    (step : S → A → S) (observe : S → O)
    (horizon : Nat) (action : A) :
    Quotient (boundedFutureSetoid step observe (horizon + 1)) →
      Quotient (boundedFutureSetoid step observe horizon) :=
  Quotient.lift
    (fun state =>
      Quotient.mk (boundedFutureSetoid step observe horizon)
        (step state action))
    (by
      intro left right h
      exact Quotient.sound
        (boundedFutureEq_after_step step observe horizon action h))

end VLObserver
