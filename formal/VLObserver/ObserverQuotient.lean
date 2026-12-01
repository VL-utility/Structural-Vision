namespace VLObserver

universe u v w

def run {S : Type u} {A : Type v} (step : S → A → S) : S → List A → S
  | state, [] => state
  | state, action :: rest => run step (step state action) rest

def FutureEq {S : Type u} {A : Type v} {O : Type w}
    (step : S → A → S) (observe : S → O) (left right : S) : Prop :=
  ∀ word : List A, observe (run step left word) = observe (run step right word)

def futureSetoid {S : Type u} {A : Type v} {O : Type w}
    (step : S → A → S) (observe : S → O) : Setoid S where
  r := FutureEq step observe
  iseqv := {
    refl := by
      intro state word
      rfl
    symm := by
      intro left right h word
      exact (h word).symm
    trans := by
      intro first second third h₁ h₂ word
      exact (h₁ word).trans (h₂ word)
  }

theorem futureEq_after_step {S : Type u} {A : Type v} {O : Type w}
    (step : S → A → S) (observe : S → O) (action : A) :
    ∀ {left right}, FutureEq step observe left right →
      FutureEq step observe (step left action) (step right action) := by
  intro left right h word
  exact h (action :: word)

def quotientStep {S : Type u} {A : Type v} {O : Type w}
    (step : S → A → S) (observe : S → O) (action : A) :
    Quotient (futureSetoid step observe) →
      Quotient (futureSetoid step observe) :=
  Quotient.lift
    (fun state => Quotient.mk (futureSetoid step observe) (step state action))
    (by
      intro left right h
      exact Quotient.sound (futureEq_after_step step observe action h))

theorem quotientStep_respects_representatives
    {S : Type u} {A : Type v} {O : Type w}
    (step : S → A → S) (observe : S → O) (action : A)
    (left right : S) (h : FutureEq step observe left right) :
    Quotient.mk (futureSetoid step observe) (step left action) =
      Quotient.mk (futureSetoid step observe) (step right action) := by
  exact Quotient.sound (futureEq_after_step step observe action h)

def ContextualEq {S : Type u} {A : Type v} {O : Type w}
    (step : S → A → S) (observe : S → O) (left right : S → S) : Prop :=
  ∀ leftContext rightContext : List A, ∀ state,
    observe (run step (left (run step state rightContext)) leftContext) =
      observe (run step (right (run step state rightContext)) leftContext)

theorem contextualEq_iff_pointwise_futureEq
    {S : Type u} {A : Type v} {O : Type w}
    (step : S → A → S) (observe : S → O) (left right : S → S) :
    ContextualEq step observe left right ↔
      ∀ state, FutureEq step observe (left state) (right state) := by
  constructor
  · intro h state word
    simpa [ContextualEq, FutureEq, run] using h word [] state
  · intro h leftContext rightContext state
    exact h (run step state rightContext) leftContext

end VLObserver
