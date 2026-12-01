import VLObserver.ObserverQuotient

namespace VLObserver

universe u v w

theorem ground_map_preserves_future_outputs
    {S : Type u} {T : Type v} {A : Type w} {O : Type _}
    (stepS : S → A → S)
    (stepT : T → A → T)
    (observeS : S → O)
    (observeT : T → O)
    (q : S → T)
    (hstep : ∀ state action, q (stepS state action) = stepT (q state) action)
    (hobserve : ∀ state, observeS state = observeT (q state)) :
    ∀ state word,
      observeS (run stepS state word) =
        observeT (run stepT (q state) word) := by
  intro state word
  induction word generalizing state with
  | nil =>
      simpa [run] using hobserve state
  | cons action rest ih =>
      calc
        observeS (run stepS (stepS state action) rest) =
            observeT (run stepT (q (stepS state action)) rest) :=
          ih (stepS state action)
        _ = observeT (run stepT (stepT (q state) action) rest) := by
          rw [hstep state action]

theorem conjugacy_preserves_future_outputs
    {S : Type u} {T : Type v} {A : Type w} {O : Type _}
    (stepS : S → A → S)
    (stepT : T → A → T)
    (observeS : S → O)
    (observeT : T → O)
    (coordinate : S → T)
    (_bijective : Function.Injective coordinate ∧ Function.Surjective coordinate)
    (hstep : ∀ state action,
      coordinate (stepS state action) = stepT (coordinate state) action)
    (hobserve : ∀ state, observeS state = observeT (coordinate state)) :
    ∀ state word,
      observeS (run stepS state word) =
        observeT (run stepT (coordinate state) word) :=
  ground_map_preserves_future_outputs
    stepS stepT observeS observeT coordinate hstep hobserve

end VLObserver
