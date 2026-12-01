namespace VLObserver

universe u v w

theorem action_sufficiency_iff_fiber_intersection
    {State : Type u} {Observation : Type v} {Action : Type w}
    [Inhabited Action]
    (observe : State → Observation)
    (valid : State → Action → Prop) :
    (∃ policy : Observation → Action,
      ∀ state, valid state (policy (observe state))) ↔
    ∀ observation,
      (∃ state, observe state = observation) →
      ∃ action, ∀ state, observe state = observation → valid state action := by
  constructor
  · rintro ⟨policy, hpolicy⟩ observation _image_nonempty
    refine ⟨policy observation, ?_⟩
    intro state hfiber
    have h := hpolicy state
    rw [hfiber] at h
    exact h
  · intro fiber_has_common_action
    classical
    let policy : Observation → Action := fun observation =>
      if image_nonempty : ∃ state, observe state = observation then
        Classical.choose (fiber_has_common_action observation image_nonempty)
      else
        default
    refine ⟨policy, ?_⟩
    intro state
    have image_nonempty : ∃ witness, observe witness = observe state :=
      ⟨state, rfl⟩
    have common := Classical.choose_spec
      (fiber_has_common_action (observe state) image_nonempty)
    have selected :
        policy (observe state) =
          Classical.choose (fiber_has_common_action (observe state) image_nonempty) := by
      simp [policy, image_nonempty]
    rw [selected]
    exact common state rfl

end VLObserver
