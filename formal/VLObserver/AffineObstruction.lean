import VLObserver.AffineObserver

namespace VLObserver

universe u v w

/-- Abstract form of a dual obstruction to observation factorization.

The witness is annihilated by every candidate factor that is built from the
current observer rows, while the requested target evaluates nontrivially.
The concrete prime-field implementation constructs such witnesses from a
right-kernel basis and normalizes the target evaluation to one. -/
structure AffineObservationSeparation
    (Direction : Type u) (Coefficients : Type v) (Scalar : Type w) where
  zero : Scalar
  witness : Direction
  targetEvaluate : Direction → Scalar
  factorEvaluate : Coefficients → Direction → Scalar
  targetSeparates : targetEvaluate witness ≠ zero
  everyCurrentFactorAnnihilates :
    ∀ coefficients, factorEvaluate coefficients witness = zero

/-- A dual witness rules out every proposed factorization through the current
observer coordinates. -/
theorem affineObstruction_disproves_factorization
    {Direction : Type u} {Coefficients : Type v} {Scalar : Type w}
    (obstruction : AffineObservationSeparation Direction Coefficients Scalar) :
    ∀ coefficients,
      obstruction.targetEvaluate obstruction.witness ≠
        obstruction.factorEvaluate coefficients obstruction.witness := by
  intro coefficients equality
  apply obstruction.targetSeparates
  rw [obstruction.everyCurrentFactorAnnihilates coefficients] at equality
  exact equality

/-- Any extra sensor that remains blind to the obstruction witness cannot
resolve the corresponding target distinction. This contract makes the
necessary pairing condition explicit without asserting it is sufficient for
all target rows or all other obstructions. -/
structure AffineSensorSeparation
    (Direction : Type u) (Sensor : Type v) (Scalar : Type w) where
  zero : Scalar
  witness : Direction
  targetEvaluate : Direction → Scalar
  sensorEvaluate : Sensor → Direction → Scalar
  targetSeparates : targetEvaluate witness ≠ zero

theorem affineSensor_must_separate_obstruction
    {Direction : Type u} {Sensor : Type v} {Scalar : Type w}
    (obstruction : AffineSensorSeparation Direction Sensor Scalar)
    (sensor : Sensor)
    (sensorBlind : obstruction.sensorEvaluate sensor obstruction.witness = obstruction.zero) :
    obstruction.targetEvaluate obstruction.witness ≠
      obstruction.sensorEvaluate sensor obstruction.witness := by
  intro equality
  apply obstruction.targetSeparates
  rw [sensorBlind] at equality
  exact equality

end VLObserver
