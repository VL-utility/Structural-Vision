import VLMath.Core.Representation

universe u v w

namespace VLMath

structure RepresentationTransformation
    {S : Structure.{u}}
    (source target : Representation S) where
  mapCode : source.Code → target.Code
  preserves : ∀ x, mapCode (source.encode x) = target.encode x

namespace RepresentationTransformation

variable {S : Structure.{u}}
variable {source target : Representation S}
variable (T : RepresentationTransformation source target)

theorem target_faithful_of_injective_map
    (hMap : Function.Injective T.mapCode)
    (hSource : source.faithful) :
    target.faithful := by
  intro x y hTarget
  apply hSource
  apply hMap
  calc
    T.mapCode (source.encode x) = target.encode x := T.preserves x
    _ = target.encode y := hTarget
    _ = T.mapCode (source.encode y) := (T.preserves y).symm

end RepresentationTransformation
end VLMath
