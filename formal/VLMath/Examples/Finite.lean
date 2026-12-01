import VLMath.Core.Observer
import VLMath.Core.RepresentationTransformation

namespace VLMath.Examples

open VLMath

def boolDomain : Structure where
  Carrier := Bool

def identityBool : Representation boolDomain where
  Code := Bool
  encode := fun value => value

def constantBool : Representation boolDomain where
  Code := Unit
  encode := fun _ => ()

theorem identityBool_is_faithful : identityBool.faithful := by
  intro x y h
  exact h

theorem constantBool_is_not_faithful : ¬ constantBool.faithful := by
  intro h
  have impossible : true = false := h (by rfl)
  cases impossible

def isTrue (value : boolDomain.Carrier) : Prop :=
  value = true

theorem isTrue_not_representable_by_constant :
    ¬ constantBool.represents isTrue := by
  rintro ⟨Q, hQ⟩
  have hTrue : Q () := (hQ true).1 rfl
  have hFalse : false = true := (hQ false).2 hTrue
  cases hFalse

def unitObserver : Observer identityBool where
  View := Unit
  observe := fun _ => ()

theorem unitObserver_merges_values :
    unitObserver.indistinguishable true false := by
  rfl

theorem identityBool_retains_distinction :
    identityBool.encode true ≠ identityBool.encode false := by
  change true ≠ false
  decide

def identityToConstant :
    RepresentationTransformation identityBool constantBool where
  mapCode := fun _ => ()
  preserves := by
    intro value
    rfl

end VLMath.Examples
