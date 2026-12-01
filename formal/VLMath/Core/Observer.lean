import VLMath.Core.Representation

universe u v w

namespace VLMath

structure Observer {S : Structure.{u}} (R : Representation S) where
  View : Type w
  observe : R.Code → View

namespace Observer

variable {S : Structure.{u}}
variable {R : Representation S}
variable (O : Observer R)

def view (x : S.Carrier) : O.View :=
  O.observe (R.encode x)

def indistinguishable (x y : S.Carrier) : Prop :=
  O.view x = O.view y

def separatesCodes : Prop :=
  Function.Injective O.observe

theorem indistinguishable_of_equal_codes
    {x y : S.Carrier} (hCode : R.encode x = R.encode y) :
    O.indistinguishable x y := by
  exact congrArg O.observe hCode

theorem same_view_iff_same_code
    (hSeparates : O.separatesCodes)
    {x y : S.Carrier} :
    O.indistinguishable x y ↔ R.encode x = R.encode y := by
  constructor
  · intro hView
    exact hSeparates hView
  · intro hCode
    exact congrArg O.observe hCode

end Observer
end VLMath
