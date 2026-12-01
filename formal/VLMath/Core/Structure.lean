universe u

namespace VLMath

/--
A carrier-level domain of mathematical objects.

This is intentionally minimal. Operations, relations, signatures, and other
internal structure will be introduced only when a concrete theory requires
them. The field `Carrier` is the domain on which representations and
properties are defined.
-/
structure Structure where
  Carrier : Type u

end VLMath
