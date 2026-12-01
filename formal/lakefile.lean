import Lake
open Lake DSL

package structuralVision where
  version := v!"0.0.3"

lean_lib VLMath where
  roots := #[`VLMath]

lean_lib VLObserver where
  roots := #[`VLObserver]

@[default_target]
lean_lib StructuralVision where
  roots := #[`StructuralVision]
