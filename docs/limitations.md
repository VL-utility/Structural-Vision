# Limitations and responsible interpretation

Version 0.0.2 remains an engineering and research baseline. Its outputs are not semantic understanding.

## Known limitations

- The latent encoder is deterministic feature hashing, not a trained representation.
- Feature hashing can collide and depends on adapter feature design.
- Modality and kind indicators distinguish source types; they do not align meanings.
- One-step neighbor aggregation can oversmooth or amplify poor edges.
- The batch predictor uses local or global centroids, not learned temporal, causal, semantic, or task-specific expectations.
- The online predictor uses two exponential traces. Its residual ratio is a heuristic, not a calibrated probability.
- The online route thresholds are configuration-dependent and do not establish novelty in a semantic sense.
- The \`settled\` flag means only low residual under a declared baseline and threshold for a specified run length.
- Online latency excludes acquisition and all upstream decoding unless measured separately.
- The finite future-observation quotient applies only to finite, total, deterministic transition systems with hashable observations. It does not prove equivalence of arbitrary latent vectors.
- The weighted Hankel realization and counterexample-guided learner from VL-Buildout are documented integration targets, not yet implemented in this repository.
- The HTML adapter parses supplied markup but does not calculate rendered layout, resolve CSS, execute JavaScript, or fetch resources.
- The table adapter accepts delimited text. It does not parse XLSX/ODS workbook internals, evaluate formulas, or preserve formatting.
- The image adapter uses grayscale statistics and patch grids. It does not identify objects, perform OCR, or infer scene semantics.
- PDF files are currently observable through raw-byte inspection only.
- Auto-detection is convenience logic, not a secure file-type validator.
- Input size limits do not constitute a complete sandbox.

## Safe use

Do not use v0.0.2 residual, confidence, or route values as the sole basis for security enforcement, medical diagnosis, legal conclusions, financial decisions, or other high-impact outcomes.

Treat input files as untrusted. Keep acquisition, complex parsing, and network access behind explicit boundaries. Review source provenance before acting on derived signals.

Production use requires threat modeling, parser isolation, resource budgets, adversarial testing, calibration, observability, and data-retention rules.
