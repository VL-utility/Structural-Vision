# Limitations and responsible interpretation

Version 0.0.1 is an engineering baseline for experiments. Its outputs should not be mistaken for semantic understanding.

## Known limitations

- The latent encoder is deterministic feature hashing, not a trained representation.
- Feature hashing can collide and depends heavily on adapter feature design.
- Modality and kind indicators distinguish source types; they do not align their meanings.
- One-step neighbor aggregation can oversmooth or amplify poor edges.
- The predictor uses local or global centroids. It does not learn temporal, causal, semantic, or task-specific expectations.
- Residuals are scale- and dataset-dependent heuristics, not calibrated anomaly probabilities.
- Attention ranking is static and does not yet acquire additional observations.
- The HTML adapter parses supplied markup but does not calculate rendered layout, resolve CSS, execute JavaScript, or fetch resources.
- The table adapter accepts delimited text. It does not parse XLSX/ODS workbooks, evaluate formulas, or preserve formatting.
- The image adapter uses grayscale statistics and simple patch grids. It does not identify objects, OCR text, or infer scene semantics.
- PDF files are currently observable through the raw-byte adapter only; semantic document extraction is future work.
- Auto-detection is conservative convenience logic, not a secure file-type validator.
- Input size limits reduce accidental resource use but do not constitute a complete sandbox.

## Safe use

Do not use v0.0.1 anomaly or confidence values as the sole basis for security enforcement, medical diagnosis, legal conclusions, financial decisions, or other high-impact outcomes.

Treat input files as untrusted. Keep acquisition, parsing of complex formats, and network access behind explicit boundaries. Review source provenance before acting on any derived signal.

A future production implementation needs threat modeling, parser isolation, resource budgets, adversarial testing, data-retention rules, and calibration before deployment.
