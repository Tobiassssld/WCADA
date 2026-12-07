# Reproducibility and revision notes

## Validation and verification scope

Initial validation environment: Python 3.13.5, NetworkX 3.6.1, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8.

- Initial unit-test run: 6 passed, 1 skipped because Infomap was unavailable.
- Subsequent local unit-test run: all 7 tests passed, including the Infomap partition and node-label mapping test. The suite covers CADA/WCADA scoring, partition validation, metrics and ensemble, OddBall, anomaly injection and synthetic email headers.
- Synthetic experiment 1 and 2: both completed with 300 nodes, one repetition, seed 42, Louvain-only mode. These runs validate execution, not scientific conclusions.
- The local Infomap unit test verifies partition coverage and node-label mapping on a small graph. End-to-end synthetic runs with Infomap, full-size synthetic experiments and complete Enron corpus runs remain unverified.

## Scientific limitations

Original reported outcomes must be interpreted in light of the historical implementation discrepancies. Revised results may differ and must be generated before making updated performance claims. Synthetic anomalies are stylized; anomaly rankings in the Enron graph do not establish wrongdoing. The replacement and weight-injection heuristics retain the course design, including possible interactions between injected anomalies. LFR generation is stochastic and may fail for some sizes and seeds. The repository does not establish a validated social-bot or fraud detector.

The original result arrays have shapes `(10, 5, 3, 5)` (detector comparison) and `(10, 6, 3)` (ensemble sweep). Original plots use historical labels including CADAW; the revised plots use WCADA consistently.
