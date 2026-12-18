# Forge ML reproduction brief
Build a single-user Python 3.12 machine learning workbench for a student moving from notebooks to deployed classification. Deliver a complete runnable repository with offline assets, dependency pins, Windows and Linux launchers, optional Docker build, reproducible sample data and tests. Keep all user data local. Never load uploaded model binaries.

## Product
Use a responsive dark dashboard with accessible controls and four linked views. Overview shows the live version, accuracy, test size, request volume, model comparison and confusion matrix. Experiments supports named CSV uploads, hyperparameters, version selection, inspection and JSON export. Deployment provides a form generated from the active feature schema, sample inputs, API payload, class probabilities and rollback. Monitoring presents observed inference times, range alerts, prediction logs and release history. Every visible value must come from actual data. Show empty, loading, invalid-input and stale-version states.

## Engine
Use scikit-learn Wine for first launch and ship Iris for independent tests. Support numeric tabular CSV classification. Validate dimensions, numeric bounds, class counts and target before training. Compare standardized logistic regression, decision tree and random forest with deterministic splits. Keep preprocessing inside each training fold. Report three-fold training macro F1, held-out accuracy and macro F1, class labels, fit time and matrix. Record a content fingerprint. Compare only equivalent splits. Make repeat training append immutable versions. Automatically select an initial demo using validation F1. All subsequent switches require deliberate confirmation.

## Serving
Use FastAPI and local SQLite. Commit artifacts and metadata together. Expose state, training, release and prediction APIs. Enforce expected-version checks, transactional promotion, a reversible release history and strict prediction schemas. Log successful predictions with latency, class and count of out-of-training-range features. Explain limitations. Keep the default network binding on loopback.

## Acceptance
Work from an empty database. Test malformed CSV, schema mismatch, no rollback history, conflicting releases, parallel inference, persistence after full process restart and reversion to earlier input fields. Exercise the UI with a browser at desktop and narrow mobile widths. Download a real report. Correct an invalid target and retry without losing the file. Use a second dataset and verify isolation. Repeat after packaging. Document exactly which environments ran, what failed and any remaining limits.
