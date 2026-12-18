# Acceptance report
Linux, Python 3.12, local HTTP service and headless Chromium. Automated black-box checks using isolated temporary databases. Repeated after formatting and adding cross-validation.

- API lifecycle passed. Three seeded runs, matrix totals and accuracy consistency, CSV training, release, stale request rejection, out-of-range prediction, probability sum, full server restart and rollback.
- Parallel run passed. 48 predictions with eight workers, 48 logs, consistent classifications. Two simultaneous releases with one expected version yielded one success and one conflict.
- Rejection tests passed. Missing fields, invalid model/depth, missing version, empty history, malformed datasets, nonfinite features, duplicate names, single class and cross-origin POST.
- Browser flow passed at 1340 × 870 and 390 × 870. Export, empty upload, wrong target, correction, training, deployment, prediction alert, rollback, monitoring, Iris logistic regression, reload and horizontal viewport checks. Chromium was provisioned separately after the system launcher failed.
- Windows launcher, Fedora-specific setup, Docker build, physical phones and long-running traffic were not tested. No independent human QA or security audit.

Run from the project directory with application dependencies installed. Keep ports 18790 and 18791 free.

    python test_api.py
    python -m pip install playwright
    python -m playwright install chromium
    python browser_test.py

CHROME_BIN can select an installed Chromium executable. Browser tests use a disposable service. The browser suite polls the service for readiness.

Additional release checks passed for the 30-request drift threshold, total variation calculation, and retrain.py with the Iris CSV. GitHub Actions configuration has not yet run remotely.

The final suite also covers stale deployment forms across two browser tabs, per-feature drift and recovery from a verified SQLite snapshot. A clean Linux Python 3.12 environment was installed from requirements.txt and checked with pip check.
