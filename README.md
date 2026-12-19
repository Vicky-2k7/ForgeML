# Forge ML
A single-user classification lab. Train and compare models, promote one to a local HTTP endpoint, investigate predictions and restore the previous release.

## Project scope and development

The core workflow fits classifiers, compares validation scores, serves a selected model and preserves earlier versions. Wine and Iris are teaching datasets from UCI via scikit-learn. Their scores describe these specific splits. Evaluate new applications with independent, representative data.

AI-assisted development included the web interface, browser tests and monitoring code. The drift charts compare distributions. Confirm any suspected loss of accuracy with fresh labeled examples before changing the live model.

## Run
Extract the whole ZIP into a writable folder. Use Python 3.12 with internet on first setup. Windows users can double-click Start-Windows.bat. On Fedora run `sh start.sh`. The app opens in your default browser. Keep the terminal running and press Ctrl+C to stop. If the browser opens early, refresh after startup. No API keys required.

Manual setup in a fresh virtual environment

    python -m pip install -r requirements.txt
    python app.py

Optional container

    docker build -t forge-ml .
    docker run --rm -p 127.0.0.1:8790:8790 -v forge-data:/data forge-ml

## First experiment
1. Open Overview and inspect the first three Wine models. The initial live model has the highest mean training cross-validation score. Ties favor the latest version.
2. Select New experiment → Upload CSV. Choose iris.csv, enter species as target, leave Compare all selected and train.
3. In Experiments compare the three new runs. The dataset fingerprint includes feature order, row order, labels and target name. Inspect opens the confusion matrix and downloadable JSON metadata.
4. Deploy an Iris model. Confirm the change of schema. In Deployment run the prefilled sample, then change a measurement to 999 and repeat. Check the range alert in Monitoring.
5. Roll back in Deployment. The Wine input fields return. Restart the app to check persistence.

## Model protocol
The split is stratified with 25% held out, seed 42. Three-fold stratified validation runs only on the training subset. Scaled logistic regression fits a separate scaler in each fold. The tree and 80-tree random forest use the chosen maximum depth. Fit time includes final fitting and held-out prediction, excluding validation. Macro F1 gives each class equal weight. Each matrix row is an actual class, each column a prediction. Probabilities are uncalibrated. Repeated model selection using test scores can inflate results. Use fresh unseen data for final claims.

Use independent observations with numeric features, 40–20,000 records, 1–50 columns excluding the target and 2–12 classes with at least five records each. UI upload limit is 1 MB. Supply a UTF-8 CSV with headers. Remove identifiers, time dependencies and leakage before training. Missing values are rejected. Use New experiment again to retrain with updated data.

## Integration
Open /docs for interactive API access (Swagger assets require internet). GET /state returns registry metadata, live ID, release history, last 100 successful requests and live-version aggregates. POST /train accepts {} for Wine or JSON fields csv (actual CSV text), target, name, model (Linear, Tree, Forest or Compare all) and depth. POST /release accepts expected (current numeric version) and version (desired numeric ID), or expected and rollback set to true. POST /predict uses the exact version and features object shown in Deployment. Refresh after a 409. In-flight predictions keep their original version.

## Boundaries
Run only on a trusted local machine with one server process. No account isolation, hosted deployment or authentication. Never use an untrusted forge.db. It holds internally serialized Python models, class names, example values, metadata and prediction logs. Back up with the service stopped. Keep library versions consistent. The logs grow with usage. Range alerts count values beyond training minima and maxima. They cannot establish population drift or model accuracy after release. Mean latency excludes network time. Use the retraining command below with an external scheduler.

## Data credits
Wine by S. Aeberhard and M. Forina, UCI Machine Learning Repository, https://doi.org/10.24432/C5PC7J. Iris by R. Fisher, UCI Machine Learning Repository, https://doi.org/10.24432/C56C76. Both via scikit-learn. Iris exported with class names and headers. UCI data license https://creativecommons.org/licenses/by/4.0/.

## Monitoring and retraining
Monitoring compares the live version’s last 200 predicted classes to its training labels using total variation distance (half the sum of absolute differences between class shares). The readout starts after 30 predictions. A score of zero means matching proportions. This measures output mix, not input drift or model quality. Old versions without a baseline need retraining.

With the local service running, execute `python retrain.py iris.csv species` or schedule it using Task Scheduler or cron with absolute paths to your environment’s Python, the script and your current labeled CSV. Each invocation creates three new candidates. Inspect them before deployment. Repeated invocations on identical data create duplicate runs.

## Input monitoring
For newly trained versions, Monitoring also ranks feature shifts by total variation distance. Training quantiles define the bins, with separate bins below and above training bounds. SQLite retains bin indices for the latest 200 requests per version. No raw request vectors are written to this table. A single repeated sample can create a large shift. Use representative traffic and check labeled outcomes before making a release decision.

## Recovery
Run `python backup.py snapshot.db` from the project folder using the same environment as the app. It copies the live SQLite database, verifies integrity and refuses to overwrite an existing file. Keep snapshots private. To restore, stop Forge ML, rename forge.db to previous.db and copy your trusted snapshot to forge.db. Restart with the same Python dependencies. If using FORGE_DB, use that configured path instead. Never open a database from an untrusted source.
