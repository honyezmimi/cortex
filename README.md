# CORTEX · AutoML Studio

**Which model should I use for this spreadsheet?** CORTEX trains several models on labelled CSV data, compares them with a simple baseline and lets you test the winner in your browser. No account, external AI service or API key is required.

[Open the interactive studio](https://honyezmimi.github.io/cortex/) · [Shipment data](docs/shipments.csv) · [Retail data](docs/sales.csv) · [Python API](api.py)

## Two experiments to try

**Will this shipment be late?** Choose Shipment delays. Set the journey to 800 km, the weather to Storm and the promised time to 12 hours. Try 48 hours instead. The output is a category. Open the test mistakes to find examples the model got wrong.

**How many units might a shop sell?** Choose Shop sales. Hold price and promotion steady while changing expected visitors. The output is a number. Compare the typical error with the size of the order you are considering.

Both examples are fictional. [generate.py](generate.py) creates 600 independent records for each with deliberate noise. No customer records are included.

## Measured results

| Sample | Winner | Constant validation | Winner validation | Winner test |
|---|---|---:|---:|---:|
| Shipments · balanced accuracy ↑ | Random forest | 50.0% | 91.1% | 95.4% |
| Retail · mean absolute error ↓ | 7 nearest neighbours | 35.63 units | 8.46 units | 9.24 units |

Each run used 360 rows for fitting, 120 for selection and 120 for testing. Balanced accuracy averages the fraction correctly identified within each class. The shipment winner misclassified five of 120 test rows. Mean absolute error measures the average size of a miss in the target's units. Synthetic results do not establish expected performance on a business dataset.

## How a spreadsheet becomes a model

~~~mermaid
flowchart TD
  A[CSV and target] --> B[Split independent rows]
  B --> C[Fit preprocessing on training data]
  C --> D[Baseline, tree, neighbours and forest]
  D --> E[Select on validation results]
  E --> F[Test the selected model]
  F --> G[Explore errors and feature reliance]
  F --> H[Export for local prediction]
  H --> I[Evaluate fresh labelled examples]
~~~

1. **Choose a question.** The last column is the initial target. Numeric outcomes with more than ten distinct values suggest regression. Override the suggestion for counts or numeric labels. Remove anything unknown at decision time. For example, actual delivery time would give away whether a shipment arrived late.
2. **Keep evaluation separate.** [core.js](docs/core.js) uses a seeded random split, stratified by outcome for classification. The training fold alone determines numeric medians, means, scales and category vocabularies. Blank categories use the mode. Browser scoring of unseen categories uses an all-zero block. The local API rejects unknown categories.
3. **Train in a background worker.** Compare a constant majority or median, a depth-five decision tree, seven nearest neighbours and a 21-tree random forest. Trees use up to ten candidate thresholds per column and a minimum of four rows per leaf. The baseline can win. Validation ties favour earlier candidates.
4. **Inspect the winner.** The final test set scores only the chosen model. Shuffle each test column once and measure the loss in performance. A large change suggests reliance, not causation. Negative values can occur through noise. Repeatedly optimising after viewing test scores compromises the estimate.
5. **Monitor new outcomes.** Upload a separate labelled CSV with identical headers in the monitoring panel. Compare the score against the original test. A decline warrants investigation. Retraining is manual and replaces the experiment. The application never silently promotes an updated model.

## Importing your own data

Use an anonymised, comma-separated file up to 3 MB with 2–24 distinct headers, one record per line and 50–3,000 rows. Include at least 50 nonblank outcomes. Classification supports 2–10 classes with at least five records each. Use plain decimal numbers and short categories. The parser supports quoted commas and escaped quotes. Multiline fields are unsupported.

Common ID headings, constant columns, exact target copies and text fields with over 16 training levels are skipped. The encoded feature limit is 80. Inspect your columns manually for indirect leakage, duplicate entities and sensitive data. This random split is for independent rows. Time series and repeated records from the same customer need different splits.

**Privacy.** Imports are processed in the current tab. Downloaded JSON can contain private labels, category names and evaluation outcomes. A nearest-neighbour model stores encoded training examples. Protect these files like the original data. Do not commit them to GitHub.

## Run locally

From the repository root serve the static application, then visit http://127.0.0.1:8000.

~~~sh
python -m http.server 8000 --bind 127.0.0.1 --directory docs
~~~

### Use the model in another application

Click **Download model** and save the trusted export as `cortex-model.json` at the repository root. Start the local API using Python 3.12.

~~~sh
python -m pip install -r requirements.txt
python -m uvicorn api:app --port 8001
~~~

Check [the input schema](http://127.0.0.1:8001/schema) and use [the API explorer](http://127.0.0.1:8001/docs) to send a POST request to /predict. For the default shipment model use this JSON.

~~~json
{"distance_km":800,"weather":"Storm","load_pct":90,"promised_hours":12}
~~~

Supply all selected fields. Use null to apply training defaults. Restart after replacing the export. This unauthenticated local service is for development only. The public dashboard runs independently.

### Reproduce the checks

With Node.js 22+ and the Python requirements installed, run

~~~sh
python generate.py
node --test test.js
python -m unittest -v
~~~

The eight JavaScript tests cover partitioning, training isolation, feature exclusions, metrics, imputation, inference, winner selection and input validation. Two Python tests compare 120 browser-engine predictions with FastAPI, split evenly across both samples.

Built with AI-assisted development for hands-on practice in automated machine learning and product engineering.
