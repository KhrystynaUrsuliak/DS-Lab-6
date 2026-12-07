# DS Lab 6 — Clustering and Dimensionality Reduction

Implementation of [UNI-DS/DS-Lab-6](https://github.com/UNI-DS/DS-Lab-6) using the supplied UCI Wine Quality datasets (1,599 red and 4,898 white observations).

## Setup (Windows PowerShell)

Python 3.11 or 3.12 is recommended. From the repository root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux/macOS, use `source venv/bin/activate`.

## Run

```powershell
python src/tasks.py
```

The script prints dataset sizes, PCA shape, silhouette scores for k=2 through k=10, the optimal cluster count and cluster sizes. It displays and saves two Matplotlib figures: clusters.png and silhouette_scores.png.

## Method

1. Load the two semicolon-delimited CSV datasets, validate the expected numeric columns, discard incomplete or nonfinite records and add the type column. Original duplicate observations are retained.
2. Remove observations outside Q1 - 1.5*IQR or Q3 + 1.5*IQR for any of the 11 physicochemical features. Compute all bounds on the original combined dataset.
3. One-hot encode the type variable; exclude quality ratings from clustering.
4. Standardize the remaining features with StandardScaler.
5. Apply PCA to reduce the standardized features to two dimensions.
6. Fit K-means with random_state=42 and n_init=10 for each candidate k from 2 through 10. Compute full-dataset silhouette coefficients and retain the model with the highest score.

The optional cluster-count optimization is included. Silhouette coefficients assess the separation and cohesion of clusters in the PCA space; they are not classification accuracy or a measure of predictive performance. The original starter exposes scale_features(X_train); an optional X_test argument also supports the two-input form described in the README, without fitting on test data.

## Tests

```powershell
python -m pytest tests/ -v
```

The four original university tests are retained. GitHub Actions is configured to execute them and run the demonstration with a non-interactive plotting backend. The original CSV files remain unchanged.
