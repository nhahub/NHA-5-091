Pipeline interface (enforced): the source must define

    def build_pipeline():
        """Return an UNFITTED scikit-learn-compatible estimator."""

The platform calls build_pipeline(), fits the estimator on each training fold with
`fit(X, y)` and predicts the held-out fold with `predict_proba(X)` (or `predict(X)`).
X is a pandas DataFrame holding only the allowed feature columns (numeric, boolean, string or
datetime-like values, possibly missing). y holds integer class labels 0..K-1. Because the
platform fits the whole pipeline inside each fold, all preprocessing, encoding and feature
selection must live inside the returned estimator. Validation scores come from the platform.
