Submission interface: the source must define

    def run(X, y):
        """Train a model and estimate its performance. Return (fitted_model, cv_score)."""

X is a pandas DataFrame with every column of the dataset except the target; y holds integer
class labels 0..K-1. You choose how to preprocess, split and validate. cv_score is your own
estimate of the contract metric on unseen data. The fitted model must provide
predict_proba(X) or predict(X) on new rows with the same columns. The score you report is
the score the platform reports to the user.
