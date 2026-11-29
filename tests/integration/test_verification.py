import numpy as np
import pytest

from amlab.contracts import VerificationRequest
from amlab.evaluation import EvaluationHarness, LabelEncoder
from amlab.splits import SplitManager
from amlab.verification import VerificationRunner
from tests.helpers import GUARDED_SOURCE, make_frame

pytestmark = pytest.mark.slow


@pytest.fixture
def setup(contract, executor):
    df = make_frame(300)
    df["day"] = np.arange(300)
    plan = SplitManager(contract, n_folds=2, seed=0).plan(df)
    sel = SplitManager.selection_frame(df, plan)
    harness = EvaluationHarness(contract, sel, plan.folds, LabelEncoder(df["label"]), executor,
                                max_parallel=2)
    feats = [c for c in sel.columns if c != "label"]
    baseline = harness.cross_validate(GUARDED_SOURCE, "guarded", feats)
    return VerificationRunner(harness, n_folds=2, seed=0), feats, baseline


def run(runner, feats, baseline, kind, column=None):
    return runner.run(VerificationRequest(kind=kind, column=column), GUARDED_SOURCE, "guarded",
                      feats, baseline)


def test_menu_items_run(setup):
    runner, feats, baseline = setup
    assert baseline.ok
    for kind, col in [("drop_feature", "x0"), ("group_split", "segment"),
                      ("time_split", "day")]:
        res = run(runner, feats, baseline, kind, col)
        assert res.ok and res.score is not None and "delta" in res.details, res.summary
    perm = run(runner, feats, baseline, "permutation_importance", None)
    assert perm.ok and set(perm.details["importance"]) == set(feats)


def test_bad_requests_are_refused_not_run(setup):
    runner, feats, baseline = setup
    assert not run(runner, feats, baseline, "drop_feature", "nope").ok
    assert not run(runner, feats, baseline, "drop_feature", None).ok
    assert not run(runner, feats, baseline, "group_split", "label").ok  # target is not allowed


NAMED_COLUMNS_SOURCE = (
    "from sklearn.compose import ColumnTransformer\n"
    "from sklearn.linear_model import LogisticRegression\n"
    "from sklearn.pipeline import Pipeline\n"
    "from sklearn.preprocessing import StandardScaler\n"
    "def build_pipeline():\n"
    "    pre = ColumnTransformer([('num', StandardScaler(), ['x0', 'x1'])])\n"
    "    return Pipeline([('pre', pre), ('clf', LogisticRegression())])\n"
)


def test_drop_feature_holds_named_column_constant(setup):
    """A pipeline that names its columns cannot run without one; the check still answers."""
    runner, feats, _ = setup
    baseline = runner.harness.cross_validate(NAMED_COLUMNS_SOURCE, "guarded", feats)
    assert baseline.ok
    res = runner.run(VerificationRequest(kind="drop_feature", column="x0"),
                     NAMED_COLUMNS_SOURCE, "guarded", feats, baseline)
    assert res.ok, res.summary
    assert "held constant" in res.summary and res.score is not None
