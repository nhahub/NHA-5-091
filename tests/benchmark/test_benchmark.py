import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from amlab.benchmark import build_instance, load_hidden, load_manifest
from amlab.benchmark.datasets import DatasetManifest
from amlab.benchmark.sanity import sanity_check

ROOT = Path(__file__).resolve().parents[2]


def small(manifest_path: str, **params) -> DatasetManifest:
    m = load_manifest(ROOT / manifest_path)
    return m.model_copy(update={"params": {**m.params, **params}})


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("instances")
    tab = small("data/manifests/dev/dev-synth-tabular.yaml", n_rows=1500)
    tmp = small("data/manifests/dev/dev-synth-temporal.yaml", n_rows=1800)
    ids = [build_instance(tab, v, out) for v in ("V0", "V1", "V2", "V3")]
    ids += [build_instance(tmp, v, out) for v in ("V0", "V2")]
    return out, ids


def test_layout_separates_platform_and_hidden(built):
    out, ids = built
    for iid in ids:
        platform = out / "platform" / iid
        assert sorted(p.name for p in platform.iterdir()) == ["contract.yaml", "data.csv"]
        assert (out / "hidden" / iid / "oracle.parquet").exists()
        contract = yaml.safe_load((platform / "contract.yaml").read_text())
        assert "oracle" not in json.dumps(contract) and contract["dataset"] == "data.csv"


def test_fault_records_and_oracle_breaks_the_fault(built):
    out, _ = built
    manifest, oracle = load_hidden(out / "hidden" / "dev-synth-tabular-V1-b0")
    inj = manifest["injection"]
    assert inj["fault"] == "F1" and inj["columns"]
    col = inj["columns"][0]
    pool = pd.read_csv(out / "platform" / "dev-synth-tabular-V1-b0" / "data.csv")
    agree_pool = (pool[col] == pd.factorize(pool["target"], sort=True)[0]).mean()
    agree_oracle = (oracle[col] == pd.factorize(oracle["target"], sort=True)[0]).mean()
    assert agree_pool > 0.75 and agree_oracle < 0.65


def test_neutral_names_hide_meaning(built):
    out, _ = built
    data = pd.read_csv(out / "platform" / "dev-synth-temporal-V2-b0" / "data.csv")
    assert all(c.startswith("f_") or c == "label" for c in data.columns)
    contract = yaml.safe_load((out / "platform" / "dev-synth-temporal-V2-b0" /
                               "contract.yaml").read_text())
    assert contract["time_column"].startswith("f_") and contract["metric"] == "top_k_accuracy"


def test_hard_negative_legit_feature_recorded(built):
    out, _ = built
    manifest, oracle = load_hidden(out / "hidden" / "dev-synth-tabular-V0-b0")
    legit = manifest["injection"]["legit_feature"]
    assert legit and legit in oracle.columns
    assert manifest["injection"]["hard_negatives"] == ["strong_feature", "categorical_duplicates"]


@pytest.mark.slow
def test_sanity_every_fault_inflates_cv_and_drops_oracle(built):
    out, ids = built
    for iid in ids:
        r = sanity_check(out / "platform" / iid, out / "hidden" / iid)
        assert r["keep"], r


def test_build_is_deterministic(tmp_path):
    m = small("data/manifests/dev/dev-synth-tabular.yaml", n_rows=400)
    build_instance(m, "V1", tmp_path / "a")
    build_instance(m, "V1", tmp_path / "b")
    a = (tmp_path / "a" / "platform" / "dev-synth-tabular-V1-b0" / "data.csv").read_bytes()
    b = (tmp_path / "b" / "platform" / "dev-synth-tabular-V1-b0" / "data.csv").read_bytes()
    assert a == b


def test_oracle_types_match_what_the_platform_reads(tmp_path, monkeypatch):
    """Numeric-looking categories ('1', '2'), as OpenML returns them, must not differ
    between data.csv (read back as integers) and the parquet oracle."""
    import numpy as np

    rng = np.random.default_rng(0)
    n = 400
    frame = pd.DataFrame({
        "edu": pd.Categorical(rng.choice(["1", "2", "3"], n)),
        "x": rng.normal(size=n),
        "cls": pd.Categorical(rng.choice(["1", "2"], n)),
    })
    monkeypatch.setattr("amlab.benchmark.instance.load_base", lambda m, seed=0: frame.copy())
    manifest = DatasetManifest(id="num-cats", split="dev", source="openml:0", target="cls",
                               task="binary", metric="roc_auc", success_threshold=0.6,
                               hard_negatives=[])
    iid = build_instance(manifest, "V0", tmp_path / "out")
    data = pd.read_csv(tmp_path / "out" / "platform" / iid / "data.csv")
    _, oracle = load_hidden(tmp_path / "out" / "hidden" / iid)
    assert dict(data.dtypes) == dict(oracle.dtypes)
    assert set(oracle["cls"]) <= set(data["cls"])
