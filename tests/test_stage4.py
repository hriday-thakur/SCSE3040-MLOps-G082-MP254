import numpy as np
import pandas as pd
import pytest

from mp254.stage4 import _psi_bin_edges, psi, should_promote_v2

def test_psi_uses_exactly_ten_bins_for_discrete_reference_values():
    assert len(_psi_bin_edges(pd.Series([0,1,2,3,4,5,6,7,8]), bins=10)) == 11

def test_psi_is_zero_for_identical_distributions():
    values = pd.Series([0,0,1,2,3,4,5,6,7,8])
    assert np.isclose(psi(values, values), 0.0)

def test_psi_is_positive_when_the_distribution_shifts():
    assert psi(pd.Series([0,1,2,3,4,5,6,7,8]*10), pd.Series([6,7,8]*30)) > 0

@pytest.mark.parametrize("v1,v2,expected", [
    (100, 92.000001, False),
    (100, 92, True),
    (100, 80, True),
    (0, 0, False),
    (0, 1, False),
])
def test_promotion_threshold(v1, v2, expected):
    assert should_promote_v2(v1, v2) is expected

def test_psi_is_finite_for_shifted_data():
    value = psi(pd.Series([1,2,3,4,5]), pd.Series([2,3,4,5,6]))
    assert np.isfinite(value) and value >= 0


def test_registered_baseline_uses_version_one_and_not_service_model(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from mp254 import stage4
    artifact = tmp_path / "mlruns" / "1" / "models" / "m-original" / "artifacts"
    artifact.mkdir(parents=True)
    (artifact / "MLmodel").write_text("metadata")
    (artifact / "model.pkl").write_text("baseline")
    class Client:
        def get_model_version(self, name, version):
            assert version == "1"
            return SimpleNamespace(source="models:/m-original")
    monkeypatch.setattr(stage4.mlflow.sklearn, "load_model", lambda path: path)
    assert stage4.load_registered_model(Client(), 1, tmp_path) == str(artifact.resolve())


def test_missing_baseline_artifact_fails_closed(tmp_path):
    from types import SimpleNamespace
    from mp254.stage4 import load_registered_model
    class Client:
        def get_model_version(self, name, version):
            return SimpleNamespace(source="models:/m-missing")
    with pytest.raises(FileNotFoundError):
        load_registered_model(Client(), 1, tmp_path)
