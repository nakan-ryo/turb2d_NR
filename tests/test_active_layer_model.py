import numpy as np
import pytest
from .test_nrv2_transport import release


def test_active_layer_config(tmp_path):
    path = tmp_path/"config.yml"
    path.write_text("flow: {active_layer_model: legacy}")
    tc = release("original","cip",config_path=path,la=.1,lambda_p=.3)
    assert tc.resolved_config["active_layer_model"] == "legacy"
    ids = np.array([45,49,53])
    tc.bed_active_layer[:,ids] = np.array([[.2],[.8]])
    tc.bed_change_i[:,ids] = [[.01,-.01,0.],[.02,-.02,.03]]
    old = tc.bed_active_layer.copy()
    tc._update_active_layer(ids)
    expected = np.array([[0.,.4,1.e-7],[.7,.9,.8]])
    np.testing.assert_allclose(tc.bed_active_layer[:,ids],expected/expected.sum(axis=0),atol=1.e-14)
    np.testing.assert_equal(tc.bed_active_layer[:,46],old[:,46])
    assert release("original","cip",config_path=path,active_layer_model="corrected").active_layer_model=="corrected"


def test_default_layer():
    tc=release("original","cip",la=.1,lambda_p=.3)
    assert tc.active_layer_model=="corrected"
    tc.bed_active_layer[:,45]=[.2,.8]
    tc.bed_change_i[:,45]=[.01,.02]
    tc._update_active_layer(np.array([45]))
    np.testing.assert_allclose(tc.bed_active_layer[:,45],[.2+.004/.07,.8-.004/.07])


def test_legacy_excludes_tracer():
    tc=release("original","cip",salt=True,active_layer_model="legacy")
    tc.bed_active_layer[:,45]=[1.,0.]
    tc.bed_change_i[:,45]=[-.001,0.]
    tc._update_active_layer(np.array([45]))
    np.testing.assert_array_equal(tc.bed_active_layer[:,45],[1.,0.])


def test_invalid_layer():
    with pytest.raises(ValueError, match="active_layer_model"):
        release("original","cip",active_layer_model="unknown")


def test_fixed_substrate(tmp_path):
    path = tmp_path / "config.yml"
    path.write_text("flow: {substrate_model: initial}")
    tc = release("original", "cip", config_path=path, la=.1, lambda_p=.3)
    assert tc.resolved_config["substrate_model"] == "initial"
    ids = np.array([45, 49, 53])
    initial = tc.bed_active_layer[:, ids].copy()
    before = np.array([[.7, .6, .2], [.3, .4, .8]])
    tc.bed_active_layer[:, ids] = before
    change = np.array([[.001, .003, -.002], [-.006, -.001, .002]])
    tc.bed_change_i[:, ids] = change
    tc._update_active_layer(ids)
    flux = before.copy()
    flux[:, 0] = initial[:, 0]
    np.testing.assert_allclose(tc.bed_active_layer[:, ids],
                               before + (change - flux * change.sum(axis=0)) / .07)
    np.testing.assert_array_equal(tc._initial_substrate[:, ids], initial)
    assert release("original", "cip")._initial_substrate is None


def test_invalid_substrate():
    with pytest.raises(ValueError, match="substrate_model"):
        release("original", "cip", substrate_model="unknown")
    with pytest.raises(ValueError, match="corrected"):
        release("original", "cip", active_layer_model="legacy", substrate_model="initial")
