import ast
import pytest
import yaml

from batch_settings import PROJECT, SCRIPT, assignments, generate, prepare, read_cases, write_csv


def make(tmp_path, **fields):
    work = tmp_path / "settings"
    prepare(dict(dirname="GB701", **fields), work, SCRIPT.read_text(encoding="utf-8"),
            (PROJECT / "config.yml").read_text(encoding="utf-8-sig"), 2, tmp_path)
    source = (work / SCRIPT.name).read_text(encoding="utf-8")
    cfg = yaml.safe_load((work / "config.yml").read_text(encoding="utf-8"))
    return assignments(source), cfg, source


def test_case_settings(tmp_path):
    settings, cfg, source = make(tmp_path, Cf="0.003", ewc="", threads="3",
        Ds_1="1e-5", xlim="[-56,-55]", obs_csv="None", spacing="500",
        initial_filename="input.tif", **{"output_variables.max_erosion_i": "final"})
    assert cfg["flow"]["Cf"] == .003 and cfg["flow"]["ewc"] == 1
    assert ast.literal_eval(settings["Ds"])[1] == 1e-5
    assert ast.literal_eval(settings["threads"]) == 3
    assert ast.literal_eval(settings["obs_csv"]) is None
    assert "xlim = [-56, -55]" in source
    assert "initial_filename = 'input.tif'" in source
    assert ast.literal_eval(settings["output_variables"])["max_erosion_i"] == "final"


@pytest.mark.parametrize("fields", [dict(Cff="1"), dict(Ds_9="0.2"),
    dict(Ds="[1,2]", Ds_1="2"), dict(threads="0"), dict(random_sw="True"),
    dict(water_entrainment="maybe"), dict(Cf="bad")])
def test_reject_bad_settings(tmp_path, fields):
    with pytest.raises(ValueError):
        make(tmp_path, **fields)


def test_random_csv(tmp_path):
    rows = generate(3, 42, "rectangle", "GB", 3)
    assert rows == generate(3, 42, "rectangle", "GB", 3)
    path = tmp_path / "test.csv"
    write_csv(path, rows)
    cases = read_cases(path)
    assert list(cases) == ["GB001", "GB002", "GB003"]
    assert ast.literal_eval(cases["GB001"]["Ds"]) == rows[0]["Ds"]
    write_csv(path, rows + rows)
    with pytest.raises(ValueError):
        read_cases(path)


def test_scalar_coefficient_csv(tmp_path):
    _, cfg, _ = make(tmp_path, kappa_scalar="0.005")
    assert cfg["flow"]["kappa_scalar"] == .005


def test_legacy_active_layer_csv(tmp_path):
    _, cfg, _ = make(tmp_path, active_layer_model="legacy")
    assert cfg["flow"]["active_layer_model"] == "legacy"


def test_substrate_csv(tmp_path):
    _, cfg, _ = make(tmp_path, substrate_model="initial")
    assert cfg["flow"]["substrate_model"] == "initial"
