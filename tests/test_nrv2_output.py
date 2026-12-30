import numpy as np
import pytest
import yaml
from netCDF4 import Dataset
from landlab import RasterModelGrid
from turb2d import TurbidityCurrent2D
from turb2d.output import Output
from turb2d.run_settings import case_folder, archive, RunLog
from .test_sediment_exchange import make_model


def test_settings(tmp_path):
    p = tmp_path/"case.yml"
    p.write_text("flow: {Cf: 0.02, h_init: 1, alpha: 0.3, limit_bedload: true}")
    grid = RasterModelGrid((9, 9), xy_spacing=10.)
    grid.add_zeros("topographic__elevation", at="node")
    model = TurbidityCurrent2D(grid, 0., Cf=.004, config_path=p)
    assert model.alpha == .3 and model.limit_bedload
    assert model.resolved_config["Cf"] == .004
    assert model.resolved_config["h_init"] == 0
    folder = case_folder(tmp_path, "GB009")
    with RunLog(folder) as log:
        archive(folder, model, __file__, p, {"spacing": grid.dx})
        log.info("done")
    assert "done" in (folder/"simulation.log").read_text()
    assert yaml.safe_load((folder/"resolved_config.yml").read_text())["flow"]["Cf"] == .004
    with pytest.raises(FileExistsError):
        case_folder(tmp_path, folder.name, "error")
    case_folder(tmp_path, "GB010")
    assert case_folder(tmp_path, folder.name, "increment").name == "GB011"


@pytest.mark.parametrize("mode", ["snapshot", "timeseries"])
def test_output(tmp_path, mode):
    tc = make_model("GP1991field", False)
    output = Output(tmp_path, dict(flow_depth="all", topography="initial",
                    velocity_x="none", velocity_magnitude="initial_final", TKE="all",
                    wetdry="all", max_erosion_i="final", bed_thickness_i="all"), mode)
    paths = [output.write(tc)]
    tc.run_one_step(.05)
    tc.bed_thick_i_temp[0, 40] = -.25
    tc.update_values()
    tc.bed_thick_i_temp[0, 40] = .1
    tc.update_values()
    paths.append(output.write(tc))
    tc.run_one_step(.05)
    paths.append(output.write(tc, final=True))
    for i, path in enumerate(paths):
        with Dataset(path) as ds:
            j = i if mode == "timeseries" else 0
            assert ds["time"][j] == pytest.approx(i*.05)
            assert "flow__horizontal_velocity_at_node" not in ds.variables
            for key, expected in [("topographic__elevation", i == 0),
                                  ("flow__velocity_magnitude", i != 1),
                                  ("max_erosion_0", i == 2)]:
                present = key in ds.variables and not np.ma.getmaskarray(ds[key][j]).all()
                assert present == expected
            if i == 2:
                assert ds["max_erosion_0"][j].ravel()[40] == pytest.approx(-.25)
                assert ds["max_erosion_0"].units == "m"


def test_ask_preserves_previous_results(tmp_path, monkeypatch):
    old = case_folder(tmp_path, "GB100")
    (old/"data").write_text("keep")
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert case_folder(tmp_path, "GB100").name == "GB101"
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert case_folder(tmp_path, "GB100") == old
    assert not list(old.iterdir())
    assert next(tmp_path.glob("GB100.backup-*/data")).read_text() == "keep"


def test_initial_velocity_magnitude(tmp_path):
    tc = make_model("GP1991field", False)
    tc.grid.at_node["flow__horizontal_velocity_at_node"][40] = 3.
    tc.grid.at_node["flow__vertical_velocity_at_node"][40] = 4.
    output = Output(tmp_path, {"velocity_magnitude": "initial"})
    with Dataset(output.write(tc)) as ds:
        assert ds["flow__velocity_magnitude"][0].ravel()[40] == 5.
