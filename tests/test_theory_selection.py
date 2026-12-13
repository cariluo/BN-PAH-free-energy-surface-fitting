from pathlib import Path
import runpy

import pytest

from bn_pah_fes.config import Parameters


@pytest.mark.parametrize("theory, input_dir", [
    ("eom-ccsdft", "data/eom-ccsdft"),
    ("CC2", "data/CC2"),
    ("ADC2", "data/ADC2"),
    ("PBE0", "data/TDDFT/PBE0"),
    ("revM11", "data/TDDFT/revM11"),
    ("SCAN", "data/TDDFT/SCAN"),
])
def test_selected_theory_drives_input_and_output(monkeypatch, tmp_path, theory, input_dir):
    import bn_pah_fes.cli as cli
    import bn_pah_fes.data as data

    class StopAfterLoading(Exception):
        pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "choose_theory", lambda: theory)
    monkeypatch.setattr(cli, "choose_parameters", lambda: (Parameters(),))

    def check_data_path(data_dir, n_samples):
        assert data_dir == Path(input_dir)
        assert (Path("results") / theory).is_dir()
        raise StopAfterLoading

    monkeypatch.setattr(data, "load_data", check_data_path)
    script = Path(__file__).resolve().parents[1] / "fit_free_energy.py"
    with pytest.raises(StopAfterLoading):
        runpy.run_path(str(script), run_name="__main__")
