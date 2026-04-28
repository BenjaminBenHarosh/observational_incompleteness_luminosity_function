from pathlib import Path

from click.testing import CliRunner
import pytest

import incompleteness.cli as cli_module


def test_cli_invokes_pipeline(monkeypatch) -> None:
    called = {}

    class DummySummary:
        alpha_plain = 0.0
        alpha_inc = 0.0

    def fake_run_pipeline(**kwargs):
        called.update(kwargs)
        return [DummySummary()]

    monkeypatch.setattr(cli_module, "run_pipeline", fake_run_pipeline)
    runner = CliRunner()
    result = runner.invoke(
        cli_module.cli,
        [
            "--data",
            "data/SDSS_16_r-band_galaxy_data.csv",
            "--output",
            "results_test",
            "--n-boot",
            "3",
            "--m0",
            "17.6",
            "--highz-m0",
            "19.1",
            "--fixed-m0",
            "--n-bins",
            "12",
            "--min-r-mag",
            "0.0",
            "--z-bin-edges",
            "0.0,0.2,0.5",
            "--output-table-format",
            "csv",
            "--run-mode",
            "from-cleaned",
            "--cleaned-data",
            "results_test/intermediate/cleaned_data.csv",
            "--random-seed",
            "13",
            "--incompleteness-mode",
            "fit-m0",
            "--m0-min",
            "16.0",
            "--m0-max",
            "20.0",
            "--hist-bin-rule",
            "sturges",
            "--no-progress",
        ],
    )

    assert result.exit_code == 0
    assert called["data_csv"] == Path("data/SDSS_16_r-band_galaxy_data.csv")
    assert called["output_dir"] == Path("results_test")
    assert called["n_boot"] == 3
    assert called["base_m0"] == 17.6
    assert called["highz_m0"] == 19.1
    assert called["use_adaptive_m0"] is False
    assert called["n_bins"] == 12
    assert called["min_r_mag"] == 0.0
    assert called["z_bin_edges"] == "0.0,0.2,0.5"
    assert called["output_table_format"] == "csv"
    assert called["run_mode"] == "from-cleaned"
    assert called["cleaned_data"] == Path("results_test/intermediate/cleaned_data.csv")
    assert called["random_seed"] == 13
    assert called["incompleteness_mode"] == "fit-m0"
    assert called["m0_bounds"] == (16.0, 20.0)
    assert called["hist_bin_rule"] == "sturges"
    assert called["show_progress"] is False


@pytest.mark.parametrize(
    ("args", "expected_level"),
    [
        ([], "INFO"),
        (["--verbose"], "DEBUG"),
    ],
)
def test_cli_configures_logging_level(monkeypatch, args, expected_level) -> None:
    configured_levels: list[str] = []

    def fake_remove() -> None:
        return None

    def fake_add(sink, level, format):  # noqa: A002
        configured_levels.append(level)
        assert callable(sink)
        assert "{level: <8}" in format
        return 1

    class DummySummary:
        alpha_plain = 0.0
        alpha_inc = 0.0

    monkeypatch.setattr(cli_module.logger, "remove", fake_remove)
    monkeypatch.setattr(cli_module.logger, "add", fake_add)
    monkeypatch.setattr(cli_module, "run_pipeline", lambda **kwargs: [DummySummary()])

    runner = CliRunner()
    result = runner.invoke(cli_module.cli, args)

    assert result.exit_code == 0
    assert configured_levels == [expected_level]
