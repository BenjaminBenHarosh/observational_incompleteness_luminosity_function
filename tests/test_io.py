from pathlib import Path

import numpy as np
import pytest

from incompleteness.io import load_cleaned_table


def test_load_cleaned_csv(tmp_path: Path) -> None:
    cleaned = tmp_path / "cleaned.csv"
    cleaned.write_text(
        "r_mag,redshift,redshift_error\n17.0,0.1,0.0001\n18.0,0.2,0.0002\n",
        encoding="utf-8",
    )
    arr = load_cleaned_table(cleaned)
    assert arr.dtype.names is not None
    assert np.allclose(arr["r_mag"], np.array([17.0, 18.0]))


def test_load_cleaned_csv_rejects_missing_columns(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("r_mag,redshift\n17.0,0.1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_cleaned_table(bad)
