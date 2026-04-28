"""I/O helpers for SDSS assignment data."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_sdss_csv(path: str | Path) -> np.ndarray:
    """Load SDSS csv with expected columns: ID,r_mag,redshift,redshift_error."""
    path = Path(path)
    data = np.genfromtxt(
        path,
        delimiter=",",
        names=True,
        skip_header=1,
        dtype=None,
        encoding="utf-8",
        comments="#",
    )
    return data


def load_cleaned_table(path: str | Path) -> np.ndarray:
    """Load cleaned data from CSV or Parquet into structured ndarray."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        import pandas as pd

        frame = pd.read_parquet(path)
        required = {"r_mag", "redshift", "redshift_error"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing required columns in cleaned parquet: {sorted(missing)}")
        return frame[list(sorted(required))].to_records(index=False)

    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8")
    if data.dtype.names is None:
        raise ValueError(f"Could not parse cleaned CSV table: {path}")
    missing = {"r_mag", "redshift", "redshift_error"} - set(data.dtype.names)
    if missing:
        raise ValueError(f"Missing required columns in cleaned csv: {sorted(missing)}")
    return data

