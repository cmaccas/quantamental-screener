"""Monthly Fama-French 5 factors + momentum from Ken French's data library."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "mom": "F-F_Momentum_Factor_CSV.zip",
}


def _parse_monthly(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    header, rows, started = None, [], False
    for i, line in enumerate(lines):
        parts = [p.strip() for p in line.split(",")]
        if parts and len(parts[0]) == 6 and parts[0].isdigit():
            if not started:
                header = [p.strip() for p in lines[i - 1].split(",")]
                started = True
            rows.append(parts)
        elif started:
            break  # monthly block ends; annual block follows
    df = pd.DataFrame(rows, columns=["month"] + header[1:])
    df["month"] = pd.to_datetime(df["month"], format="%Y%m") + pd.offsets.MonthEnd(0)
    df = df.set_index("month").apply(pd.to_numeric, errors="coerce") / 100.0
    df.columns = [c.strip().replace("Mom", "MOM") for c in df.columns]
    return df


def download_factors(cache_dir: str | Path = ".cache") -> pd.DataFrame:
    """Columns: Mkt-RF, SMB, HML, RMW, CMA, RF, MOM (monthly, decimal)."""
    import requests

    frames = []
    for key, fname in FILES.items():
        path = Path(cache_dir) / fname
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            r = requests.get(BASE + fname, timeout=60)
            r.raise_for_status()
            path.write_bytes(r.content)
        with zipfile.ZipFile(path) as z:
            text = z.read(z.namelist()[0]).decode("latin-1")
        frames.append(_parse_monthly(text))
    return pd.concat(frames, axis=1, join="inner")
