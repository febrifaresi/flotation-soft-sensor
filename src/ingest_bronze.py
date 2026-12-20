"""Bronze: land the Kaggle CSV as Parquet, as delivered (decimal commas parsed, nothing removed).

Adds lineage (_row, the 1-based row number in the CSV) and writes a manifest with the SHA-256
of the zip and of the CSV inside it.
"""
import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone

import pandas as pd

from config import BRONZE, RAW_MEMBER, RAW_ZIP


def ingest() -> pd.DataFrame:
    if not RAW_ZIP.exists():
        raise FileNotFoundError(f"Put the Kaggle download at {RAW_ZIP}")
    BRONZE.mkdir(parents=True, exist_ok=True)
    zbytes = RAW_ZIP.read_bytes()
    with zipfile.ZipFile(io.BytesIO(zbytes)) as z:
        raw = z.read(RAW_MEMBER)
    df = pd.read_csv(io.BytesIO(raw), decimal=",", dtype={"date": str})
    df["_row"] = range(1, len(df) + 1)
    df.to_parquet(BRONZE / "flotation_raw.parquet", index=False)
    man = {"ingested_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
           "zip": {"file": RAW_ZIP.name, "bytes": len(zbytes), "sha256": hashlib.sha256(zbytes).hexdigest()},
           "csv": {"file": RAW_MEMBER, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()},
           "rows": len(df), "columns": len(df.columns) - 1}
    (BRONZE / "_manifest.json").write_text(json.dumps(man, indent=2))
    print(f"bronze  flotation_raw  {len(df):,} rows x {len(df.columns) - 1} columns")
    return df


if __name__ == "__main__":
    ingest()
