"""Count what the LIDC-IDRI collection actually contains (step 03 gate inputs).

`idc-index` 0.13.2 changed its API: `fetch_index()` now takes the name of an ancillary
index to download, and the main table is queried through `sql_query()`. The counts below
decide whether the step 03 gate targets are met, so they are read before any download runs.

On the instance: `.venv/bin/python scripts/probe_lidc_counts.py`
"""

from __future__ import annotations

import sys

SUMMARY = """
SELECT COUNT(*) AS n_slices, COUNT(DISTINCT SeriesInstanceUID) AS n_series,
       COUNT(DISTINCT PatientID) AS n_patients, COUNT(DISTINCT StudyInstanceUID) AS n_studies,
       ROUND(SUM(series_size_MB) / 1024.0, 1) AS total_gb
FROM index
WHERE PatientID LIKE 'LIDC-IDRI-%' AND Modality = 'CT'
"""

PER_PATIENT = """
SELECT n_series, COUNT(*) AS n_patients FROM (
  SELECT PatientID, COUNT(DISTINCT SeriesInstanceUID) AS n_series
  FROM index WHERE PatientID LIKE 'LIDC-IDRI-%' AND Modality = 'CT'
  GROUP BY PatientID
) GROUP BY n_series ORDER BY n_series
"""

SAMPLE = """
SELECT PatientID, StudyInstanceUID, SeriesInstanceUID, Modality, instanceCount,
       ROUND(series_size_MB, 2) AS size_mb
FROM index WHERE PatientID LIKE 'LIDC-IDRI-%' AND Modality = 'CT'
LIMIT 3
"""


def main() -> int:
    from idc_index import IDCClient  # noqa: PLC0415

    client = IDCClient()
    print(f"idc data version: {client.get_idc_version()}")

    schema = client.get_index_schema("index")
    cols = list(schema["columns"] if isinstance(schema, dict) and "columns" in schema else schema)
    print(f"index schema keys: {cols[:40]}")

    print()
    print("== LIDC-IDRI, modality CT ==")
    print(client.sql_query(SUMMARY).to_string(index=False))

    print()
    print("CT series per patient:")
    print(client.sql_query(PER_PATIENT).to_string(index=False))

    print()
    print(client.sql_query(SAMPLE).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
