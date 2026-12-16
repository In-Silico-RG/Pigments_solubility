# Material for task 1

Files taken from the thesis repository (`4.QSPR_PIGMENTOS`), copied here on 2026-12-16
without modification.

| File | What it is | Origin |
|---|---|---|
| `Dataset_logS_S_v4.csv` | The curated set of the thesis, 162 compounds. Columns: `block`, `InChIKey`, `SMILES`, `name`, `logS`, `n_independent` (independent sources), `spread` (spread between them), `single_source`, `sources`, `logS_v3`, `logS_buffer_median` (median of the buffer values, for contrast), `Familia`, `no_colorante`, `status_vs_v3`. | `data/processed/Dataset_logS_S_v4.csv` |
| `construir_S_v4.py` | The script that built it. **The curation criteria are numbered in the header of the file: start there.** | `scripts/construir_S_v4.py` |
| `S_v4_valores.csv` | The 457 values harvested before consolidation, one per row, with their source (`source`, `key`). This is what gives the real discrepancy between two independent sources for the same molecule. | `data/processed/integracion_2026-12/S_v4_valores.csv` |
| `S_v4_excluidos_regla.csv` | The 40 compounds that had a value but were excluded by the family rules, with their family and sources. | `data/processed/integracion_2026-12/S_v4_excluidos_regla.csv` |

None of these files is to be modified. They are the term of comparison.
