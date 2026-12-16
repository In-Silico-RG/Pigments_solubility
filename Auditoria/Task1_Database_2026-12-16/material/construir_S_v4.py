"""Build S v4: one aqueous logS per colorant constitution (criteria chosen 2026-12-03, AC: "select the best options here!").

Criteria
 1. Medium: equilibrium values in water only. ChEMBL rows enter only from assays classed water_unspecified by
    auditoria_ensayos_chembl_S_v3.py (kinetic, nephelometric, spiked/short, buffer and biological-medium assays out).
    Harvested records enter when integrar_datos_2026-12.py marked them usable (water, 288-308 K or unstated, not censored,
    not kinetic, not predicted/implausible/do-not-use). Buffer values are kept apart for a sensitivity column.
 2. One value per molecule: median of independent values. One ChEMBL assay = one value; one DOI = one value;
    values within 0.02 log of each other are one datum copied between databases.
    Two values only and |difference| > 1 log -> unresolved, excluded (same rule as S v3).
 3. Single-source molecules accepted (flag single_source) unless the one value comes from a secondary or
    abstract-only reading in the literature files.
Eligible constitutions: first InChIKey block in pigment_rule_blocks.csv (the family rules).

Corrections: integracion_2026-12/S_v4_correcciones.csv (drop_quality rows removed; flag_not_colorant -> column
  no_colorante, kept in the main set; exclude_source DOI removed from the value pool).
Outputs (data/processed/):
  Dataset_logS_S_v4.csv             block, InChIKey, SMILES, name, logS, n_independent, spread, single_source, sources,
                                    status_vs_v3, logS_v3, logS_buffer_median
  integracion_2026-12/S_v4_valores.csv   every independent value behind each molecule
  integracion_2026-12/S_v4_resumen.json
With OH_LAXO=1: the loose-OH sensitivity arm -> Dataset_logS_S_v4_sensibilidad_OH.csv, S_v4_resumen_OH_laxo.json
Run from the repo root: .venv/bin/python -I scripts/construir_S_v4.py
"""
import json, os, sys, time, urllib.request
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, "src")
import clasificadores_pigmentos as cp
from reglas_v2 import clasificar_clorofila_v2, clasificar_carotenoide_v2
from estandarizacion import estandarizar

RDLogger.DisableLog("rdApp.*")

P = "data/processed/"
O = P + "integracion_2026-12/"
RULES = set(pd.read_csv("data/external/literatura_2026-12/pigment_rule_blocks.csv").Esqueleto)
S3 = pd.read_csv(P + "Dataset_logS_esqueleto_v3.csv")
V3 = dict(zip(S3.Esqueleto, S3.logS))

vals = []  # block, value, unit_id (independence key), source, inchikey, name, smiles, primary(bool)

# AqSolDB (one value per block)
aq = pd.read_csv(P + "Pigmentos_con_LogS_AqSolDB.csv")
aq["block"] = aq.InChIKey.astype(str).str[:14]
for b, g in aq.groupby("block"):
    vals.append(dict(block=b, logS=float(g.logS_experimental.median()), key="AqSolDB", source="AqSolDB",
                     inchikey=g.InChIKey.iloc[0], name=g.Nombre_pigmento.iloc[0], smiles=g.SMILES.iloc[0], primary=True))

# ChEMBL water assays (one value per assay)
ch = pd.read_csv(P + "Pigmentos_con_LogS_ChEMBL.csv", low_memory=False)
ch["block"] = ch.InChIKey.astype(str).str[:14]
d = ch.ensayo.astype(str).str.lower()
water = ~(d.str.contains("kinetic|nephelo|light scatter|dmso") |
          d.str.contains("dmem|media|medium|serum|fbs|simulated|fassif|fessif|sgf") |
          d.str.contains(r"ph ?7|pbs|buffer|ph ?[1-9]") |
          d.str.contains("1 hr|1 h |30 min|2 hr|at 1 mm|at 250|at 100 um|at 10 um"))
for (b, a), g in ch[water].groupby(["block", "ensayo"]):
    vals.append(dict(block=b, logS=float(g.logS_experimental.median()), key="ChEMBL:" + a[:80], source="ChEMBL",
                     inchikey=g.InChIKey.iloc[0], name=g.Nombre_pigmento.iloc[0], smiles=g.SMILES.iloc[0], primary=True))

# harvested records
R = pd.read_csv(O + "registros.csv", low_memory=False)
U = R[R.usable].copy()
lvl = U.read_level.astype(str).str.lower()
U["primary"] = ~(lvl.str.startswith("secondary") | lvl.str.startswith("abstract"))
for i, r in U.iterrows():
    key = ("doi:" + str(r.doi).lower()) if isinstance(r.doi, str) and r.doi.strip() else f"{r.source_file}:{i}"
    vals.append(dict(block=r.block, logS=float(r.logS), key=key, source=r.source_file, inchikey=r.inchikey,
                     name=r["name"], smiles=None, primary=bool(r.primary)))

Vt = pd.DataFrame(vals)
Vt = Vt[Vt.block.isin(RULES)]
# audit of 2026-12-03 (docs/S_v4_auditoria.md): corrections file, applied here
CORR = pd.read_csv(O + "S_v4_correcciones.csv")
for _doi in CORR.loc[CORR.accion.eq("exclude_source"), "name_resolved"].str.extract(r"(10\.\S+)")[0].dropna():
    Vt = Vt[~Vt.key.str.contains(_doi.lower(), regex=False)]
# one value per independence key, then merge values within 0.02 log
Vt = Vt.groupby(["block", "key"], as_index=False).agg(logS=("logS", "median"), source=("source", "first"),
                                                      inchikey=("inchikey", "first"), name=("name", "first"),
                                                      smiles=("smiles", "first"), primary=("primary", "max"))
Vt = Vt.sort_values(["block", "logS"])
keep, last = [], {}
for i, r in Vt.iterrows():
    if r.block in last and abs(r.logS - last[r.block]) <= 0.02:
        continue
    keep.append(i); last[r.block] = r.logS
Vt = Vt.loc[keep]
Vt.to_csv(O + "S_v4_valores.csv", index=False)

# buffer sensitivity: harvested buffer records + ChEMBL buffer assays
buf = R[R.passes_rules & R["qflags"].str.contains("buffer_or_other_medium") & R.logS.notna()]
bchem = ch[d.str.contains(r"ph ?7|pbs|buffer") & ~d.str.contains("kinetic|nephelo")]
bufmed = pd.concat([buf[["block", "logS"]], bchem[["block", "logS_experimental"]].rename(columns={"logS_experimental": "logS"})]
                   ).groupby("block").logS.median()

# SMILES/InChIKey per block: prefer S v3, then harvest files
smi = dict(zip(S3.Esqueleto, S3.SMILES)); ikd = dict(zip(S3.Esqueleto, S3.InChIKey)); nm = dict(zip(S3.Esqueleto, S3.Nombre))
for f, c_ik, c_smi, c_nm in [("data/external/literatura_2026-12/new_colorants_from_datasets.csv", "inchikey", "smiles", None),
                             ("data/external/literatura_2026-12/round2/literature_flavonoids_quinones.csv", "inchikey", "smiles", "name"),
                             ("data/external/literatura_2026-12/round2/literature_lowdata_families.csv", "inchikey", "smiles", "name"),
                             ("data/external/literatura_2026-12/natural_colorants_water_solubility.csv", "inchikey", "smiles", "name")]:
    t = pd.read_csv(f)
    for _, r in t[t[c_ik].notna() & t[c_smi].notna()].iterrows():
        b = str(r[c_ik])[:14]
        smi.setdefault(b, r[c_smi]); ikd.setdefault(b, r[c_ik])
        if c_nm and isinstance(r[c_nm], str):
            nm.setdefault(b, r[c_nm])
for _, r in aq.iterrows():
    smi.setdefault(r.block, r.SMILES); ikd.setdefault(r.block, r.InChIKey); nm.setdefault(r.block, r.Nombre_pigmento)
for _, r in ch.iterrows():
    smi.setdefault(r.block, r.SMILES); ikd.setdefault(r.block, r.InChIKey); nm.setdefault(r.block, r.Nombre_pigmento)

rows, out_unres, out_secondary = [], [], []
for b, g in Vt.groupby("block"):
    v = g.logS.values
    n = len(v)
    if n == 1 and not g.primary.iloc[0]:
        out_secondary.append(b); continue
    if n == 2 and abs(v[0] - v[1]) > 1:
        out_unres.append(b); continue
    rows.append(dict(block=b, InChIKey=ikd.get(b), SMILES=smi.get(b), name=nm.get(b), logS=float(np.median(v)),
                     n_independent=n, spread=float(v.max() - v.min()) if n > 1 else np.nan, single_source=n == 1,
                     sources=";".join(sorted(set(g.source))), logS_v3=V3.get(b), logS_buffer_median=bufmed.get(b)))
S4 = pd.DataFrame(rows)

# Missing SMILES: PubChem by full InChIKey (cached; public lookup of structures only)
CACHE = "data/external/literatura_2026-12/round2/smiles_pubchem_cache.csv"
cache = pd.read_csv(CACHE) if os.path.exists(CACHE) else pd.DataFrame(columns=["InChIKey", "SMILES", "Title"])
need = [k for k in S4.loc[S4.SMILES.isna(), "InChIKey"].dropna() if k not in set(cache.InChIKey)]
for k in need:
    try:
        u = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{k}/property/IsomericSMILES,Title/JSON"
        p = json.load(urllib.request.urlopen(u, timeout=30))["PropertyTable"]["Properties"][0]
        cache.loc[len(cache)] = [k, p.get("IsomericSMILES") or p.get("SMILES"), p.get("Title")]
    except Exception:
        cache.loc[len(cache)] = [k, None, None]
    time.sleep(0.3)
cache.to_csv(CACHE, index=False)
cs, ct = dict(zip(cache.InChIKey, cache.SMILES)), dict(zip(cache.InChIKey, cache.Title))
S4["SMILES"] = S4.SMILES.fillna(S4.InChIKey.map(cs))
S4["name"] = S4.name.fillna(S4.InChIKey.map(ct))

# Same eligibility as S v3 (scripts/construir_v3.py): family rule of record on the standardized structure,
# flavone/flavonol with the strict phenolic-OH query [c][OX2H1] (>= 2), carotenoid and chlorophyll v2 rules.
LAXO = os.environ.get("OH_LAXO") == "1"   # sensitivity arm: old loose [c][OX2] query (switch B)
REGLAS = [("Flavonoides", lambda m: cp.clasificar_flavonoide(m, donor=cp.FLAV_DONOR_O_LAXO if LAXO else cp.FLAV_DONOR_O)), ("Quinonas", cp.clasificar_quinona),
          ("Carotenoides", clasificar_carotenoide_v2), ("Clorofila", clasificar_clorofila_v2),
          ("Betalainas", cp.clasificar_betalaina)]


def familia(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return "SMILES_ilegible"
    m = estandarizar(m)
    for fam, f in REGLAS:
        if f(m)[1]:
            return fam
    return "no_pasa_regla"


S4["Familia"] = S4.SMILES.map(familia)
fails = S4[~S4.Familia.isin([r[0] for r in REGLAS])]
if not LAXO:
    fails[["block", "name", "SMILES", "Familia", "logS", "sources"]].to_csv(O + "S_v4_excluidos_regla.csv", index=False)
S4 = S4[S4.Familia.isin([r[0] for r in REGLAS])].copy()
S4 = S4[~S4.block.isin(set(CORR.loc[CORR.accion.eq("drop_quality"), "block"]))].copy()
S4["no_colorante"] = S4.block.isin(set(CORR.loc[CORR.accion.eq("flag_not_colorant"), "block"]))  # drugs, pesticide, reagents
S4["status_vs_v3"] = np.where(S4.block.isin(V3), "kept", "added")
S4.to_csv(P + ("Dataset_logS_S_v4_sensibilidad_OH.csv" if LAXO else "Dataset_logS_S_v4.csv"), index=False)

lost = sorted(set(V3) - set(S4.block))
kept = S4[S4.status_vs_v3 == "kept"]
RES = {
    "S_v4": int(len(S4)), "kept_from_v3": int(len(kept)), "added": int((S4.status_vs_v3 == "added").sum()),
    "v3_dropped": int(len(lost)), "v3_dropped_names": [nm.get(b) for b in lost],
    "excluded_family_rule": int(len(fails)), "excluded_rule_by_reason": fails.Familia.value_counts().to_dict(),
    "by_family": S4.Familia.value_counts().to_dict(),
    "excluded_unresolved_two_values": int(len(out_unres)), "excluded_single_secondary": int(len(out_secondary)),
    "single_source": int(S4.single_source.sum()), "two_plus_sources": int((~S4.single_source).sum()),
    "missing_smiles": int(S4.SMILES.isna().sum()),
    "kept_value_shift_vs_v3": {"n": int(len(kept)), "median_abs": round(float((kept.logS - kept.logS_v3).abs().median()), 2),
                               "n_gt_1log": int(((kept.logS - kept.logS_v3).abs() > 1).sum())},
    "logS_range": [round(float(S4.logS.min()), 2), round(float(S4.logS.max()), 2)],
    "logS_sd": {"v3": round(float(S3.logS.std()), 2), "v4": round(float(S4.logS.std()), 2)},
}
json.dump(RES, open(O + ("S_v4_resumen_OH_laxo.json" if LAXO else "S_v4_resumen.json"), "w"), indent=1)
print(json.dumps(RES, indent=1))
