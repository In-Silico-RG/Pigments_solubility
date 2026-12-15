#!/usr/bin/env python
"""Energía libre de hidratación absoluta (AHFE) de 30 moléculas con OpenFE.

Uso:  python calcular_ahfe_30.py
Ajusta el bloque CONFIGURACIÓN antes de lanzar. Si se interrumpe, al volver a lanzarlo
salta las moléculas que ya tienen resultado.
"""

# ======================================================================================
# CONFIGURACIÓN
# ======================================================================================
SDF_DIR = "entradas_MD_30_neutros"   # carpeta con los .sdf, uno por molécula
GPU = 1                              # índice de la GPU a usar (la 0 no se debe usar)
REPEATS = 3                          # repeticiones por molécula
EQUIL_PS = 10                        # equilibración, en ps
SOLVENT_PS = 500                     # producción en solvente, en ps (2 ns = 2000)
VACUUM_PS = 500                      # producción en vacío, en ps (2 ns = 2000)
SOLO = []                            # para probar: ["Quinonas_07"]; vacío = todas las moléculas
# ======================================================================================

import os
import sys

if GPU == 0:
    sys.exit("ERROR: la GPU 0 está reservada. Usa GPU = 1.")
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU)   # debe fijarse antes de importar openmm

import csv
import json
import pathlib
from pathlib import Path

import gufe
import openfe
from gufe.protocols import execute_DAG
from openfe.protocols.openmm_afe import AbsoluteSolvationProtocol
from openff.units import unit
from openmm import Platform
from rdkit import Chem

# --------------------------------------------------------------------------------------
# 1. Cargar los ligandos
# --------------------------------------------------------------------------------------
# Los .sdf no traen cargas parciales: OpenFE asigna cargas AM1-BCC automáticamente.
sdf_paths = sorted(Path(SDF_DIR).glob("*.sdf"))
if SOLO:
    sdf_paths = [p for p in sdf_paths if any(s in p.stem for s in SOLO)]
if not sdf_paths:
    sys.exit(f"ERROR: no hay archivos .sdf en {SDF_DIR}")

ligands = []
for sdf_path in sdf_paths:
    supp = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    # cada ligando se llama como su archivo (p. ej. Quinonas_07_...)
    ligands += [openfe.SmallMoleculeComponent.from_rdkit(mol, name=sdf_path.stem) for mol in supp]
print(f"{len(ligands)} ligandos cargados desde {SDF_DIR}")

# --------------------------------------------------------------------------------------
# 2. Solvente y carpetas de trabajo
# --------------------------------------------------------------------------------------
# Por defecto: agua con NaCl 0.15 M
solvent = openfe.SolventComponent()

# GPU si hay CUDA disponible; si no, CPU
platforms = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
platform = 'CUDA' if 'CUDA' in platforms else 'CPU'
print("Plataforma:", platform)

transformation_dir = pathlib.Path("ahfe_json")   # transformaciones y resultados (.json)
transformation_dir.mkdir(exist_ok=True)
path = pathlib.Path("ahfe_results")              # archivos de simulación, una carpeta por molécula
path.mkdir(exist_ok=True)

# --------------------------------------------------------------------------------------
# 3-5. Para cada ligando: sistemas, protocolo, simulación y resultado
# --------------------------------------------------------------------------------------
fallos = []
for lig in ligands:
    outfile = transformation_dir / f"{lig.name}_results.json"
    if outfile.exists() and outfile.stat().st_size > 0:
        print(f"SALTO {lig.name} (ya tiene resultado)")
        continue
    print(f"\n===== {lig.name} =====", flush=True)
    try:
        # Sistemas químicos
        # Estado A: ligando completamente interactuando con el solvente
        systemA = openfe.ChemicalSystem({
            'ligand': lig,
            'solvent': solvent,
        }, name=lig.name)
        # Estado B: ligando desacoplado; solo se define el solvente
        systemB = openfe.ChemicalSystem({'solvent': solvent})

        # Ajustes del protocolo, a partir de los valores por defecto
        settings = AbsoluteSolvationProtocol.default_settings()
        settings.protocol_repeats = REPEATS
        settings.solvent_simulation_settings.equilibration_length = EQUIL_PS * unit.picosecond
        settings.solvent_simulation_settings.production_length = SOLVENT_PS * unit.picosecond
        settings.vacuum_simulation_settings.equilibration_length = EQUIL_PS * unit.picosecond
        settings.vacuum_simulation_settings.production_length = VACUUM_PS * unit.picosecond
        settings.solvent_engine_settings.compute_platform = platform
        settings.vacuum_engine_settings.compute_platform = platform

        # Con los 5000 pasos de minimización por defecto la fase de solvente dio
        # SimulationNaNError en CPU; con 500 pasos corrió bien
        settings.solvent_simulation_settings.minimization_steps = 500
        settings.vacuum_simulation_settings.minimization_steps = 500
        settings.integrator_settings.reassign_velocities = True

        protocol = AbsoluteSolvationProtocol(settings=settings)

        # Transformación A -> B, guardada en disco
        transformation = openfe.Transformation(
            stateA=systemA,
            stateB=systemB,
            mapping=None,        # en AHFE no hay mapeo de átomos
            protocol=protocol,
            name=f"{systemA.name}"
        )
        transformation.to_json(transformation_dir / f"{transformation.name}.json")

        # Simulación (paso lento)
        dag = protocol.create(stateA=systemA, stateB=systemB, mapping=None)
        ligand_path = path / lig.name
        ligand_path.mkdir(exist_ok=True)
        dag_results = execute_DAG(dag, scratch_basedir=ligand_path, shared_basedir=ligand_path, n_retries=3)
        print("Finished OK:", dag_results.ok())
        if not dag_results.ok():
            raise RuntimeError("la simulación terminó con errores; no se guarda resultado")

        # Energía libre y su incertidumbre
        protocol_results = protocol.gather([dag_results])
        print(f"AHFE dG: {protocol_results.get_estimate()}, err {protocol_results.get_uncertainty()}")

        # Guardar el resultado en un .json
        outdict = {
            "estimate": protocol_results.get_estimate(),
            "uncertainty": protocol_results.get_uncertainty(),
            "protocol_result": protocol_results.to_dict(),
            "unit_results": {
                unit_result.key: unit_result.to_keyed_dict()
                for unit_result in dag_results.protocol_unit_results
            }
        }
        with open(outfile, "w") as stream:
            json.dump(outdict, stream, cls=gufe.tokenization.JSON_HANDLER.encoder)
    except Exception as e:
        # una molécula que falla no detiene a las demás
        fallos.append(lig.name)
        print(f"FALLO {lig.name}: {type(e).__name__}: {e}", flush=True)

# --------------------------------------------------------------------------------------
# 6. Tabla de resultados
# --------------------------------------------------------------------------------------
filas = []
for lig in ligands:
    outfile = transformation_dir / f"{lig.name}_results.json"
    if not outfile.exists():
        continue
    with open(outfile) as stream:
        results = json.load(stream)
        estimate = results['estimate']
        uncertainty = results['uncertainty']
    filas.append((lig.name, estimate['magnitude'], estimate['unit'], uncertainty['magnitude']))
    print(f"{lig.name:34s} {estimate['magnitude']:9.3f} {estimate['unit']}  ± {uncertainty['magnitude']:.3f}")

with open("resultados_deltaG.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["nombre", "estimate", "unidad", "uncertainty"])
    w.writerows(filas)
print(f"\n{len(filas)} de {len(ligands)} con resultado -> resultados_deltaG.csv; fallos: {fallos or 'ninguno'}")
