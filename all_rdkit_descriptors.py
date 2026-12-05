# /// script
# requires-python = ">=3.10"
# dependencies = ["rdkit", "pandas"]
# ///
"""Compute every RDKit 2D descriptor for a CSV of SMILES.

Usage: uv run all_rdkit_descriptors.py input.csv output.csv [smiles_col]

Columns added (all prefixed rdkit_):
    rdkit_<name>          Descriptors.CalcMolDescriptors (same names as before)
    rdkit_rdProp_<name>   rdMolDescriptors.Properties
    rdkit_AUTOCORR2D_1..192, rdkit_MQN_1..42
    rdkit_SA_Score, rdkit_NP_Score
    rdkit_notes           why a row or a descriptor family is blank
"""
import contextlib
import math
import os
import sys

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

import pandas as pd
from rdkit import Chem, RDConfig
from rdkit.Chem import Descriptors
from rdkit.Chem import rdMolDescriptors as rdMD

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
import npscorer
import sascorer

PREFIX = "rdkit_"
# Each vector family: calculator and fixed output length, so a family's columns
# stay present (blank) when it raises on a molecule.
VECTOR_2D = {
    "AUTOCORR2D": (rdMD.CalcAUTOCORR2D, 192),
    "MQN": (rdMD.MQNs_, 42),
}
PROPERTY_NAMES = list(rdMD.Properties.GetAvailableProperties())

_np_model = None


def numbered(prefix, values):
    return {f"{prefix}_{i}": float(v) for i, v in enumerate(values, 1)}


def add_vector_families(row, mol, families, tag, notes):
    for name, (func, length) in families.items():
        try:
            values = list(func(mol))
        except Exception as exc:
            values = [math.nan] * length
            notes.append(f"{name} failed ({type(exc).__name__})")
        row.update(numbered(f"{tag}{name}" if tag.endswith("_") else f"{tag}_{name}", values))


def add_scalar(row, column, func, notes):
    """Set row[column] = func(), recording a note and a blank value if it fails."""
    try:
        row[column] = float(func())
    except Exception as exc:
        row[column] = math.nan
        notes.append(f"{column} failed ({type(exc).__name__})")


def descriptors_2d(mol, notes, prefix=PREFIX):
    """Every RDKit 2D descriptor, under `prefix` (default rdkit_).

    Descriptors.CalcMolDescriptors gives the same column names this script wrote
    before, so rdkit_descriptor_correlations.py selects them unchanged.
    """
    global _np_model
    if _np_model is None:
        with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), \
                contextlib.redirect_stderr(quiet):
            _np_model = npscorer.readNPModel()
    row = {f"{prefix}{k}": v for k, v in Descriptors.CalcMolDescriptors(mol).items()}
    computed = rdMD.Properties(PROPERTY_NAMES).ComputeProperties(mol)
    row.update({f"{prefix}rdProp_{k}": float(v)
                for k, v in zip(PROPERTY_NAMES, computed)})
    add_vector_families(row, mol, VECTOR_2D, prefix, notes)
    add_scalar(row, f"{prefix}SA_Score", lambda: sascorer.calculateScore(mol), notes)
    add_scalar(row, f"{prefix}NP_Score", lambda: npscorer.scoreMol(mol, _np_model), notes)
    return row


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    inp, outp = sys.argv[1], sys.argv[2]
    col = sys.argv[3] if len(sys.argv) > 3 else "smiles_string"
    df = pd.read_csv(inp)
    if col not in df.columns:
        sys.exit(f"No column '{col}' in {inp}; columns are: {', '.join(df.columns)}")

    rows = []
    for s in df[col]:
        notes = []
        mol = Chem.MolFromSmiles(str(s)) if pd.notna(s) else None
        if mol is None:
            row = {}
            notes.append("missing SMILES" if pd.isna(s) else "SMILES did not parse")
        else:
            try:
                row = descriptors_2d(mol, notes)
            except Exception as exc:
                row = {}
                notes.append(f"descriptors failed: {type(exc).__name__}: {exc}")
        row[f"{PREFIX}notes"] = "; ".join(notes)
        rows.append(row)

    desc = pd.DataFrame(rows)
    # Put notes last so the descriptor block stays contiguous.
    desc = desc[[c for c in desc.columns if c != f"{PREFIX}notes"] + [f"{PREFIX}notes"]]
    out = pd.concat([df.reset_index(drop=True), desc], axis=1)
    out.to_csv(outp, index=False)

    flagged = (desc[f"{PREFIX}notes"] != "").sum()
    print(f"wrote {outp}: {len(out)} rows, {desc.shape[1] - 1} RDKit descriptors"
          + (f"; {flagged} row(s) have notes in {PREFIX}notes" if flagged else ""))


if __name__ == "__main__":
    main()
