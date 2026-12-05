# /// script
# requires-python = ">=3.10"
# dependencies = ["rdkit", "pandas", "numpy", "scipy"]
# ///
"""2D descriptors + 3D conformer-ensemble summary statistics, with NAMED USRCAT moments.

Built on rdkit_conformer_descriptors.py for loading, and emits 2D columns under the
`rdkit_` prefix used by all_rdkit_descriptors.py so that
rdkit_descriptor_correlations.py runs on the output unchanged.

Layout expected under ROOT -- one folder per compound, folder name = CAS number:

    ROOT/<CAS>/*_confs.sdf   every conformer of that compound  -> 3D, one set per conformer
    ROOT/<CAS>/*.smi         the SMILES of that compound       -> 2D, one set per compound

Outputs two CSVs:

  <OUTPUT>_conformers.csv   RAW, one row per conformer, keyed by `cas` + `conformer_index`.
                            Every 3D descriptor untouched, including the full named USRCAT.
  <OUTPUT>_compounds.csv    MAIN DELIVERABLE, one row per CAS: all 2D descriptors, plus
                            per-descriptor summary statistics of the 3D block across that
                            compound's conformers (default `_conf_mean`, `_conf_sd`).

Usage:
    uv run conformer_2d_3d_usrcat.py ROOT OUTPUT_PREFIX [options]
    uv run conformer_2d_3d_usrcat.py --self-test        # verify USRCAT naming, no data needed

Options:
    --jobs N              parallel worker processes (default: all cores)
    --stats LIST          summary statistics for the 3D block
                          (default: mean,sd; available: mean,sd,min,max,median,cv)
    --scalars-only        restrict the 3D summary to scalar descriptors + named USRCAT,
                          excluding the AUTOCORR3D/RDF/MORSE/WHIM/GETAWAY vector families
    --no-verify           skip the per-conformer USRCAT self-consistency assertion
    --prefix-2d STR       prefix for 2D columns (default: rdkit_)

===============================================================================
USRCAT: where the names come from
===============================================================================
The 60 USRCAT values are computed here subset-by-subset with explicit SMARTS and
explicit reference points, so each column is named by construction. Nothing about
the meaning of a column is inferred from its index position.

The definitions below are transcribed from RDKit's own implementation,
Code/GraphMol/Descriptors/USRDescriptor.cpp, which in turn cites the original
USRCAT implementation by Schreyer & Blundell at
  https://bitbucket.org/aschreyer/usrcat/src/2aa77f970c2c/usrcat/__init__.py
Reference: Schreyer AM, Blundell TL. USRCAT: real-time ultrafast shape recognition
with pharmacophoric constraints. J Cheminform. 2012;4:27.

Four reference points, in the order calcUSRDistributions() builds them:
    ctd    the centroid of the atom set
    catc   the atom closest to ctd
    fatc   the atom farthest from ctd
    fatf   the atom farthest from fatc

Three moments per reference point, in the order calcMoments() writes them:
    mean       arithmetic mean of the distances
    sd         population standard deviation (divided by N, not N-1)
    cbrtskew   cube root of (third central moment / sd^3)

Five atom subsets, in the order USRCAT() writes them -- the all-atom block first
(this block is identical to the plain USR descriptor), then the four pharmacophore
subsets:
    all, hydrophobic, aromatic, acceptor, donor

Giving 5 x 4 x 3 = 60 columns named USRCAT_<subset>_<refpoint>_<moment>.

TWO PROPERTIES OF THIS DESCRIPTOR THAT AFFECT HOW THE COLUMNS SHOULD BE READ:

1. The four reference points are computed ONCE from the all-atom set and then
   REUSED for all four pharmacophore subsets -- the subsets do not get their own
   centroids. So a subset block describes where those atoms sit relative to the
   whole molecule's frame, not the internal geometry of the subset. This is
   RDKit's behaviour and the original implementation's, not a choice made here.

2. When a subset matches NO atoms, its 12 moments are all written as exactly 0.0.
   Zero therefore means "no atoms of this type", not "a shape measurement of
   zero". Caffeine, for instance, matches no hydrophobic and no donor atoms, so
   24 of its 60 values are structural zeros. The USRCAT_natoms_<subset> columns
   are written alongside so these are separable; filter on them before treating
   any USRCAT column as continuous, or the zeros will act as a spurious cluster.

===============================================================================
Summary statistics across conformers
===============================================================================
The scalar 3D descriptors and the USRCAT moments are summarized per compound with
the statistics given by --stats.

Two caveats are worth carrying into any claim made from these columns:

  - The vector families (AUTOCORR3D, RDF, MORSE, WHIM, GETAWAY) are nonlinear
    functions of the coordinates, so an element-wise mean across conformers is a
    value that no individual conformer has. Use --scalars-only to leave them out.

  - For USR and USRCAT the conventional ensemble treatment is NOT to average the
    moments but to keep conformers separate and take a best match across the
    ensemble using the descriptor's own scoring function. Element-wise means are
    reported here for consistency with the rest of the 3D block, and alongside
    them the native-scoring ensemble columns below, which do not average moments:

        USRCAT_ensemble_selfsim_mean / _min / _sd
        USR_ensemble_selfsim_mean / _min / _sd

    computed with rdMolDescriptors.GetUSRScore over all conformer pairs. A low
    value means the conformers differ in shape, so the per-element mean for that
    compound is summarizing a wide ensemble and should be trusted less.
"""
import argparse
import contextlib
import itertools
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, rdFreeSASA
from rdkit.Chem import rdMolDescriptors as rdMD

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
import npscorer
import sascorer

# --------------------------------------------------------------------------- #
# USRCAT definitions, transcribed from RDKit's USRDescriptor.cpp              #
# --------------------------------------------------------------------------- #

# Order matters: this is the order USRCAT() writes the blocks.
USRCAT_SUBSETS = ["all", "hydrophobic", "aromatic", "acceptor", "donor"]

# Verbatim from smartsPatterns[4] in USRDescriptor.cpp. "all" has no SMARTS --
# it is every atom in the molecule, hydrogens included, as the SDF supplies them.
USRCAT_SMARTS = {
    "hydrophobic": "[#6+0!$(*~[#7,#8,F]),SH0+0v2,s+0,S^3,Cl+0,Br+0,I+0]",
    "aromatic": "[a]",
    "acceptor": (
        "[$([O,S;H1;v2]-[!$(*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),"
        "$([N&v3;H1,H2]-[!$(*=[O,N,P,S])]),$([N;v3;H0]),$([n,o,s;+0]),F]"
    ),
    "donor": "[N!H0v3,N!H0+v4,OH+0,SH+0,nH+0]",
}

# Order from calcUSRDistributions(); order from calcMoments().
USRCAT_REFPOINTS = ["ctd", "catc", "fatc", "fatf"]
USRCAT_MOMENTS = ["mean", "sd", "cbrtskew"]

USRCAT_COLUMNS = [
    f"USRCAT_{s}_{r}_{m}"
    for s in USRCAT_SUBSETS
    for r in USRCAT_REFPOINTS
    for m in USRCAT_MOMENTS
]
USRCAT_COUNT_COLUMNS = [f"USRCAT_natoms_{s}" for s in USRCAT_SUBSETS]
assert len(USRCAT_COLUMNS) == 60

_patterns = None


def usrcat_patterns():
    """Compile the subset SMARTS once per process."""
    global _patterns
    if _patterns is None:
        _patterns = {}
        for name, smarts in USRCAT_SMARTS.items():
            patt = Chem.MolFromSmarts(smarts)
            if patt is None:
                raise ValueError(f"USRCAT SMARTS for {name} failed to compile")
            _patterns[name] = patt
    return _patterns


def subset_atom_ids(mol, pattern):
    """Atom indices matching a subset pattern.

    uniquify=False and the flat extend reproduce getAtomIdsForFeatures(), which
    appends every atom of every match. An atom can therefore appear more than
    once and is then weighted accordingly in the moments -- RDKit's behaviour.
    """
    ids = []
    for match in mol.GetSubstructMatches(pattern, uniquify=False):
        ids.extend(match)
    return ids


def three_moments(distances):
    """mean, population sd, cube root of skewness -- as calcMoments() computes them.

    An empty distance set returns three exact zeros, matching the C++ `numPts > 0`
    guard. See the module docstring on why those zeros are not measurements.
    """
    d = np.asarray(distances, dtype=float)
    n = d.size
    if n == 0:
        return [0.0, 0.0, 0.0]
    mean = d.mean()
    diff = d - mean
    sd = math.sqrt((diff ** 2).sum() / n)
    skew = (diff ** 3).sum() / n
    skew = 0.0 if sd == 0 else np.cbrt(skew / sd ** 3)
    return [float(mean), float(sd), float(skew)]


def named_usrcat(mol, conf_id=-1):
    """Return (values, counts) for the 60 named USRCAT moments of one conformer.

    Computed subset-by-subset from explicit reference points, so values[i]
    corresponds to USRCAT_COLUMNS[i] by construction.
    """
    coords = np.asarray(mol.GetConformer(conf_id).GetPositions(), dtype=float)
    if coords.shape[0] < 3:
        raise ValueError("USRCAT needs more than 3 atoms")

    # The four reference points, from the ALL-ATOM set, in calcUSRDistributions order.
    ctd = coords.mean(axis=0)
    d_ctd = np.linalg.norm(coords - ctd, axis=1)
    catc = coords[d_ctd.argmin()]
    d_catc = np.linalg.norm(coords - catc, axis=1)
    fatc = coords[d_ctd.argmax()]
    d_fatc = np.linalg.norm(coords - fatc, axis=1)
    fatf = coords[d_fatc.argmax()]
    d_fatf = np.linalg.norm(coords - fatf, axis=1)
    points = [ctd, catc, fatc, fatf]

    values, counts = [], {}

    # all-atom block: distances already in hand, identical to the plain USR descriptor
    for distances in (d_ctd, d_catc, d_fatc, d_fatf):
        values.extend(three_moments(distances))
    counts["all"] = int(coords.shape[0])

    # the four pharmacophore subsets, REUSING the all-atom reference points
    for subset in USRCAT_SUBSETS[1:]:
        ids = subset_atom_ids(mol, usrcat_patterns()[subset])
        counts[subset] = len(ids)
        sub = coords[ids] if ids else np.empty((0, 3))
        for point in points:
            distances = np.linalg.norm(sub - point, axis=1) if sub.shape[0] else np.empty(0)
            values.extend(three_moments(distances))

    if len(values) != 60:
        raise AssertionError(f"built {len(values)} USRCAT values, expected 60")
    return values, counts


# Which of the 60 positions are cube-root-of-skewness terms. Needed because those
# terms cannot be verified at the same tolerance as the others -- see below.
USRCAT_IS_SKEW = np.array([c.endswith("_cbrtskew") for c in USRCAT_COLUMNS])

# Tolerances for the self-consistency check against rdMD.GetUSRCAT.
#
# The mean and sd terms agree to floating-point exactness (observed max deviation
# 9e-16). The cbrtskew terms do not, and cannot: the third central moment of a
# near-symmetric distance set sums to ~1e-19 of floating-point cancellation noise
# rather than to its analytic zero, and the cube root then amplifies that to ~1e-7
# or larger. Any difference in summation order between this code and RDKit's shows
# up at that magnitude. The looser tolerance accommodates the arithmetic; it does
# not indicate a different descriptor.
VERIFY_TOL_MOMENT = 1e-10
VERIFY_TOL_SKEW = 1e-4


def verify_usrcat(mol, values, conf_id=-1):
    """Assert the named decomposition reproduces rdMD.GetUSRCAT for this conformer.

    Returns the max deviation over the mean and sd terms only, since that is the
    figure that should be ~1e-15; the skew terms are checked at VERIFY_TOL_SKEW but
    are not reported, because their deviation reflects cube-root noise rather than
    agreement. Raises AssertionError if either group is out of tolerance.
    """
    reference = np.asarray(rdMD.GetUSRCAT(mol, confId=conf_id), dtype=float)
    mine = np.asarray(values, dtype=float)
    deviation = np.abs(reference - mine)

    solid = float(deviation[~USRCAT_IS_SKEW].max())
    if not solid < VERIFY_TOL_MOMENT:
        raise AssertionError(
            f"USRCAT mean/sd mismatch vs GetUSRCAT: max deviation {solid:.3e} "
            f"(tolerance {VERIFY_TOL_MOMENT:.0e}) -- the column naming does not "
            f"match this RDKit build")
    skew = float(deviation[USRCAT_IS_SKEW].max())
    if not skew < VERIFY_TOL_SKEW:
        raise AssertionError(
            f"USRCAT cbrtskew mismatch vs GetUSRCAT: max deviation {skew:.3e} "
            f"(tolerance {VERIFY_TOL_SKEW:.0e})")
    return solid


# --------------------------------------------------------------------------- #
# Descriptor blocks                                                           #
# --------------------------------------------------------------------------- #

ID_COLUMNS = [
    "cas", "folder", "confs_file", "smi_file", "smiles", "canonical_smiles",
    "formula", "inchikey", "parent_key", "n_conformers", "conformer_index",
    "conformer_name", "notes",
]

# 3D vector families: calculator and fixed output length. The fixed length keeps a
# family's columns present (blank) when it raises on a conformer.
VECTOR_3D = {
    "AUTOCORR3D": (rdMD.CalcAUTOCORR3D, 80),
    "RDF": (rdMD.CalcRDF, 210),
    "MORSE": (rdMD.CalcMORSE, 224),
    "WHIM": (rdMD.CalcWHIM, 114),
    "GETAWAY": (rdMD.CalcGETAWAY, 273),
}
VECTOR_2D = {
    "AUTOCORR2D": (rdMD.CalcAUTOCORR2D, 192),
    "MQN": (rdMD.MQNs_, 42),
}
DCLV_METHODS = ["GetSurfaceArea", "GetVolume", "GetVDWVolume",
                "GetCompactness", "GetPackingDensity"]
PROPERTY_NAMES = list(rdMD.Properties.GetAvailableProperties())
SUMMARY_STATS = ["mean", "sd", "min", "max", "median", "cv"]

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
    try:
        row[column] = float(func())
    except Exception as exc:
        row[column] = math.nan
        notes.append(f"{column} failed ({type(exc).__name__})")


def descriptors_2d(mol, notes, prefix):
    """Every RDKit 2D descriptor, under `prefix` (default rdkit_).

    Descriptors.CalcMolDescriptors is the same call all_rdkit_descriptors.py makes,
    so with the default prefix these columns match that script's output names and
    rdkit_descriptor_correlations.py selects them unchanged.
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


def calc_sasa(mol):
    table = Chem.GetPeriodicTable()
    radii = [table.GetRvdw(atom.GetAtomicNum()) for atom in mol.GetAtoms()]
    return rdFreeSASA.CalcSASA(mol, radii)


def mmff_energy(mol):
    props = AllChem.MMFFGetMoleculeProperties(mol)
    if props is None:
        raise ValueError("no MMFF94 parameters")
    return AllChem.MMFFGetMoleculeForceField(mol, props).CalcEnergy()


def descriptors_3d(mol, notes, verify=True):
    """All 3D descriptors for one conformer, including the 60 named USRCAT moments."""
    row = {}
    # CalcMolDescriptors3D is all-or-nothing, so call its functions one at a time.
    for name, func in Descriptors3D.descList:
        add_scalar(row, f"3D_{name}", lambda f=func: f(mol), notes)
    add_vector_families(row, mol, VECTOR_3D, "3D", notes)

    # plain USR, kept as RDKit returns it
    try:
        row.update(numbered("3D_USR", list(rdMD.GetUSR(mol))))
    except Exception as exc:
        row.update(numbered("3D_USR", [math.nan] * 12))
        notes.append(f"USR failed ({type(exc).__name__})")

    # named USRCAT
    try:
        values, counts = named_usrcat(mol)
        row.update({f"3D_{c}": v for c, v in zip(USRCAT_COLUMNS, values)})
        row.update({f"3D_USRCAT_natoms_{s}": float(counts[s]) for s in USRCAT_SUBSETS})
        if verify:
            row["3D_USRCAT_verify_maxdev"] = verify_usrcat(mol, values)
        for subset in USRCAT_SUBSETS[1:]:
            if counts[subset] == 0:
                notes.append(f"USRCAT {subset} subset empty -- its 12 moments are structural zeros")
            elif counts[subset] <= 2:
                # With n<=2 the third central moment is analytically exactly zero,
                # so the reported cbrtskew is cube-root-amplified rounding noise
                # (order 1e-5), not a shape measurement.
                notes.append(f"USRCAT {subset} subset has n={counts[subset]} -- its 4 "
                             f"cbrtskew terms are numerical noise, not measurements")
    except Exception as exc:
        row.update({f"3D_{c}": math.nan for c in USRCAT_COLUMNS})
        row.update({f"3D_USRCAT_natoms_{s}": math.nan for s in USRCAT_SUBSETS})
        if verify:
            row["3D_USRCAT_verify_maxdev"] = math.nan
        notes.append(f"USRCAT failed ({type(exc).__name__}: {exc})")

    add_scalar(row, "3D_SASA", lambda: calc_sasa(mol), notes)
    try:
        dclv = rdMD.DoubleCubicLatticeVolume(mol)
    except Exception as exc:
        dclv = None
        notes.append(f"DCLV failed ({type(exc).__name__})")
    for method in DCLV_METHODS:
        column = f"3D_DCLV_{method.removeprefix('Get')}"
        row[column] = float(getattr(dclv, method)()) if dclv is not None else math.nan
    add_scalar(row, "3D_GridVolume", lambda: AllChem.ComputeMolVolume(mol), notes)
    add_scalar(row, "3D_MMFF94_Energy", lambda: mmff_energy(mol), notes)
    add_scalar(row, "3D_UFF_Energy",
               lambda: AllChem.UFFGetMoleculeForceField(mol).CalcEnergy(), notes)
    return row


def ensemble_selfsimilarity(mols):
    """Native-scoring shape agreement across a compound's conformers.

    Uses rdMD.GetUSRScore over every conformer pair, which is the descriptor's own
    comparison function -- no moments are averaged. Returns mean / min / sd for USR
    and for USRCAT. A single conformer gives 1.0 / 1.0 / 0.0 by definition.
    """
    out = {}
    for tag, getter in (("USR", rdMD.GetUSR), ("USRCAT", rdMD.GetUSRCAT)):
        try:
            descriptors = [list(getter(m)) for m in mols]
            scores = [rdMD.GetUSRScore(a, b)
                      for a, b in itertools.combinations(descriptors, 2)]
            if not scores:                      # single conformer
                stats = (1.0, 1.0, 0.0)
            else:
                arr = np.asarray(scores, dtype=float)
                stats = (float(arr.mean()), float(arr.min()),
                         float(arr.std(ddof=1)) if arr.size > 1 else 0.0)
        except Exception:
            stats = (math.nan, math.nan, math.nan)
        for suffix, value in zip(("mean", "min", "sd"), stats):
            out[f"{tag}_ensemble_selfsim_{suffix}"] = value
    return out


def read_smiles(path, notes):
    """(smiles, mol) from the first parseable line of a .smi file."""
    parsed = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        token = line.split()[0]
        mol = Chem.MolFromSmiles(token)
        if mol is not None:
            parsed.append((token, mol))
    if not parsed:
        notes.append(f"no valid SMILES in {path.name}")
        return None, None
    if len(parsed) > 1:
        notes.append(f"{path.name} has {len(parsed)} SMILES -- used the first")
    return parsed[0]


# --------------------------------------------------------------------------- #
# Per-compound jobs                                                           #
# --------------------------------------------------------------------------- #

def process_job(job):
    """Every conformer row for one compound folder."""
    root, folder, confs_path, smi_path, job_notes, verify, prefix = job
    mol_notes = list(job_notes)
    relative = folder.relative_to(root)
    base = {
        # Folder name is the CAS number. For a nested layout the immediate parent
        # folder of the files is still what names the compound.
        "cas": folder.name,
        "folder": str(relative),
        "confs_file": confs_path.name if confs_path else "",
        "smi_file": smi_path.name if smi_path else "",
    }

    formula_2d, row_2d = None, {}
    if smi_path is None:
        mol_notes.append("no .smi file -- 2D columns blank")
    else:
        smiles, mol_2d = read_smiles(smi_path, mol_notes)
        if mol_2d is not None:
            formula_2d = rdMD.CalcMolFormula(mol_2d)
            inchikey = Chem.MolToInchiKey(mol_2d)
            base.update(
                smiles=smiles,
                canonical_smiles=Chem.MolToSmiles(mol_2d),
                formula=formula_2d,
                inchikey=inchikey,
                # InChIKey skeleton block: collapses salt forms, so it joins to the
                # standardized ULTRA table. Deduplicate on this, not on `cas`.
                parent_key=inchikey[:14] if inchikey else "",
            )
            row_2d = descriptors_2d(mol_2d, mol_notes, prefix)

    if confs_path is None:
        mol_notes.append("no _confs.sdf file -- 3D columns blank")
        return [{**base, "n_conformers": 0, "notes": "; ".join(mol_notes), **row_2d}]

    records = list(Chem.SDMolSupplier(str(confs_path), removeHs=False, sanitize=True))
    conformers = [(i, m) for i, m in enumerate(records) if m is not None]
    if len(conformers) < len(records):
        bad = [str(i) for i, m in enumerate(records) if m is None]
        mol_notes.append(f"SDF records unparsed: {','.join(bad)}")
    if not conformers:
        mol_notes.append("no readable conformers -- 3D columns blank")
        return [{**base, "n_conformers": 0, "notes": "; ".join(mol_notes), **row_2d}]

    ensemble = ensemble_selfsimilarity([m for _, m in conformers])

    rows = []
    for index, mol in conformers:
        notes = list(mol_notes)
        if not any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms()):
            notes.append("conformer has no explicit hydrogens")
        if not mol.GetConformer().Is3D():
            notes.append("conformer coordinates are not 3D")
        formula_3d = rdMD.CalcMolFormula(mol)
        if formula_2d is not None and formula_3d != formula_2d:
            notes.append(f"formula differs: SDF {formula_3d} vs SMILES {formula_2d}")
        row_3d = descriptors_3d(mol, notes, verify=verify)
        tags = {f"sdf_{k}": v for k, v in mol.GetPropsAsDict().items()}
        rows.append({
            **base,
            "n_conformers": len(conformers),
            "conformer_index": index,
            "conformer_name": mol.GetProp("_Name") if mol.HasProp("_Name") else "",
            "notes": "; ".join(notes),
            **row_2d,
            **row_3d,
            **{f"3D_{k}": v for k, v in ensemble.items()},
            **tags,
        })
    return rows


def safe_process_job(job):
    try:
        return process_job(job)
    except Exception as exc:
        return [{"cas": job[1].name, "folder": str(job[1].relative_to(job[0])),
                 "n_conformers": 0,
                 "notes": f"folder failed: {type(exc).__name__}: {exc}"}]


def find_jobs(root, verify, prefix):
    """One job per _confs.sdf, plus one for any folder holding only a .smi."""
    jobs = []
    for dirpath, _, filenames in os.walk(root):
        names = sorted(n for n in filenames if not n.startswith("."))
        confs = [n for n in names if n.endswith("_confs.sdf")]
        smis = [n for n in names if n.endswith(".smi")]
        folder = Path(dirpath)
        if not confs and not smis:
            continue
        for conf in confs or [None]:
            notes, smi = [], None
            if smis:
                stem = conf.removesuffix("_confs.sdf") + ".smi" if conf else None
                smi = stem if stem in smis else smis[0]
                if len(smis) > 1 and stem not in smis:
                    notes.append(f"{len(smis)} .smi files, none matching -- used {smi}")
            jobs.append((root, folder,
                         folder / conf if conf else None,
                         folder / smi if smi else None,
                         notes, verify, prefix))
    return jobs


# --------------------------------------------------------------------------- #
# Summarizing the 3D block per compound                                       #
# --------------------------------------------------------------------------- #

def summarize(conformers, prefix, stats, scalars_only):
    """One row per CAS: all 2D columns, plus 3D summary statistics across conformers.

    2D columns are identical on every conformer row of a compound, so they are
    carried through with `first`, not aggregated.
    """
    df = conformers
    cols_3d = [c for c in df.columns if c.startswith("3D_")]
    if scalars_only:
        families = tuple(f"3D_{f}_" for f in VECTOR_3D)
        cols_3d = [c for c in cols_3d if not c.startswith(families)]

    # Ensemble self-similarity and subset atom counts are per-compound, not
    # per-conformer, so they are carried through rather than summarized.
    passthrough_3d = [c for c in cols_3d
                      if "_ensemble_selfsim_" in c or "_USRCAT_natoms_" in c]
    cols_3d = [c for c in cols_3d if c not in passthrough_3d]

    carry = [c for c in df.columns
             if c.startswith(prefix) or c in ID_COLUMNS or c.startswith("sdf_")]
    carry = [c for c in carry if c not in ("conformer_index", "conformer_name", "notes")]

    grouped = df.groupby("cas", sort=True)
    out = grouped[carry + passthrough_3d].first()
    out["n_conformers_used"] = grouped[cols_3d[0]].count() if cols_3d else 0

    numeric = df[["cas"] + cols_3d].apply(
        lambda s: pd.to_numeric(s, errors="coerce") if s.name != "cas" else s)
    g = numeric.groupby("cas", sort=True)

    pieces = []
    for stat in stats:
        if stat == "mean":
            part = g.mean(numeric_only=True)
        elif stat == "sd":
            part = g.std(ddof=1, numeric_only=True)   # NaN where only one conformer
        elif stat == "min":
            part = g.min(numeric_only=True)
        elif stat == "max":
            part = g.max(numeric_only=True)
        elif stat == "median":
            part = g.median(numeric_only=True)
        elif stat == "cv":
            m = g.mean(numeric_only=True)
            part = g.std(ddof=1, numeric_only=True) / m.where(m != 0)
        else:
            raise ValueError(f"unknown statistic {stat}")
        # `_conf_` marks a statistic taken ACROSS conformers, which keeps it
        # distinguishable from a descriptor whose own name ends in mean or sd --
        # USRCAT_aromatic_ctd_sd_conf_sd is the across-conformer SD of the
        # within-conformer SD, and would be unreadable as ..._sd_sd.
        pieces.append(part.add_suffix(f"_conf_{stat}"))

    # Collect every note raised anywhere in a compound's conformers.
    notes = grouped["notes"].apply(
        lambda s: "; ".join(sorted({n for v in s.fillna("") for n in v.split("; ") if n})))

    summary = pd.concat([out] + pieces, axis=1)
    summary["notes"] = notes
    return summary.reset_index(drop=False) if "cas" not in summary.columns else summary.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Self-test                                                                   #
# --------------------------------------------------------------------------- #

SELF_TEST_SMILES = [
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("caffeine", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"),
    ("carbazole", "c1ccc2c(c1)[nH]c1ccccc12"),
    ("sorbitol", "OCC(O)C(O)C(O)C(O)CO"),
    ("ibuprofen", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"),
    ("cyclizine", "Clc1ccc(cc1)C(c1ccccc1)N1CCN(CC1)C"),
]


def self_test():
    """Check the named USRCAT decomposition against rdMD.GetUSRCAT. No data needed."""
    print(f"RDKit {rdkit.__version__}")
    print("Verifying the 60 named USRCAT moments against rdMolDescriptors.GetUSRCAT\n")
    for name, patt in usrcat_patterns().items():
        print(f"  SMARTS {name:12s} compiled OK")
    worst = 0.0
    print()
    for name, smiles in SELF_TEST_SMILES:
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        if AllChem.EmbedMolecule(mol, randomSeed=0xf00d) != 0:
            print(f"  {name:12s} embedding failed, skipped")
            continue
        AllChem.MMFFOptimizeMolecule(mol)
        values, counts = named_usrcat(mol)
        deviation = verify_usrcat(mol, values)
        worst = max(worst, deviation)
        empty = [s for s in USRCAT_SUBSETS[1:] if counts[s] == 0]
        flag = f"  <- empty subsets: {','.join(empty)}" if empty else ""
        print(f"  {name:12s} maxdev={deviation:.2e}  natoms={counts}{flag}")
    print(f"\nworst deviation across all 60 x {len(SELF_TEST_SMILES)} values: {worst:.3e}")
    if worst < 1e-8:
        print("PASS - every named column matches RDKit's own USRCAT at that index.")
    else:
        print("FAIL - the naming does not match this RDKit build. Do not trust the labels.")
        return 1
    print(f"\n{len(USRCAT_COLUMNS)} USRCAT columns, first and last of each subset block:")
    for i, subset in enumerate(USRCAT_SUBSETS):
        block = USRCAT_COLUMNS[i * 12:(i + 1) * 12]
        print(f"  [{i*12:2d}-{i*12+11:2d}] {subset:12s} {block[0]} ... {block[-1]}")
    return 0


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def order_columns(df, prefix):
    ids = [c for c in ID_COLUMNS if c in df.columns]
    rest = [c for c in df.columns if c not in ids]
    for group in (prefix, "3D_", "sdf_"):
        ids += [c for c in rest if c.startswith(group)]
    ids += [c for c in rest if c not in ids]
    return df[ids]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, nargs="?",
                        help="folder holding one subfolder per compound, named by CAS")
    parser.add_argument("output", type=Path, nargs="?",
                        help="output prefix; writes <prefix>_conformers.csv and "
                             "<prefix>_compounds.csv")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--stats", default="mean,sd",
                        help=f"3D summary statistics, comma separated. "
                             f"available: {','.join(SUMMARY_STATS)}")
    parser.add_argument("--scalars-only", action="store_true",
                        help="exclude AUTOCORR3D/RDF/MORSE/WHIM/GETAWAY from the summary")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the per-conformer USRCAT assertion")
    parser.add_argument("--prefix-2d", default="rdkit_",
                        help="prefix for 2D columns (default rdkit_, matching "
                             "all_rdkit_descriptors.py)")
    parser.add_argument("--self-test", action="store_true",
                        help="verify the USRCAT naming and exit")
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    if args.root is None or args.output is None:
        parser.error("ROOT and OUTPUT are required (or pass --self-test)")

    stats = [s.strip() for s in args.stats.split(",") if s.strip()]
    unknown = [s for s in stats if s not in SUMMARY_STATS]
    if unknown:
        parser.error(f"unknown statistic(s): {','.join(unknown)}")

    root = args.root.resolve()
    if not root.is_dir():
        sys.exit(f"Not a folder: {root}")
    jobs = find_jobs(root, not args.no_verify, args.prefix_2d)
    if not jobs:
        sys.exit(f"No *_confs.sdf or *.smi files found under {root}")

    print(f"RDKit {rdkit.__version__}: {len(jobs)} compound folder(s) under {root}")
    # Fail loudly on a bad naming before spending hours on the full set.
    if not args.no_verify:
        probe = Chem.AddHs(Chem.MolFromSmiles(SELF_TEST_SMILES[0][1]))
        AllChem.EmbedMolecule(probe, randomSeed=0xf00d)
        verify_usrcat(probe, named_usrcat(probe)[0])
        print("USRCAT naming verified against GetUSRCAT on this RDKit build")

    all_rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, rows in enumerate(pool.map(safe_process_job, jobs), 1):
            all_rows.extend(rows)
            print(f"  [{i}/{len(jobs)}] {rows[0].get('cas','?')}: {len(rows)} conformer row(s)",
                  flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    conformers = order_columns(pd.DataFrame(all_rows), args.prefix_2d)
    conf_path = args.output.with_name(args.output.name + "_conformers.csv")
    conformers.to_csv(conf_path, index=False)

    summary = summarize(conformers, args.prefix_2d, stats, args.scalars_only)
    comp_path = args.output.with_name(args.output.name + "_compounds.csv")
    summary.to_csv(comp_path, index=False)

    n_2d = sum(c.startswith(args.prefix_2d) for c in conformers.columns)
    n_3d = sum(c.startswith("3D_") for c in conformers.columns)
    print(f"\nWrote {conf_path}")
    print(f"  {len(conformers)} conformer rows, {n_2d} 2D and {n_3d} 3D columns")
    print(f"Wrote {comp_path}")
    print(f"  {len(summary)} compounds, {summary.shape[1]} columns "
          f"(3D summarized as {'/'.join(stats)})")

    if "3D_USRCAT_verify_maxdev" in conformers:
        worst = pd.to_numeric(conformers["3D_USRCAT_verify_maxdev"],
                              errors="coerce").max()
        print(f"  USRCAT worst deviation vs GetUSRCAT across all conformers: {worst:.3e}")

    # Structural zeros are the thing most likely to be misread downstream.
    for subset in USRCAT_SUBSETS[1:]:
        col = f"3D_USRCAT_natoms_{subset}"
        if col in summary:
            empty = (pd.to_numeric(summary[col], errors="coerce") == 0).sum()
            if empty:
                print(f"  NOTE: {empty} compound(s) match no {subset} atoms; their 12 "
                      f"{subset} moments are structural zeros, not measurements")
    if "parent_key" in summary:
        dup = summary["parent_key"].replace("", pd.NA).dropna().duplicated().sum()
        if dup:
            print(f"  NOTE: {dup} duplicate parent_key value(s) (salt-form collapse). "
                  f"Deduplicate on parent_key, not cas, before modelling.")

    flagged = summary[summary["notes"].fillna("") != ""] if "notes" in summary else []
    if len(flagged):
        print(f"\n{len(flagged)} compound(s) have notes:")
        for _, r in flagged.iterrows():
            print(f"  {r['cas']}: {r['notes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
