# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "rdkit"]
# ///
#make up to N Conformator conformers per ligand in Hcrtr_OnlyData.csv
#usage: uv run make_hcrtr_conformers.py [csv] [outdir] [max_ligands (0 = all)] [n_shards]
#requires singularity on PATH
import os, sys, re, subprocess
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

BASE = "/pi/summer.thyme-umw/ultradabase_processed_database_files"
SIF = "/pi/summer.thyme-umw/enamine-REAL-2.6billion/conformator_container.sif"
CONF = "/conformator_for_container/conformator_1.2.1/conformator"
LICENSE = "XXXXX="
N_CONFS = 15

#columns in Hcrtr_OnlyData.csv
ID_COL = "id"
SMILES_COL = "smiles_string"

csv = (sys.argv[1] if len(sys.argv) > 1 else "") or BASE + "/Hcrtr_OnlyData.csv"
outdir = (sys.argv[2] if len(sys.argv) > 2 else "") or BASE + "/hcrtr_ligand_conformers"
def split_sdf(path, stem, outdir):
    """Write each record of a multi-conformer SDF to stem_1.sdf, stem_2.sdf, ...
    Same naming as `obabel -O stem_.sdf -m`; records are copied verbatim."""
    with open(path) as fh:
        text = fh.read()
    recs = [r for r in text.split("$$$$\n") if r.strip()]
    for i, rec in enumerate(recs, 1):
        with open(os.path.join(outdir, f"{stem}_{i}.sdf"), "w") as out:
            out.write(rec if rec.endswith("\n") else rec + "\n")
            out.write("$$$$\n")
    return len(recs)


max_ligands = int(sys.argv[3]) if len(sys.argv) > 3 else 0
os.makedirs(outdir, exist_ok=True)

df = pd.read_csv(csv, low_memory=False)
for col in (ID_COL, SMILES_COL):
    if col not in df.columns:
        sys.exit(f"missing column {col!r}; found: {list(df.columns)}")

#pick ligands: one entry per id, SMILES taken straight from the csv
seen, ligands, bad_smiles = set(), [], []
for lid, smi in zip(df[ID_COL], df[SMILES_COL]):
    if not isinstance(lid, str) or not isinstance(smi, str):
        continue
    lid, smi = lid.strip(), smi.strip()
    if not lid or not smi or lid in seen:
        continue
    if Chem.MolFromSmiles(smi) is None:   #sanity check only; the csv SMILES is what gets used
        bad_smiles.append((lid, smi))
        continue
    seen.add(lid)
    ligands.append((lid, smi))
print(f"{len(ligands)} unique ligands with parseable SMILES; {len(bad_smiles)} unparseable")
for lid, smi in bad_smiles:
    print("BAD SMILES", lid, smi)
if max_ligands:
    ligands = ligands[:max_ligands]

#LSF job array sharding: task k of N handles every Nth ligand
if os.environ.get("LSB_JOBINDEX") and len(sys.argv) > 4:
    k, n = int(os.environ["LSB_JOBINDEX"]), int(sys.argv[4])
    ligands = ligands[k - 1::n]
    print(f"task {k}/{n}: {len(ligands)} ligands")

ok, failed = 0, []
for lid, smi in ligands:
    name = re.sub(r"[^A-Za-z0-9_-]", "_", lid)
    d = os.path.join(outdir, name)
    os.makedirs(d, exist_ok=True)
    if any(f.startswith(name + "_") and f.endswith(".sdf") and not f.endswith("_confs.sdf") for f in os.listdir(d)):
        ok += 1
        continue  #already done
    with open(os.path.join(d, name + ".smi"), "w") as fh:
        fh.write(f"{smi}\t{name}\n")
    cmd = (f"'{CONF}' --license '{LICENSE}' && '{CONF}' -i {name}.smi -o {name}_confs.sdf "
           f"-n {N_CONFS} --keep3d --hydrogens -v 0")
    subprocess.run(["singularity", "exec", SIF, "bash", "-lc", cmd], cwd=d,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    confs = os.path.join(d, name + "_confs.sdf")
    if not os.path.exists(confs) or os.path.getsize(confs) == 0:
        failed.append((lid, smi))
        print("FAILED", lid, smi)
        continue
    n = split_sdf(confs, name, d)
    if n == 0:
        failed.append((lid, smi))
        print("FAILED (empty sdf)", lid, smi)
        continue
    ok += 1

print(f"done: {ok} succeeded, {len(failed)} failed")
if failed or bad_smiles:
    with open(os.path.join(outdir, "failed_ligands" + os.environ.get("LSB_JOBINDEX", "") + ".txt"), "w") as fh:
        for lid, smi in bad_smiles:
            fh.write(f"{lid}\t{smi}\tunparseable\n")
        for lid, smi in failed:
            fh.write(f"{lid}\t{smi}\tconformator_failed\n")
