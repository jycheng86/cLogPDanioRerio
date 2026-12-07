#make up to N Conformator conformers per ligand in df_clogp_with_descriptors.csv
#usage: python make_ultradatabase_conformers.py [max_ligands (0 = all)] [outdir]
#run with the rdkit-env python; requires singularity and obabel on PATH
import os, sys, re, subprocess
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

BASE = "/pi/summer.thyme-umw/ultradabase_processed_database_files"
CSV = BASE + "/df_clogp_with_descriptors.csv"
SIF = "/pi/summer.thyme-umw/enamine-REAL-2.6billion/conformator_container.sif"
CONF = "/conformator_for_container/conformator_1.2.1/conformator"
LICENSE = "AAAAAAAlj9EAAAAUyxwDdCyZtsAwz4vyVITqDLaXh6M="
N_CONFS = 15

max_ligands = int(sys.argv[1]) if len(sys.argv) > 1 else 0
outdir = (sys.argv[2] if len(sys.argv) > 2 else "") or BASE + "/ultradatabase_ligand_conformers"
os.makedirs(outdir, exist_ok=True)

df = pd.read_csv(CSV, low_memory=False)

#pick ligands: valid CAS + SMILES that RDKit parses; one entry per CAS number
seen, ligands = set(), []
for cas, smi in zip(df["CAS#"], df["recovered_smiles"]):
    if not isinstance(cas, str) or not isinstance(smi, str):
        continue
    cas, smi = cas.strip(), smi.strip()
    if not cas or not smi or cas in seen:
        continue
    if Chem.MolFromSmiles(smi) is None:
        continue
    seen.add(cas)
    ligands.append((cas, smi))
print(f"{len(ligands)} unique ligands with valid SMILES")
if max_ligands:
    ligands = ligands[:max_ligands]

#LSF job array sharding: task k of N handles every Nth ligand
if os.environ.get("LSB_JOBINDEX") and len(sys.argv) > 3:
    k, n = int(os.environ["LSB_JOBINDEX"]), int(sys.argv[3])
    ligands = ligands[k - 1::n]
    print(f"task {k}/{n}: {len(ligands)} ligands")

ok, failed = 0, []
for cas, smi in ligands:
    name = re.sub(r"[^A-Za-z0-9_-]", "_", cas)
    d = os.path.join(outdir, name)
    os.makedirs(d, exist_ok=True)
    if any(f.startswith(name + "_") and f.endswith(".sdf") and not f.endswith("_confs.sdf") for f in os.listdir(d)):
        ok += 1
        continue  #already done
    with open(os.path.join(d, name + ".smi"), "w") as fh:
        fh.write(smi + "\n")
    cmd = (f"'{CONF}' --license '{LICENSE}' && '{CONF}' -i {name}.smi -o {name}_confs.sdf "
           f"-n {N_CONFS} --keep3d --hydrogens -v 0")
    subprocess.run(["singularity", "exec", SIF, "bash", "-lc", cmd], cwd=d,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    confs = os.path.join(d, name + "_confs.sdf")
    if not os.path.exists(confs) or os.path.getsize(confs) == 0:
        failed.append((cas, smi))
        print("FAILED", cas, smi)
        continue
    subprocess.run(["obabel", "-isdf", name + "_confs.sdf", "-O", name + "_.sdf", "-m"], cwd=d,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok += 1

print(f"done: {ok} succeeded, {len(failed)} failed")
if failed:
    with open(os.path.join(outdir, "failed_ligands" + os.environ.get("LSB_JOBINDEX", "") + ".txt"), "w") as fh:
        for cas, smi in failed:
            fh.write(f"{cas}\t{smi}\n")
