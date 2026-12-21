# %% 1. Imports and paths
from pathlib import Path

import msprime
import numpy as np
import pandas as pd
import tskit

# Support both script execution and interactive cells in VS Code.
start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(
    folder for folder in (start, *start.parents)
    if (folder / "01_mutation_models" / "finite_model").is_dir()
)
FINITE_MODEL_DIR = ROOT / "01_mutation_models/finite_model/results"
FINITE_MODEL_DIR.mkdir(parents=True, exist_ok=True)


# %% 2. Simulation parameters
N = 20_000                 # Effective population size for each population
SPLIT_TIME = 200_000       # Generations
SAMPLES = 100              # Individuals per population
PLOIDY = 2
SEQUENCE_LENGTH = 2_000_000  # bp
RECOMBINATION_RATE = 1.2e-8  # Per bp per generation
MUTATION_RATE = 1.3e-8       # Per bp per generation
ANCESTRY_SEED = 90
MUTATION_SEED = 32


# %% 3. Demographic model
#===========================#
# Demographic model - based on the simulations in "Deep coalescent history of the hominin lineage"
# - ancestral: 20,000
# 6 Mya (split: 200,000 generations) - ancestral population splits into proto1 and proto2 
# - human: 20,000
# - chimpanzee: 20,000
# Reference parameters from the study (simulation settings above):
# - generation time: 30 years
# - mutation rate: 1.25e-08
# - rec_rate = 1.1600523082788902e-08 
# https://github.com/trevorcousins/twin_peaks/blob/main/TMRCA_correlations_annotations_upload.ipynb
#===========================#

demography = msprime.Demography()
demography.add_population(name="Chimpanzee", initial_size=N)
demography.add_population(name="Human", initial_size=N)
demography.add_population(name="ANC", initial_size=N)

demography.add_population_split(time=SPLIT_TIME, derived=["Chimpanzee", "Human"], ancestral="ANC")

demography.sort_events()


# %% 4. Simulate ancestry and mutations
#-----Simulate ancestry------#

ts = msprime.sim_ancestry(
    samples={"Chimpanzee": SAMPLES, "Human": SAMPLES},
    demography=demography,
    ploidy=PLOIDY,
    sequence_length=SEQUENCE_LENGTH,
    recombination_rate=RECOMBINATION_RATE,
    random_seed=ANCESTRY_SEED,
    # record_migrations=True,
)



# generic mutation example
# ts = msprime.sim_ancestry(100, sequence_length=100, random_seed=1234)
# mts = msprime.sim_mutations(ts, rate=0.01, random_seed=5678)

mts = msprime.sim_mutations(ts, rate=MUTATION_RATE, random_seed=MUTATION_SEED)

# Store the rate with the mutated trees for downstream TMRCA estimation.
tables = mts.dump_tables()
tables.metadata_schema = tskit.MetadataSchema.permissive_json()
tables.metadata = {"recombination_rate": RECOMBINATION_RATE}
mts = tables.tree_sequence()
mts.dump(FINITE_MODEL_DIR / f"finite_{SAMPLES}.trees")

# ts.samples returns an array of the sample *node IDs*
chimp_samples = np.array(ts.samples(population=0))
human_samples = np.array(ts.samples(population=1))


# %% 5. Mutation and variant tables
def find_tmrca(tree, carriers):
    """Return the time in generations to the common ancestor of all carriers in this tree."""
    curr_mrca = carriers[0]
    for carrier in carriers[1:]:
        curr_mrca = tree.mrca(curr_mrca, carrier)
    
    return tree.time(curr_mrca)


human_nodes = set(human_samples)

# create mutations DF
mutation_rows = []
for site in mts.sites():
    tree = mts.at(site.position)
    for mut in site.mutations:
        carriers = set(tree.samples(mut.node))
        for mut_2 in site.mutations:
            if mut_2.parent == mut.id:
                carriers -= set(tree.samples(mut_2.node))
        human_carriers = [int(c) for c in carriers & human_nodes]
        fixed = len(human_carriers) == len(human_samples)
        if len(human_carriers) == 0:
            tmrca = np.nan
        elif len(human_carriers) == 1:
            tmrca = 0
        else:
            tmrca = find_tmrca(tree, human_carriers)
        mutation_rows.append([
            site.id, mut.id, site.position, fixed,
            mut.inherited_state, mut.derived_state, mut.time, tmrca,
            human_carriers,
        ])

df_mut = pd.DataFrame(mutation_rows, columns=[
    "Site_ID", "Mutation_ID", "position", "fixed",
    "Inherited_State", "Derived_State", "Mutation_Age", "tMRCA",
    "Human_Carriers",
])
df_mut.to_csv(FINITE_MODEL_DIR / f"finite_mutations_{SAMPLES}.csv", index=False)

# create variants DF
variant_rows = []
for var in mts.variants(samples=human_samples):
    human_genotypes = var.genotypes
    alleles_set_in_human = set(human_genotypes)
    variant_rows.append([
        var.site.id, var.site.position, var.alleles, np.array(var.alleles)[sorted(alleles_set_in_human)],
        human_genotypes,
    ])

df_var = pd.DataFrame(variant_rows, columns=[
    "Site_ID", "Position", "Site_Alleles", "Observed_Alleles_in_Humans",
    "Human_Genotypes",
])
df_var.to_csv(FINITE_MODEL_DIR / f"finite_variants_{SAMPLES}.csv", index=False)
