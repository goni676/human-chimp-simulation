from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEATMAPS_DIR = ROOT / "01_mutation_models/figures/heatmaps"
HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)
TMRCA_DIR = ROOT / "01_mutation_models/figures/tmrca"
TMRCA_DIR.mkdir(parents=True, exist_ok=True)


import msprime
import pandas as pd
import csv
import numpy as np
import sys
import matplotlib.pyplot as plt
from itertools import combinations
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from matplotlib.colors import LogNorm

#===========================#
# Demographic model - based on the simulations in "Deep coalescent history of the hominin lineage"
# - ancestral: 20,000
# 6 Mya (split: 200,000 generations) - ancestral population splits into proto1 and proto2 
# - human: 20,000
# - chimpanzee: 20,000
# more parameters:
# - generation time: 30 years
# - mutation rate: 1.25e-08
# - rec_rate = 1.1600523082788902e-08 
# https://github.com/trevorcousins/twin_peaks/blob/main/TMRCA_correlations_annotations_upload.ipynb
#===========================#
import pandas as pd
from itertools import combinations

import numpy as np
from itertools import combinations

N = 20_000
SPLIT_TIME = 200_000
SAMPLES = 1000

demography = msprime.Demography()
demography.add_population(name="Chimpanzee", initial_size=N)
demography.add_population(name="Human", initial_size=N)
demography.add_population(name="ANC", initial_size=N)

demography.add_population_split(time=SPLIT_TIME, derived=["Chimpanzee", "Human"], ancestral="ANC")

demography.sort_events()


#-----Simulate ancestry------#

ts = msprime.sim_ancestry(
    samples={"Chimpanzee": SAMPLES, "Human": SAMPLES},
    demography=demography,
    ploidy=2,
    sequence_length=2_000_000,
    recombination_rate=1.2e-8,
    random_seed=90,
    # record_migrations=True,
)



# generic mutation example
# ts = msprime.sim_ancestry(100, sequence_length=100, random_seed=1234)
# mts = msprime.sim_mutations(ts, rate=0.01, random_seed=5678)

mts = msprime.sim_mutations(ts, rate=1.3e-8, random_seed=32)

chimp_samples = np.array(ts.samples(population=0))
human_samples = np.array(ts.samples(population=1))


from itertools import combinations

def create_heatmap(site_id):
    position = mts.site(site_id).position
    tree = mts.at(position)

    samples = sorted(set(int(s) for s in human_samples))

    variant = next(mts.variants(samples=samples, left=position, right=position + 1))
    genotypes = dict(zip(samples, variant.genotypes))

    results = []

    for sample_1, sample_2 in combinations(samples, 2):
        tmrca = tree.tmrca(sample_1, sample_2)

        g1 = genotypes[sample_1]
        g2 = genotypes[sample_2]

        if g1 == 0 and g2 == 0:
            pair_type = "00"
        elif g1 == 1 and g2 == 1:
            pair_type = "11"
        elif {g1, g2} == {0, 1}:
            pair_type = "01"
        else:
            continue

        results.append({
            "sample_1": sample_1,
            "sample_2": sample_2,
            "tmrca_generations": tmrca,
            "pair_type": pair_type
        })

    df_tmrca = pd.DataFrame(results)

    df_00 = df_tmrca[df_tmrca["pair_type"] == "00"].copy()
    df_11 = df_tmrca[df_tmrca["pair_type"] == "11"].copy()
    df_01 = df_tmrca[df_tmrca["pair_type"] == "01"].copy()

    sample_to_idx = {s: i for i, s in enumerate(samples)}

    n = len(samples)
    tmrca_matrix = np.zeros((n, n))

    for row in df_tmrca.itertuples(index=False):
        i = sample_to_idx[row.sample_1]
        j = sample_to_idx[row.sample_2]

        tmrca_matrix[i, j] = row.tmrca_generations
        tmrca_matrix[j, i] = row.tmrca_generations

    idx_0 = [sample_to_idx[s] for s in samples if genotypes[s] == 0]
    idx_1 = [sample_to_idx[s] for s in samples if genotypes[s] == 1]

    def cluster_group(indices):
        if len(indices) <= 1:
            return indices

        submatrix = tmrca_matrix[np.ix_(indices, indices)]

        distances = squareform(submatrix)

        Z = linkage(distances, method="average")

        order = leaves_list(Z)

        return np.array(indices)[order].tolist()

    ordered_0 = cluster_group(idx_0)
    ordered_1 = cluster_group(idx_1)

    order = ordered_0 + ordered_1

    sorted_matrix = tmrca_matrix[np.ix_(order, order)]

    # for mut in mts.site(site_id).mutations:

    #     inherited = (
    #         mts.site(site_id).ancestral_state
    #         if mut.parent == -1
    #         else mts.mutation(mut.parent).derived_state
    #     )

    #     print(f"Mutation ID: {mut.id}")
    #     print(f"Mutation: {inherited} -> {mut.derived_state}")
    #     print(f"Mutation age: {mut.time:,.2f}")

    mutation_info = []

    for mut in mts.site(site_id).mutations:

        inherited = (
            mts.site(site_id).ancestral_state
            if mut.parent == -1
            else mts.mutation(mut.parent).derived_state
        )

        mutation_info.append(
            f"Mutation: {inherited} → {mut.derived_state} | Age: {mut.time:,.2f}"
        )

    mutation_text = "\n".join(mutation_info)



    max_11 = df_11["tmrca_generations"].max()
    min_01 = df_01["tmrca_generations"].min()

    from matplotlib.colors import LogNorm, ListedColormap
    from matplotlib.patches import Patch

    from matplotlib.colors import LogNorm

    plt.figure(figsize=(8, 7))

    sns.heatmap(
        sorted_matrix,
        cmap="coolwarm",
        norm=LogNorm(vmin=100, vmax=sorted_matrix.max()),
        xticklabels=False,
        yticklabels=False,
        cbar_kws={"label": "TMRCA (generations)"}
    )
    ax = plt.gca()


    plt.title(f"Pairwise TMRCA – Site {site_id}\n{mutation_text}")
    n0 = len(ordered_0)
    n1 = len(ordered_1)

    ticks = [n0 / 2, n0 + n1 / 2]
    labels = [f"Ancestral ({n0})", f"Derived ({n1})"]
    ax.axhline(n0, color="black", linewidth=1.5)
    ax.axvline(n0, color="black", linewidth=1.5)

    # Group labels
    for x, y, label in [
        (n0 / 2, n0 / 2, "00"),
        (n0 + n1 / 2, n0 / 2, "01"),
        (n0 / 2, n0 + n1 / 2, "10"),
        (n0 + n1 / 2, n0 + n1 / 2, "11")
    ]:
        ax.text(x, y, label, ha="center", va="center",
                fontsize=10, fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.8))
    plt.xticks(ticks, labels, rotation=0)
    plt.yticks(ticks, labels, rotation=0)

    plt.tight_layout()
    plt.savefig(HEATMAPS_DIR / f"heatmap_site_{site_id}.png", dpi=300, bbox_inches="tight")

    plt.figure(figsize=(8, 5))

    bins = np.geomspace(
        df_tmrca["tmrca_generations"].min(),
        df_tmrca["tmrca_generations"].max(),
        60
    )

    plt.hist(df_11["tmrca_generations"], bins=bins, 
            alpha=0.5, density=True, label="11", color="steelblue")

    plt.hist(df_01["tmrca_generations"], bins=bins, 
            alpha=0.5, density=True, label="01", color="indianred")

    plt.xscale("log")
    plt.xlabel("Pairwise TMRCA (generations)")
    plt.ylabel("Density")
    plt.title(f"TMRCA Distributions – Site {site_id}")

    plt.legend()
    plt.tight_layout()
    plt.savefig(TMRCA_DIR / f"tmrca_distribution_site_{site_id}.png", dpi=300, bbox_inches="tight")

    t_11 = np.sort(df_11["tmrca_generations"].dropna().to_numpy())
    t_01 = np.sort(df_01["tmrca_generations"].dropna().to_numpy())

    t = np.unique(np.concatenate([t_11, t_01]))

    y_11 = np.searchsorted(t_11, t, side="right") / len(t_11)
    y_01 = 1 - np.searchsorted(t_01, t, side="right") / len(t_01)

    plt.figure(figsize=(8, 5))

    plt.step(t, y_11, where="post", label="P(Tmrca_11 <= t)", color="steelblue")
    plt.step(t, y_01, where="post", label="P(Tmrca_01 > t)", color="indianred")

    plt.xscale("log")
    plt.ylim(0, 1.05)
    plt.xlabel("Time (generations)")
    plt.ylabel("Cumulative probability")
    plt.title(f"Cumulative TMRCA curves – Site {site_id}")

    plt.legend()
    plt.tight_layout()
    plt.savefig(TMRCA_DIR / f"cumulative_tmrca_site_{site_id}.png", dpi=300)

create_heatmap(7701)
create_heatmap(36025)
create_heatmap(12)
create_heatmap(17)
create_heatmap(3)


