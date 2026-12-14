
import msprime
import pandas as pd
import csv
import numpy as np
import sys
import matplotlib.pyplot as plt
from itertools import combinations
import seaborn as sns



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


def shared_segments(mts, df_mut, human_samples):
    df_fixed = (
        df_mut.loc[df_mut["fixed"] == True]
        .sort_values("position")
        .reset_index(drop=True)
    )

    if df_fixed.empty:
        df_fixed["pair_count"] = 0
        df_fixed["mean_segment_length"] = np.nan
        df_fixed["variance_segment_length"] = np.nan
        df_fixed["std_segment_length"] = np.nan
        return df_fixed

    positions = df_fixed["position"].to_numpy()
    n_mutations = len(df_fixed)

    length_diff = np.zeros(n_mutations + 1)
    squared_length_diff = np.zeros(n_mutations + 1)
    count_diff = np.zeros(n_mutations + 1, dtype=np.int64)

    for sample1, sample2 in combinations(human_samples, 2):
        pair = tuple(sorted((int(sample1), int(sample2))))
        ibd = mts.ibd_segments(within=pair, store_segments=True)

        if pair not in ibd:
            continue

        for segment in ibd[pair]:
            start = positions.searchsorted(segment.left, side="left")
            end = positions.searchsorted(segment.right, side="left")

            if start == end:
                continue

            length = segment.right - segment.left

            length_diff[start] += length
            length_diff[end] -= length

            squared_length_diff[start] += length ** 2
            squared_length_diff[end] -= length ** 2

            count_diff[start] += 1
            count_diff[end] -= 1

    length_sum = np.cumsum(length_diff[:-1])
    squared_length_sum = np.cumsum(squared_length_diff[:-1])
    pair_count = np.cumsum(count_diff[:-1])

    mean_length = np.full(n_mutations, np.nan)
    mean_squared_length = np.full(n_mutations, np.nan)

    np.divide(
        length_sum,
        pair_count,
        out=mean_length,
        where=pair_count > 0,
    )

    np.divide(
        squared_length_sum,
        pair_count,
        out=mean_squared_length,
        where=pair_count > 0,
    )

    variance = mean_squared_length - mean_length ** 2

    variance = np.maximum(variance, 0)

    df_fixed["pair_count"] = pair_count
    df_fixed["mean_segment_length"] = mean_length
    df_fixed["variance_segment_length"] = variance
    df_fixed["std_segment_length"] = np.sqrt(variance)

    return df_fixed

def random_mutation_segments(mts, df_mut, human_samples, n_mutations, seed=42):
    df_fixed = df_mut.loc[df_mut["fixed"] == True].copy()

    selected = (
        df_fixed.sample(
            n=min(n_mutations, len(df_fixed)),
            random_state=seed,
        )
        .sort_values("position")
        .reset_index(drop=True)
    )

    positions = selected["position"].to_numpy()
    vectors = [[] for _ in range(len(selected))]
    samples = sorted(set(int(s) for s in human_samples))

    if not selected.empty:
        for pair in combinations(samples, 2):
            ibd = mts.ibd_segments(within=pair, store_segments=True)

            if pair not in ibd:
                continue

            for segment in ibd[pair]:
                start = positions.searchsorted(segment.left, side="left")
                end = positions.searchsorted(segment.right, side="left")

                length = float(segment.right - segment.left)

                for i in range(start, end):
                    vectors[i].append(length)

    selected["segment_lengths"] = vectors

    def summarize(values):
        x = np.asarray(values, dtype=float)

        if x.size == 0:
            return pd.Series({
                "pair_count": 0,
                "mean_length": np.nan,
                "median_length": np.nan,
                "q10_length": np.nan,
                "q90_length": np.nan,
                "std_length": np.nan,
                "cv_length": np.nan,
            })

        mean = x.mean()
        std = x.std(ddof=0)

        return pd.Series({
            "pair_count": x.size,
            "mean_length": mean,
            "median_length": np.median(x),
            "q10_length": np.percentile(x, 10),
            "q90_length": np.percentile(x, 90),
            "std_length": std,
            "cv_length": std / mean if mean > 0 else np.nan,
        })

    if selected.empty:
        return selected

    return pd.concat(
        [selected, selected["segment_lengths"].apply(summarize)],
        axis=1,
    )

def shared_segments_by_mutation(
    mts, df_mut, human_samples, n_mutations, seed=42
):
    df_fixed = df_mut.loc[df_mut["fixed"] == True].copy()

    selected = (
        df_fixed.sample(
            n=min(n_mutations, len(df_fixed)),
            random_state=seed,
        )
        .sort_values("position")
        .reset_index(drop=True)
    )

    positions = selected["position"].to_numpy()
    samples = sorted(set(int(s) for s in human_samples))

    pairs_vectors = [[] for _ in range(len(selected))]
    length_vectors = [[] for _ in range(len(selected))]
    tmrca_vectors = [[] for _ in range(len(selected))]

    if not selected.empty:
        for pair in combinations(samples, 2):
            ibd = mts.ibd_segments(
                within=pair,
                store_segments=True,
            )

            if pair not in ibd:
                continue

            for segment in ibd[pair]:
                start = positions.searchsorted(segment.left, side="left")
                end = positions.searchsorted(segment.right, side="left")

                if start == end:
                    continue

                length = float(segment.right - segment.left)
                pair_tmrca = float(mts.node(segment.node).time)

                for i in range(start, end):
                    pairs_vectors[i].append(pair)
                    length_vectors[i].append(length)
                    tmrca_vectors[i].append(pair_tmrca)

    selected["pairs"] = pairs_vectors
    selected["segment_lengths"] = length_vectors
    selected["pair_tmrcas"] = tmrca_vectors

    return selected


def find_tmrca(tree, carriers):
    curr_mrca = carriers[0]
    for carrier in carriers[1:]:
        curr_mrca = tree.mrca(curr_mrca, carrier)
    
    return tree.time(curr_mrca)


N = 20_000
SPLIT_TIME = 200_000
SAMPLES = 100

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

# ts.samples returns an array of the sample *node IDs*
chimp_samples = np.array(ts.samples(population=0))
human_samples = np.array(ts.samples(population=1))



# create mutations DF
i = 0
df_mut = pd.DataFrame(columns=["Site_ID", "Mutation_ID", "position", "fixed", "Inherited_State", "Derived_State", "Mutation_Age", "tMRCA", "Human_Carriers"])
for site in mts.sites():
    tree = mts.at(site.position)
    for mut in site.mutations:
        carriers = set(tree.samples(mut.node))
        for mut_2 in site.mutations:
            if mut_2.parent == mut.id:
                carriers -= set(tree.samples(mut_2.node))
        human_carriers = [int(c) for c in carriers & set(ts.samples(population=1))]
        fixed = len(human_carriers) == len(human_samples)
        if len(human_carriers) == 0:
            tmrca = np.nan
        elif len(human_carriers) == 1:
            tmrca = 0
        else:
            tmrca = find_tmrca(tree, human_carriers)
        df_mut.loc[i] = [site.id, mut.id, site.position, fixed, mut.inherited_state, mut.derived_state, mut.time, tmrca, human_carriers]
        i += 1
df_mut.to_csv(f"finite_mutations_{SAMPLES}.csv", index=False)

# create variants DF
i = 0
df_var = pd.DataFrame(columns=["Site_ID", "Position", "Site_Alleles", "Observed_Alleles_in_Humans", "Human_Genotypes"])
for var in mts.variants(samples=human_samples):
    human_genotypes = var.genotypes
    alleles_set_in_human = set(human_genotypes)
    df_var.loc[i] = [var.site.id, var.site.position, var.alleles, np.array(var.alleles)[sorted(alleles_set_in_human)], human_genotypes]
    i += 1

df_var.to_csv(f"finite_variants_{SAMPLES}.csv", index=False)


#=========================================#
#shared segment to tmrca

N_MUTATIONS = 1000

fixed = shared_segments(mts, df_mut, human_samples)
fixed.to_csv(f"shared_segments_tmrca_{SAMPLES}.csv")

df_test = random_mutation_segments(mts, df_mut, human_samples, N_MUTATIONS, seed=42)

df_test.to_csv(f"random{N_MUTATIONS}_summary.csv", index=False)

df_summary = df_test.drop(columns=["segment_lengths"]).copy()
df_summary.to_csv(f"random{N_MUTATIONS}_mutation_summary.csv", index=False)

metrics = {
    "mean_length": "Mean length (bp)",
    "median_length": "Median length (bp)",
    "q10_length": "10th percentile length (bp)",
    "q90_length": "90th percentile length (bp)",
    "std_length": "Length standard deviation (bp)",
    "cv_length": "Length CV",
}

correlation_rows = []

for metric in metrics:
    valid = df_summary[[metric, "tMRCA"]].dropna()

    correlation_rows.append({
        "metric": metric,
        "n_mutations": len(valid),
        "Pearson": valid[metric].corr(
            valid["tMRCA"], method="pearson"
        ),
        "Spearman": valid[metric].rank().corr(
    valid["tMRCA"].rank(),
    method="pearson",
),
    })

df_correlations = pd.DataFrame(correlation_rows).set_index("metric")
df_correlations.to_csv(f"random{N_MUTATIONS}_tmrca_correlations.csv")

print(df_summary.to_string(index=False))
print(df_correlations)

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for ax, (metric, label) in zip(axes.flat, metrics.items()):
    ax.scatter(
        df_summary[metric],
        df_summary["tMRCA"],
        s=45,
        alpha=0.8,
    )

    for _, row in df_summary.iterrows():
        if np.isfinite(row[metric]) and np.isfinite(row["tMRCA"]):
            ax.annotate(
                str(int(row["Mutation_ID"])),
                (row[metric], row["tMRCA"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
            )

    pearson = df_correlations.loc[metric, "Pearson"]
    spearman = df_correlations.loc[metric, "Spearman"]

    ax.set_xlabel(label)
    ax.set_ylabel("TMRCA (generations)")
    ax.set_title(f"Pearson = {pearson:.2f}; Spearman = {spearman:.2f}")

fig.suptitle("Segment length summaries vs. TMRCA")
fig.tight_layout()
fig.savefig(f"random{N_MUTATIONS}_length_metrics_vs_TMRCA.png", dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 5))

sns.heatmap(
    df_correlations[["Pearson", "Spearman"]],
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    ax=ax,
)

ax.set_title(f"Correlation with TMRCA — {N_MUTATIONS} random mutations")
ax.set_ylabel("Segment length metric")

fig.tight_layout()
fig.savefig(f"random{N_MUTATIONS}_TMRCA_correlation_heatmap.png", dpi=300)
plt.close(fig)

selected = shared_segments_by_mutation(
    mts, df_mut, human_samples, n_mutations=10, seed=42
)

pair_columns = ["pairs", "segment_lengths", "pair_tmrcas"]
pairs = (
    selected[["Mutation_ID", "position", *pair_columns]]
    .explode(pair_columns, ignore_index=True)
    .dropna(subset=pair_columns)
    .rename(columns={
        "segment_lengths": "length_bp",
        "pair_tmrcas": "tmrca_generations",
    })
)

pairs[["sample_1", "sample_2"]] = pairs.pop("pairs").tolist()
pairs = pairs.astype({"length_bp": float, "tmrca_generations": float})
pairs.to_csv("pair_lengths.csv", index=False)

for mutation_id, group in pairs.groupby("Mutation_ID"):
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ax.scatter(group["length_bp"], group["tmrca_generations"], s=8, alpha=0.25)
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Shared segment length (bp)",
        ylabel="Pairwise TMRCA (generations)",
        title=f"Mutation {mutation_id}",
    )
    fig.savefig(f"mutation_{mutation_id}.png", dpi=160)
    plt.close(fig)

# #plot
# plot_df = fixed_segments.dropna(
#     subset=["mean_segment_length", "tMRCA"]
# )

# fig, ax = plt.subplots(figsize=(8, 5))

# ax.scatter(
#     plot_df["mean_segment_length"],
#     plot_df["tMRCA"],
#     alpha=0.4,
#     s=15,
# )

# ax.set_xlabel("Mean shared segment length (bp)")
# ax.set_ylabel("Carriers' TMRCA (generations)")
# ax.set_title("Shared segment length vs. TMRCA")
# plt.tight_layout()
# fig.savefig(
#     f"shared_segment_length_vs_tmrca_{SAMPLES}.png",
#     dpi=300,
#     bbox_inches="tight",
# )
# cols = ["mean_segment_length", "tMRCA"]

# print("Pearson:", plot_df[cols].corr(method="pearson").iloc[0, 1])
# print("Spearman:", plot_df[cols].corr(method="spearman").iloc[0, 1])
# print("DONE")
# # plot
# def plot_fixation(df, filename, n_bins=100, color="blue"):
#     data = df[["tMRCA", "Mutation_Age", "fixed"]].dropna().copy()
#     fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
#     for ax, x_column, x_label in zip(axes, ["tMRCA", "Mutation_Age"], ["Carrier tMRCA (generations)", "Mutation Age (generations)"]):
#         data["bin"] = pd.qcut(data[x_column], q=n_bins, duplicates="drop")
#         summary = data.groupby("bin", observed=True).agg(x_mean=(x_column, "mean"), fixation_fraction=("fixed", "mean"))
#         ax.plot(summary["x_mean"], summary["fixation_fraction"], marker="o", color=color)
#         ax.set_xlabel(x_label)
#         ax.set_ylim(0, 1)
#         ax.grid(True)
#     axes[0].set_ylabel("Fraction fixed in the human sample")
#     fig.tight_layout()
#     fig.savefig(filename, dpi=300, bbox_inches="tight")
#     plt.close(fig)

# df_mut = pd.read_csv("finite_mutations_by_site_1000.csv")


#============Probability of fixation as a function of age/tMRCA=========#
# Keep mutations with human carriers for both fixation plots.
# df_human = df_mut[df_mut["tMRCA"].notna()].copy()
# plot_fixation(df_human, "finite_fixation.png", color="blue")




#plots
#Fixation Probability vs. Mutation Age
# l = df_mut["Mutation_Age"].tolist()
# s = pd.qcut(l, q=20, duplicates="drop")
# d_fixed = {interval: [] for interval in s.categories}
# d_age = {interval: [] for interval in s.categories}

# for i in range(len(l)):
#     d_fixed[s[i]].append(df_mut["fixed"].tolist()[i])
#     d_age[s[i]].append(df_mut["Mutation_Age"].tolist()[i])


# x = []
# y = []

# for interval in d_fixed.keys():
#     x.append(np.mean(d_age[interval]))
#     y.append(np.mean(d_fixed[interval]))

# plt.plot(x, y, marker="o")
# plt.xlabel("Mutation Age (generations)")
# plt.ylabel("Probability of Fixation")
# plt.ylim(0, 1)
# plt.grid(True)
# plt.savefig("Fixation Probability vs. Mutation Age.png", dpi=300, bbox_inches="tight")
# plt.close()


# #Fixation Probability vs. tMRCA
# l = df_mut["tMRCA"].tolist()
# s = pd.qcut(l, q=20, duplicates="drop")
# d_fixed = {interval: [] for interval in s.categories}
# d_tMRCA = {interval: [] for interval in s.categories}

# for i in range(len(l)):
#     d_fixed[s[i]].append(df_mut["fixed"].tolist()[i])
#     d_tMRCA[s[i]].append(df_mut["tMRCA"].tolist()[i])


# x = []
# y = []

# for interval in d_fixed:
#     if len(d_fixed[interval]) > 0:
#         x.append(np.mean(d_tMRCA[interval]))
#         y.append(np.mean(d_fixed[interval]))

# plt.plot(x, y, marker="o")
# plt.xlabel("Carrier tMRCA (generations)")
# plt.ylabel("Probability of Fixation")
# plt.ylim(0, 1)
# plt.grid(True)
# plt.savefig("Fixation Probability vs. tMRCA.png", dpi=300, bbox_inches="tight")
# plt.close()

