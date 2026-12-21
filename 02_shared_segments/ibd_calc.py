"""Compute IBD summaries and the pair table used by ibs_calc.py."""
from itertools import combinations
from pathlib import Path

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
SHARED_SEGMENTS_DIR = ROOT / "02_shared_segments/results"
SHARED_SEGMENTS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = 100
N_MUTATIONS = 1000
N_PAIR_MUTATIONS = 10
TREE_PATH = FINITE_MODEL_DIR / f"finite_{SAMPLES}.trees"


# %% Shared segment functions
def iter_ibd_segments(mts, human_samples, positions):
    """For each sample pair, yield IBD segments overlapping sorted mutation positions.
    Return the indices for positions[start:end], length in bp, pair and MRCA node.
    """
    if len(positions) == 0:
        return

    samples = sorted(set(map(int, human_samples)))
    for pair in combinations(samples, 2):
        ibd = mts.ibd_segments(within=pair, store_segments=True)
        if pair not in ibd:
            continue

        for segment in ibd[pair]:
            # Each segment includes its left boundary and excludes its right.
            start = positions.searchsorted(segment.left, side="left")
            end = positions.searchsorted(segment.right, side="left")
            if start < end:
                length = float(segment.right - segment.left)
                yield start, end, length, pair, segment.node


def select_fixed_mutations(df_mut, n, n_pairs, seed):
    """Sample before sorting to preserve the original seeded mutation choices."""
    fixed = df_mut.loc[df_mut["fixed"] == True].reset_index(drop=True)

    def sample(size):
        """Keep the original row indices to distinguish mutations at the same site."""
        return fixed.sample(n=min(size, len(fixed)), random_state=seed).sort_values("position")

    return fixed.sort_values("position"), sample(n), sample(n_pairs)


def calculate_ibd_segments(mts, df_mut, human_samples, n=N_MUTATIONS, n_pairs=N_PAIR_MUTATIONS, seed=42):
    """Compute all three analyses in one traversal of the sample pairs."""
    fixed, sampled, detailed = select_fixed_mutations(df_mut, n, n_pairs, seed)
    positions = fixed["position"].to_numpy()
    n_mutations = len(fixed)

    # Each boundary maps to the number of selected rows before it.
    # This lets us skip unsampled mutations even when a segment spans many sites.
    selected = fixed.index.isin(sampled.index.union(detailed.index))
    offsets = np.r_[0, selected.cumsum()]
    rows = fixed.index[selected].tolist()
    lengths = {i: [] for i in rows}
    pairs = {i: [] for i in detailed.index}
    times = {i: [] for i in detailed.index}

    length_diff = np.zeros(n_mutations + 1)
    squared_length_diff = np.zeros(n_mutations + 1)
    count_diff = np.zeros(n_mutations + 1, dtype=np.int64)

    for start, end, length, pair, node in iter_ibd_segments(mts, human_samples, positions):
        length_diff[start] += length
        length_diff[end] -= length
        squared_length_diff[start] += length ** 2
        squared_length_diff[end] -= length ** 2
        count_diff[start] += 1
        count_diff[end] -= 1

        for i in rows[offsets[start]:offsets[end]]:
            lengths[i].append(length)
            if i in pairs:
                pairs[i].append(pair)
                times[i].append(float(mts.node(node).time))

    sampled["segment_lengths"] = [lengths[i] for i in sampled.index]
    detailed["pairs"] = [pairs[i] for i in detailed.index]
    detailed["segment_lengths"] = [lengths[i] for i in detailed.index]
    detailed["pair_tmrcas"] = [times[i] for i in detailed.index]
    summary = aggregate_ibd_lengths_by_mutation(
        fixed.reset_index(drop=True), length_diff, squared_length_diff, count_diff
    )
    return summary, summarize_ibd_distribution(sampled.reset_index(drop=True)), pair_table(detailed)


def aggregate_ibd_lengths_by_mutation(df_fixed, length_diff, squared_length_diff, count_diff):
    """Recover counts, means and variances from cumulative segment contributions."""
    n_mutations = len(df_fixed)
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


def summarize_ibd_distribution(selected):
    """Add distribution statistics to the sampled mutations."""
    def summarize(values):
        """Summarize IBD lengths for one mutation using count, mean, median,
        10th and 90th percentiles, standard deviation and coefficient of variation.
        """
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
        return selected.reindex(columns=[*selected.columns, *summarize([]).index])

    return pd.concat(
        [selected, selected["segment_lengths"].apply(summarize)],
        axis=1,
    )


def pair_table(selected):
    """Expand the aligned lists into one row per mutation and sample pair."""
    columns = ["pairs", "segment_lengths", "pair_tmrcas"]
    pairs = (
        selected[["Mutation_ID", "position", *columns]]
        .explode(columns, ignore_index=True)
        .dropna(subset=columns)
        .rename(columns={"segment_lengths": "length_bp", "pair_tmrcas": "tmrca_generations"})
    )
    pairs[["sample_1", "sample_2"]] = pd.DataFrame(
        pairs.pop("pairs").tolist(), index=pairs.index, columns=["sample_1", "sample_2"]
    )
    return pairs.astype({"length_bp": float, "tmrca_generations": float})


# %% Shared segment analysis
def main():
    """Load the finite model and save all three IBD analyses."""
    mts = tskit.load(TREE_PATH)
    human_samples = mts.samples(population=1)
    df_mut = pd.read_csv(FINITE_MODEL_DIR / f"finite_mutations_{SAMPLES}.csv",
                         float_precision="round_trip", keep_default_na=False, na_values=[""])
    fixed, distributions, pairs = calculate_ibd_segments(
        mts, df_mut, human_samples, N_MUTATIONS, N_PAIR_MUTATIONS, seed=42
    )
    pairs.to_csv(SHARED_SEGMENTS_DIR / "pair_lengths.csv", index=False)
    fixed.to_csv(SHARED_SEGMENTS_DIR / f"shared_segments_tmrca_{SAMPLES}.csv")
    distributions.to_csv(SHARED_SEGMENTS_DIR / f"random{N_MUTATIONS}_summary.csv", index=False)

    df_summary = distributions.drop(columns=["segment_lengths"]).copy()
    df_summary.to_csv(SHARED_SEGMENTS_DIR / f"random{N_MUTATIONS}_mutation_summary.csv", index=False)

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
    df_correlations.to_csv(SHARED_SEGMENTS_DIR / f"random{N_MUTATIONS}_tmrca_correlations.csv")


if __name__ == "__main__":
    main()
