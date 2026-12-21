"""Measure base-by-base IBS on the same trees used for the IBD pairs."""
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
ERROR_RATES = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
PHASING_ERROR_RATES = (1e-4, 1e-3, 1e-2, 5e-2, 1e-1)
TREE_PATH = FINITE_MODEL_DIR / f"finite_{SAMPLES}.trees"


def sample_sequences(mts, human_samples):
    """Return a writable DNA sequence for each human sample, keyed by node ID."""
    # Use one reproducible reference for all samples at invariant positions.
    rng = np.random.default_rng(42)
    reference = "".join(
        rng.choice(["A", "C", "G", "T"], size=int(mts.sequence_length))
    )
    alignments = mts.alignments(
        samples=human_samples,
        reference_sequence=reference,
    )
    return {
        int(node): np.frombuffer(sequence.encode("ascii"), dtype="S1").copy()
        for node, sequence in zip(human_samples, alignments)
    }


def introduce_sequencing_errors(sequences, error_rate, seed, focal_positions):
    """Apply independent substitutions only outside the focal sites."""
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"), dtype="S1")
    noisy = {}
    for node, sequence in sequences.items():
        # A binomial count and uniform distinct sites give iid Bernoulli errors.
        count = rng.binomial(len(sequence), error_rate)
        if count == 0:
            noisy[node] = sequence
            continue
        sites = rng.choice(len(sequence), size=count, replace=False)
        original = bases.searchsorted(sequence[sites])
        # A nonzero cyclic shift selects one of the three alternative bases.
        replacements = (original + rng.integers(1, 4, size=count)) % 4
        noisy[node] = sequence.copy()
        # Mask after drawing to preserve the seeded errors at all other bases.
        allowed = ~np.isin(sites, focal_positions)
        noisy[node][sites[allowed]] = bases[replacements[allowed]]
    return noisy


def human_snps(mts, samples):
    """Return sites with at least two observed nucleotide alleles among humans."""
    return np.array([
        int(v.site.position) for v in mts.variants(samples=samples)
        if v.genotypes.min() != v.genotypes.max()
    ], dtype=int)


def introduce_phasing_errors(mts, sequences, snps, p, seed):
    """Switch homologs independently per diploid at each human SNP with probability p.
    A switch starts at the SNP and persists until the next switch.
    """
    rng = np.random.default_rng(seed)
    phased = {}
    switches = {}
    for node in sequences:
        if node in phased:
            continue
        individual = mts.node(node).individual
        if individual == tskit.NULL:
            raise ValueError(f"Missing individual for node {node}")
        a, b = map(int, mts.individual(individual).nodes)
        events = rng.binomial(1, p, size=len(snps))
        boundaries = snps[events == 1]
        # Swap entire tracts, including sequencing errors outside the original SNPs.
        phased[a], phased[b] = sequences[a].copy(), sequences[b].copy()
        for left, right in zip(boundaries[::2], np.append(boundaries[1::2], len(sequences[a]))):
            phased[a][left:right] = sequences[b][left:right]
            phased[b][left:right] = sequences[a][left:right]
        switches[a] = (b, boundaries)
        switches[b] = (a, boundaries)
    return phased, switches


def calculate_phased_ibs(pairs, phased, switches, rate):
    """Anchor the observed haplotype labels to the true nodes at each focal site."""
    results = []
    for position, group in pairs.groupby("position"):
        anchored = {}
        for node, (partner, boundaries) in switches.items():
            reversed_phase = boundaries.searchsorted(position, side="right") % 2
            anchored[node] = phased[partner if reversed_phase else node]
        results.append(calculate_ibs(group, anchored, rate))
    return pd.concat(results).reindex(pairs.index)


def matching_prefix(a, b):
    """Count matching bases from the start of two equal-length sequences.
    Compare in blocks and stop at the first mismatch.
    """
    for start in range(0, len(a), 4096):
        block = slice(start, start + 4096)
        different = a[block] != b[block]
        if different.any():
            return start + int(different.argmax())
    return len(a)


def segment_calc(position, sample_1, sample_2, sequences):
    """Return left, right and total IBS lengths in bp around a zero-based position.
    Only the total includes the focal base. A focal mismatch gives three zeros.
    """
    a, b = sequences[sample_1], sequences[sample_2]
    pos = int(position)
    if pos != position or not 0 <= pos < len(a):
        raise ValueError(f"Invalid focal position: {position}")
    if a[pos] != b[pos]:
        return 0, 0, 0
    left = matching_prefix(a[:pos][::-1], b[:pos][::-1])
    right = matching_prefix(a[pos + 1:], b[pos + 1:])
    return left, right, left + 1 + right


def calculate_ibs(pairs, sequences, recombination_rate):
    """Add IBS lengths and estimated TMRCA in generations to a copy of the pairs table.
    Use 1 / (recombination_rate * total IBS length) for positive lengths only.
    """
    result = pairs.copy()
    lengths = [
        segment_calc(row.position, row.sample_1, row.sample_2, sequences)
        for row in pairs.itertuples(index=False)
    ]
    columns = ["ibs_left", "ibs_right", "ibs_length_bp"]
    result[columns] = pd.DataFrame(lengths, columns=columns, index=result.index)
    length = result["ibs_length_bp"]
    result["Estimated_TMRCA"] = 1 / (recombination_rate * length.where(length > 0))
    return result


def add_combined_errors(result, pairs, mts, sequences):
    """Reuse single-error seeds, applying sequencing errors before phase switches."""
    snps = human_snps(mts, mts.samples(population=1))
    focal = pairs["position"].unique().astype(int)
    rate = mts.metadata["recombination_rate"]
    for seed, q in enumerate(ERROR_RATES, start=43):
        noisy = introduce_sequencing_errors(sequences, q, seed, focal)
        for phase_seed, p in enumerate(PHASING_ERROR_RATES, start=101):
            phased, switches = introduce_phasing_errors(mts, noisy, snps, p, phase_seed)
            observed = calculate_phased_ibs(pairs, phased, switches, rate)
            suffix = f"seq_{q:.0e}_phase_{p:.0e}".replace("e-0", "e-")
            for column in ("ibs_length_bp", "Estimated_TMRCA"):
                result[f"combined_{column}_{suffix}"] = observed[column]
            del phased
        del noisy


def main():
    """Load the tree sequence and compare each pair around its focal site."""
    mts = tskit.load(TREE_PATH)
    pairs = pd.read_csv(SHARED_SEGMENTS_DIR / "pair_lengths.csv", float_precision="round_trip")
    sequences = sample_sequences(mts, mts.samples(population=1))

    rate = mts.metadata["recombination_rate"]
    result = calculate_ibs(pairs, sequences, rate)
    focal_positions = pairs["position"].unique().astype(int)
    for seed, error_rate in enumerate(ERROR_RATES, start=43):
        noisy = introduce_sequencing_errors(sequences, error_rate, seed, focal_positions)
        observed = calculate_ibs(pairs, noisy, rate)
        suffix = f"{error_rate:.0e}".replace("e-0", "e-")
        for column in ("ibs_length_bp", "Estimated_TMRCA"):
            result[f"{column}_{suffix}"] = observed[column]
        del noisy

    # Phasing only: always start from the original, error-free sequences.
    snps = human_snps(mts, mts.samples(population=1))
    for seed, p in enumerate(PHASING_ERROR_RATES, start=101):
        phased, switches = introduce_phasing_errors(mts, sequences, snps, p, seed)
        observed = calculate_phased_ibs(pairs, phased, switches, rate)
        suffix = f"{p:.0e}".replace("e-0", "e-")
        for column in ("ibs_length_bp", "Estimated_TMRCA"):
            result[f"phasing_{column}_{suffix}"] = observed[column]
        del phased
    add_combined_errors(result, pairs, mts, sequences)
    result.to_csv(SHARED_SEGMENTS_DIR / "length_ibs.csv", index=False)


if __name__ == "__main__":
    main()
