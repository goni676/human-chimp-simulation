import ast
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


df_vectors = pd.read_csv(
    "shared_segments_tmrca_50.csv",
    converters={
        "pairs": ast.literal_eval,
        "segment_lengths": ast.literal_eval,
        "pair_tmrcas": ast.literal_eval,
    },
)
df_cv = df_vectors.copy()

df_cv["segment_lengths"] = df_cv["segment_lengths"].apply(
    lambda x: ast.literal_eval(x) if isinstance(x, str) else x
)

# מקדם שונות = סטיית תקן / ממוצע
df_cv["cv_segment_length"] = np.divide(
    np.sqrt(df_cv["variance_segment_length"]),
    df_cv["mean_segment_length"],
    out=np.full(len(df_cv), np.nan),
    where=df_cv["mean_segment_length"].to_numpy() > 0,
)

df_cv.to_csv("shared_segments_with_cv.csv", index=False)

# עשר המוטציות עם מקדם השונות הגבוה ביותר
top10 = (
    df_cv.loc[np.isfinite(df_cv["cv_segment_length"])]
    .nlargest(10, "cv_segment_length")
    .copy()
)

top10.to_csv("top10_cv_mutations.csv", index=False)

# היסטוגרמה לכל מוטציה
for _, mutation in top10.iterrows():
    mutation_id = int(mutation["Mutation_ID"])

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        mutation["segment_lengths"],
        bins=30,
        edgecolor="white",
    )

    ax.axvline(
        mutation["mean_segment_length"],
        color="red",
        linestyle="--",
        label="Mean",
    )

    ax.set_xlabel("Shared segment length (bp)")
    ax.set_ylabel("Number of pairs")
    ax.set_title(
        f"Mutation {mutation_id} — "
        f"CV = {mutation['cv_segment_length']:.2f}"
    )
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        f"segment_lengths_mutation_{mutation_id}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
# mutation = (
#     df_vectors.loc[df_vectors["segment_lengths"].map(len) > 0]
#     .sample(n=1, random_state=5)
#     .iloc[0]
# )

# mutation_id = int(mutation["Mutation_ID"])

# fig, ax = plt.subplots(figsize=(8, 5))
# mean_length = sum(mutation["segment_lengths"]) / len(
#     mutation["segment_lengths"]
# )

# ax.axhline(
#     mutation["tMRCA"],
#     color="red",
#     linestyle="--",
#     label="TMRCA of all carriers",
# )
# ax.legend()

# ax.legend()
# ax.scatter(
#     mutation["segment_lengths"],
#     mutation["pair_tmrcas"],
#     s=15,
#     alpha=0.4,
# )

# ax.set_xlabel("Shared segment length (bp)")
# ax.set_ylabel("Pairwise TMRCA (generations)")
# ax.set_title(f"Shared segment length vs. TMRCA — mutation {mutation_id}")

# fig.tight_layout()
# fig.savefig(
#     f"pairwise_length_vs_tmrca_mutation_{mutation_id}.png",
#     dpi=300,
#     bbox_inches="tight",
# )

# plt.show()

# fig, ax = plt.subplots(figsize=(8, 5))

# ax.hist(
#     mutation["segment_lengths"],
#     bins=30,
#     edgecolor="white",
# )

# ax.set_xlabel("Shared segment length (bp)")
# ax.set_ylabel("Number of pairs")
# ax.set_title(
#     f"Shared segment lengths — mutation {int(mutation['Mutation_ID'])}"
# )

# fig.tight_layout()
# fig.savefig(
#     f"segment_length_distribution_mutation_{int(mutation['Mutation_ID'])}.png",
#     dpi=300,
#     bbox_inches="tight",
# )

# plt.show()