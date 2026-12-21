from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINITE_MODEL_DIR = ROOT / "01_mutation_models/finite_model/results"
FINITE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
SHARED_SEGMENTS_DIR = ROOT / "02_shared_segments/results"
SHARED_SEGMENTS_DIR.mkdir(parents=True, exist_ok=True)


import msprime
import pandas as pd
import csv
import numpy as np
import sys
import matplotlib.pyplot as plt
from itertools import combinations
import seaborn as sns

def segment_calc(focal_row, sample_1, sample_2, df_var):
    focal = df_var.iloc[focal_row]
    focal_position = float(focal["Position"])
    d_l = focal_position
    d_r = 2_000_000 - 1 - focal_position #seq_len
    for _, row in df_var.iloc[focal_row + 1:].iterrows():
        genotypes = row["Human_Genotypes"]
        if genotypes[sample_1] != genotypes[sample_2]:
            d_r = float(row["Position"]) - focal_position - 1
            break

    for _, row in df_var.iloc[:focal_row].iloc[::-1].iterrows():
        genotypes = row["Human_Genotypes"]
        if genotypes[sample_1] != genotypes[sample_2]:
            d_l = focal_position - float(row["Position"]) - 1
            break

    return d_l, d_r, d_l + 1 + d_r


human_samples = [200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399]
ibs_lengths = [] 
pairs = pd.read_csv(SHARED_SEGMENTS_DIR / "pair_lengths.csv")
df_var = pd.read_csv(FINITE_MODEL_DIR / "finite_variants_100.csv")

df_var["Human_Genotypes"] = df_var["Human_Genotypes"].map(
    lambda text: [float(value) for value in text.strip("[]").replace(",", " ").split()]
)

row_by_position = {position: i for i, position in enumerate(df_var["Position"])}

index_by_sample = {sample_id: i for i, sample_id in enumerate(human_samples)}

ibs_lengths = []


for row in pairs.itertuples(index=False):
    focal_row = row_by_position[row.position]
    i = index_by_sample[row.sample_1]
    j = index_by_sample[row.sample_2]
    ibs_lengths.append(segment_calc(focal_row, i, j, df_var))


ibs_columns = ["ibs_left", "ibs_right", "ibs_length_bp"]
pairs[ibs_columns] = pd.DataFrame(ibs_lengths, index=pairs.index, columns=ibs_columns)
pairs.to_csv(SHARED_SEGMENTS_DIR / "length_ibs_by_variant.csv", index=False)

# import matplotlib.pyplot as plt

# x = pairs["length_bp"]
# y = pairs["ibs_length_bp"]
# limit = max(x.max(), y.max())

# fig, ax = plt.subplots(figsize=(6, 6))
# ax.scatter(x, y, s=6, alpha=0.2)
# ax.plot([0, limit], [0, limit], "--", color="gray")
# ax.set(
#     xlabel="IBD length (bp)",
#     ylabel="IBS length (bp)",
#     xlim=(0, limit),
#     ylim=(0, limit),
#     aspect="equal",
# )
plt.show()
