
import msprime
import pandas as pd
import csv
import numpy as np
import sys
import matplotlib.pyplot as plt
from itertools import combinations
import seaborn as sns



# #===========================#
# # Demographic model - based on the simulations in "Deep coalescent history of the hominin lineage"
# # - ancestral: 20,000
# # 6 Mya (split: 200,000 generations) - ancestral population splits into proto1 and proto2 
# # - human: 20,000
# # - chimpanzee: 20,000
# # more parameters:
# # - generation time: 30 years
# # - mutation rate: 1.25e-08
# # - rec_rate = 1.1600523082788902e-08 
# # https://github.com/trevorcousins/twin_peaks/blob/main/TMRCA_correlations_annotations_upload.ipynb
# #===========================#
# import pandas as pd
# from itertools import combinations

# import numpy as np
# from itertools import combinations

# N = 20_000
# SPLIT_TIME = 200_000
# SAMPLES = 100

# demography = msprime.Demography()
# demography.add_population(name="Chimpanzee", initial_size=N)
# demography.add_population(name="Human", initial_size=N)
# demography.add_population(name="ANC", initial_size=N)

# demography.add_population_split(time=SPLIT_TIME, derived=["Chimpanzee", "Human"], ancestral="ANC")

# demography.sort_events()


# #-----Simulate ancestry------#

# ts = msprime.sim_ancestry(
#     samples={"Chimpanzee": SAMPLES, "Human": SAMPLES},
#     demography=demography,
#     ploidy=2,
#     sequence_length=2_000_000,
#     recombination_rate=1.2e-8,
#     random_seed=90,
#     # record_migrations=True,
# )



# # generic mutation example
# # ts = msprime.sim_ancestry(100, sequence_length=100, random_seed=1234)
# # mts = msprime.sim_mutations(ts, rate=0.01, random_seed=5678)

# mts = msprime.sim_mutations(ts, rate=1.3e-8, random_seed=32)

# # ts.samples returns an array of the sample *node IDs*
# chimp_samples = np.array(ts.samples(population=0))
# human_samples = np.array(ts.samples(population=1))



# # create mutations DF
# i = 0
# df_mut = pd.DataFrame(columns=["Site_ID", "Mutation_ID", "position", "fixed", "Inherited_State", "Derived_State", "Mutation_Age", "tMRCA", "Human_Carriers"])
# for site in mts.sites():
#     tree = mts.at(site.position)
#     for mut in site.mutations:
#         carriers = set(tree.samples(mut.node))
#         for mut_2 in site.mutations:
#             if mut_2.parent == mut.id:
#                 carriers -= set(tree.samples(mut_2.node))
#         human_carriers = [int(c) for c in carriers & set(ts.samples(population=1))]
#         fixed = len(human_carriers) == len(human_samples)
#         if len(human_carriers) == 0:
#             tmrca = np.nan
#         elif len(human_carriers) == 1:
#             tmrca = 0
#         else:
#             tmrca = find_tmrca(tree, human_carriers)
#         df_mut.loc[i] = [site.id, mut.id, site.position, fixed, mut.inherited_state, mut.derived_state, mut.time, tmrca, human_carriers]
#         i += 1
# df_mut.to_csv(f"finite_mutations_{SAMPLES}.csv", index=False)

# # create variants DF
# i = 0
# df_var = pd.DataFrame(columns=["Site_ID", "Position", "Site_Alleles", "Observed_Alleles_in_Humans", "Human_Genotypes"])
# for var in mts.variants(samples=human_samples):
#     human_genotypes = var.genotypes
#     alleles_set_in_human = set(human_genotypes)
#     df_var.loc[i] = [var.site.id, var.site.position, var.alleles, np.array(var.alleles)[sorted(alleles_set_in_human)], human_genotypes]
#     i += 1

# df_var.to_csv(f"finite_variants_{SAMPLES}.csv", index=False)


#=========================================#
def segment_calc(focal_row, sample_1, sample_2, df_var):
    focal = df_var.iloc[focal_row]
    focal_position = float(focal["Position"])
    d_l = focal_position
    d_r = 2_000_000 - 1 - focal_position #seq_len
    # print ("focal: ", focal_position)
    for _, row in df_var.iloc[focal_row + 1:].iterrows():
        genotypes = row["Human_Genotypes"]
        if genotypes[sample_1] != genotypes[sample_2]:
            d_r = float(row["Position"]) - focal_position - 1
            # print ("right: ", float(row["Position"]))
            break

    for _, row in df_var.iloc[:focal_row].iloc[::-1].iterrows():
        genotypes = row["Human_Genotypes"]
        if genotypes[sample_1] != genotypes[sample_2]:
            d_l = focal_position - float(row["Position"]) - 1
            # print ("left: ", float(row["Position"]))
            break

    return d_l + 1 + d_r


human_samples = [200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399]
ibs_lengths = [] 
pairs = pd.read_csv("pair_lengths.csv")
df_var = pd.read_csv("finite_variants_100.csv")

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


pairs["ibs_length_bp"] = ibs_lengths
pairs.to_csv("length_ibs.csv", index=False)

import matplotlib.pyplot as plt

x = pairs["length_bp"]
y = pairs["ibs_length_bp"]
limit = max(x.max(), y.max())

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(x, y, s=6, alpha=0.2)
ax.plot([0, limit], [0, limit], "--", color="gray")
ax.set(
    xlabel="IBD length (bp)",
    ylabel="IBS length (bp)",
    xlim=(0, limit),
    ylim=(0, limit),
    aspect="equal",
)
plt.show()