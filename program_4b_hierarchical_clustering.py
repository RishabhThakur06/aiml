# Program 4b: Hierarchical clustering - seeds_less_rows dataset
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

seeds_df = pd.read_excel('/content/seeds-less-rows.xlsx')

# Remove the grain variety column, keep it for later comparison
varieties = list(seeds_df.pop('grain_variety'))
samples = seeds_df.values

# Hierarchical clustering with complete linkage + dendrogram
mergings = linkage(samples, method='complete')
dendrogram(mergings,
           labels=varieties,
           leaf_rotation=90,
           leaf_font_size=8)
plt.show()

# Extract cluster labels by cutting the dendrogram at distance 6
labels = fcluster(mergings, 6, criterion='distance')
df = pd.DataFrame({'labels': labels, 'varieties': varieties})
ct = pd.crosstab(df['labels'], df['varieties'])
print(ct)
