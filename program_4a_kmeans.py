# Program 4a: K-Means clustering - ch1ex1 dataset, with different K values
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = pd.read_excel('/content/ch1ex1.xlsx')
points = df.values
xs = points[:, 0]
ys = points[:, 1]

k_values = [2, 3, 4, 5]          # different numbers of clusters
results = []                      # record the output for each K

for k in k_values:
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = model.fit_predict(points)
    centroids = model.cluster_centers_
    results.append((k, model.inertia_))

    print(f"\nK = {k}")
    print("Inertia (sum of squared distances to centroids):", round(model.inertia_, 3))
    print("Centroids:\n", centroids)

    # clusters + centroids (marked with X)
    plt.figure()
    plt.scatter(xs, ys, c=labels)
    plt.scatter(centroids[:, 0], centroids[:, 1], marker='X', s=200, c='red')
    plt.title(f'K-Means with K = {k}')
    plt.show()

# Summary table of recorded output
print("\nSummary")
print("K\tInertia")
for k, inertia in results:
    print(f"{k}\t{inertia:.3f}")

# Elbow plot to help choose K
plt.figure()
plt.plot([r[0] for r in results], [r[1] for r in results], 'o-')
plt.xlabel('K (number of clusters)')
plt.ylabel('Inertia')
plt.title('Elbow plot')
plt.show()
