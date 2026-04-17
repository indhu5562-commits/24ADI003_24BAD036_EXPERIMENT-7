print("Indhumathi 24BAD036")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans

df = pd.read_csv(r"c:\Users\Indhumathi\Downloads\archive (5).zip")

print(df.head())

print("\nMissing Values:\n", df.isnull().sum())

df = df.drop("CustomerID", axis=1)

df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

aic = []
bic = []
K_range = range(1, 11)

for k in K_range:
    gmm = GaussianMixture(n_components=k, random_state=42)
    gmm.fit(X_scaled)
    aic.append(gmm.aic(X_scaled))
    bic.append(gmm.bic(X_scaled))

plt.figure(figsize=(6,4))
plt.plot(K_range, aic, label='AIC')
plt.plot(K_range, bic, label='BIC')
plt.xlabel("Number of Components")
plt.ylabel("Score")
plt.title("AIC vs BIC")
plt.legend()
plt.show()

k = 5
gmm = GaussianMixture(n_components=k, random_state=42)
gmm.fit(X_scaled)

probs = gmm.predict_proba(X_scaled)

labels = gmm.predict(X_scaled)
df['GMM_Cluster'] = labels

print("\nClustered Data:\n", df.head())

print("\nLog-Likelihood:", gmm.score(X_scaled))
print("AIC:", gmm.aic(X_scaled))
print("BIC:", gmm.bic(X_scaled))

sil_score = silhouette_score(X_scaled, labels)
print("Silhouette Score:", sil_score)

plt.figure(figsize=(6,5))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels, cmap='viridis')
plt.title("GMM Clustering")
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.show()

print("\nCluster Probabilities (first 5 rows):\n")
print(probs[:5])

import numpy as np

x = np.linspace(X_scaled[:,0].min(), X_scaled[:,0].max(), 100)
y = np.linspace(X_scaled[:,1].min(), X_scaled[:,1].max(), 100)
X_grid, Y_grid = np.meshgrid(x, y)
grid = np.column_stack([X_grid.ravel(), Y_grid.ravel()])

Z = -gmm.score_samples(grid)
Z = Z.reshape(X_grid.shape)

plt.figure(figsize=(6,5))
plt.contour(X_grid, Y_grid, Z)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels, cmap='viridis')
plt.title("GMM Contours")
plt.show()

kmeans = KMeans(n_clusters=k, random_state=42)
k_labels = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=k_labels, cmap='viridis')
plt.title("K-Means")

plt.subplot(1,2,2)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels, cmap='viridis')
plt.title("GMM")

plt.show()

print("\nGMM Cluster Means:\n")
print(df.groupby('GMM_Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean())