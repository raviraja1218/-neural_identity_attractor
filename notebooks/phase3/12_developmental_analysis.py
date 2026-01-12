"""
Developmental Implications Analysis
Creates: results/development/attractor_hierarchy.csv
         figures/phase3/developmental_tree.png
         results/development/pseudotime_analysis.csv
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from scipy.cluster import hierarchy
from sklearn.manifold import MDS
import os

# Set style
plt.style.use('default')
sns.set_style("whitegrid")
sns.set_palette("husl")

# Load data
print("🌱 Loading data for developmental analysis...")
with open('results/grn/centroid_attractors_final.pkl', 'rb') as f:
    attractors = pickle.load(f)

# Extract fixed points and metadata
neuron_types = list(attractors.keys())
fixed_points = np.array([attractors[nt]['fixed_point'] for nt in neuron_types])
categories = [attractors[nt].get('category', 'Unknown') for nt in neuron_types]
n_cells = [attractors[nt]['n_cells'] for nt in neuron_types]

# 1. Hierarchical clustering of attractors
print("🌳 Performing hierarchical clustering...")
pairwise_dist = squareform(pdist(fixed_points, metric='euclidean'))
linkage_matrix = hierarchy.linkage(pairwise_dist, method='average')

# Get cluster assignments at different levels
cluster_levels = {}
for n_clusters in [2, 3, 4, 5, 10]:
    cluster_labels = hierarchy.cut_tree(linkage_matrix, n_clusters=n_clusters).flatten()
    cluster_levels[f'cluster_{n_clusters}'] = cluster_labels

# Create hierarchy dataframe
hierarchy_df = pd.DataFrame({
    'neuron_type': neuron_types,
    'category': categories,
    'n_cells': n_cells
})
for level, labels in cluster_levels.items():
    hierarchy_df[level] = labels

hierarchy_df.to_csv('results/development/attractor_hierarchy.csv', index=False)

# 2. Multidimensional scaling for developmental trajectory
print("🔄 Performing MDS for developmental space...")
mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42)
mds_coords = mds.fit_transform(pairwise_dist)

# 3. Pseudotime analysis (simplified - using distance from "root")
# Assume root = point with minimum total distance to others
total_distances = pairwise_dist.sum(axis=1)
root_idx = np.argmin(total_distances)
root_type = neuron_types[root_idx]

# Calculate pseudotime as distance from root
pseudotime = pairwise_dist[root_idx, :]

# Create pseudotime dataframe
pseudotime_df = pd.DataFrame({
    'neuron_type': neuron_types,
    'category': categories,
    'pseudotime': pseudotime,
    'distance_to_root': pseudotime,
    'mds_x': mds_coords[:, 0],
    'mds_y': mds_coords[:, 1],
    'is_root': [i == root_idx for i in range(len(neuron_types))]
})
pseudotime_df.to_csv('results/development/pseudotime_analysis.csv', index=False)

# 4. Create visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Panel A: Dendrogram (developmental tree)
plt.subplot(2, 2, 1)
dendro = hierarchy.dendrogram(linkage_matrix, 
                             labels=neuron_types,
                             orientation='left',
                             leaf_font_size=8,
                             color_threshold=0.7 * max(linkage_matrix[:, 2]))
plt.title('A. Developmental Hierarchy of Neuronal Identities')
plt.xlabel('Distance')

# Add category colors
ax = plt.gca()
xlbls = ax.get_ymajorticklabels()
for lbl in xlbls:
    nt = lbl.get_text()
    cat = attractors[nt].get('category', 'Unknown')
    color_map = {'Sensory': '#1f77b4', 'Motor': '#d62728', 'Interneuron': '#2ca02c'}
    lbl.set_color(color_map.get(cat, 'black'))

# Panel B: MDS plot with pseudotime
plt.subplot(2, 2, 2)
scatter = axes[0, 1].scatter(mds_coords[:, 0], mds_coords[:, 1], 
                            c=pseudotime, cmap='viridis', s=100, alpha=0.7)

# Label some points
for i, (x, y, nt) in enumerate(zip(mds_coords[:, 0], mds_coords[:, 1], neuron_types)):
    if i % 3 == 0:  # Label every 3rd point to avoid clutter
        axes[0, 1].annotate(nt, (x, y), fontsize=8, alpha=0.7)

# Mark root
axes[0, 1].scatter(mds_coords[root_idx, 0], mds_coords[root_idx, 1], 
                   c='red', s=200, marker='*', edgecolors='black', label='Root')
axes[0, 1].set_xlabel('MDS Dimension 1')
axes[0, 1].set_ylabel('MDS Dimension 2')
axes[0, 1].set_title('B. Developmental Space (MDS)')
plt.colorbar(scatter, ax=axes[0, 1], label='Pseudotime (distance from root)')
axes[0, 1].legend()

# Panel C: Pseudotime distribution by category
plt.subplot(2, 2, 3)
sns.boxplot(data=pseudotime_df, x='category', y='pseudotime', ax=axes[1, 0])
axes[1, 0].set_xticklabels(axes[1, 0].get_xticklabels(), rotation=45)
axes[1, 0].set_ylabel('Pseudotime')
axes[1, 0].set_title('C. Pseudotime Distribution by Category')

# Panel D: Cluster visualization
plt.subplot(2, 2, 4)
n_clusters_show = 4
cluster_labels = hierarchy.cut_tree(linkage_matrix, n_clusters=n_clusters_show).flatten()

for cluster_id in range(n_clusters_show):
    cluster_mask = cluster_labels == cluster_id
    axes[1, 1].scatter(mds_coords[cluster_mask, 0], mds_coords[cluster_mask, 1],
                      label=f'Cluster {cluster_id}', s=80, alpha=0.7)

axes[1, 1].set_xlabel('MDS Dimension 1')
axes[1, 1].set_ylabel('MDS Dimension 2')
axes[1, 1].set_title(f'D. {n_clusters_show} Developmental Clusters')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('figures/phase3/developmental_tree.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ Developmental analysis complete!")
print(f"   - Saved: results/development/attractor_hierarchy.csv")
print(f"   - Saved: results/development/pseudotime_analysis.csv")
print(f"   - Saved: figures/phase3/developmental_tree.png")

# Summary
summary = f"""
Developmental Analysis Summary:
===============================
Total attractors: {len(neuron_types)}
Root attractor: {root_type} ({categories[root_idx]})

Developmental Clusters:
"""
cluster_labels_4 = hierarchy.cut_tree(linkage_matrix, n_clusters=4).flatten()
for cluster_id in range(4):
    cluster_mask = cluster_labels_4 == cluster_id
    cluster_types = [neuron_types[i] for i in np.where(cluster_mask)[0]]
    summary += f"\nCluster {cluster_id} ({sum(cluster_mask)} types):"
    summary += f"  {', '.join(cluster_types[:3])}" + ("..." if len(cluster_types) > 3 else "")

summary += f"\n\nPseudotime Statistics:"
summary += f"\n  Mean: {pseudotime.mean():.3f}"
summary += f"\n  Std: {pseudotime.std():.3f}"
summary += f"\n  Range: {pseudotime.min():.3f} to {pseudotime.max():.3f}"

summary += f"\n\nBy Category:"
for cat in set(categories):
    cat_mask = [c == cat for c in categories]
    cat_pseudotime = pseudotime[cat_mask]
    summary += f"\n  {cat}: Mean pseudotime = {cat_pseudotime.mean():.3f}"

print(summary)
with open('results/development/developmental_summary.txt', 'w') as f:
    f.write(summary)
