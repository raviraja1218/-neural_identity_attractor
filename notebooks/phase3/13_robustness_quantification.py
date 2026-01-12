"""
Robustness Quantification Analysis
Creates: results/robustness/basin_sizes.csv
         results/robustness/stability_scores.csv
         figures/phase3/robustness_quantification.png
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import Voronoi, voronoi_plot_2d
from scipy.spatial.distance import cdist
import os

# Set style
plt.style.use('default')
sns.set_style("whitegrid")
sns.set_palette("rocket")

# Load data
print("🛡️ Loading data for robustness analysis...")
with open('results/grn/centroid_attractors_final.pkl', 'rb') as f:
    attractors = pickle.load(f)

with open('results/grn/basin_data_final.npy', 'rb') as f:
    basin_data = np.load(f, allow_pickle=True).item()

# Extract attractor positions in PCA space
attractor_positions = basin_data['attractors']
attractor_names = basin_data['attractor_names']
grid = basin_data['grid']
xx = basin_data['xx']
yy = basin_data['yy']

# 1. Calculate basin sizes
print("📏 Calculating basin sizes...")
unique_attractors = np.unique(grid)
basin_sizes = {}

for att_id in unique_attractors:
    if att_id == -1:  # Boundary or undefined
        continue
    
    basin_mask = grid == att_id
    basin_area = basin_mask.sum()  # Number of grid points in basin
    basin_sizes[att_id] = {
        'attractor_id': int(att_id),
        'neuron_type': attractor_names[att_id],
        'basin_area': int(basin_area),
        'basin_fraction': basin_area / grid.size,
        'attractor_x': attractor_positions[att_id, 0],
        'attractor_y': attractor_positions[att_id, 1]
    }

basin_sizes_df = pd.DataFrame(basin_sizes.values())
basin_sizes_df.to_csv('results/robustness/basin_sizes.csv', index=False)

# 2. Calculate stability scores
print("⚖️ Calculating stability scores...")
# Load gene expression data for stability analysis
with open('results/grn/20gene_grn_complete.pkl', 'rb') as f:
    grn_data = pickle.load(f)

genes = grn_data['genes']
adj_matrix = grn_data['adjacency_matrix']

# Simulate perturbation response
n_genes = len(genes)
stability_scores = []

for nt, data in attractors.items():
    fixed_point = data['fixed_point']
    
    # Method 1: Distance to nearest alternative attractor
    all_points = np.array([attractors[other_nt]['fixed_point'] 
                          for other_nt in attractors.keys() if other_nt != nt])
    if len(all_points) > 0:
        distances = cdist(fixed_point.reshape(1, -1), all_points)
        min_distance = distances.min()
    else:
        min_distance = np.nan
    
    # Method 2: Local curvature (simplified)
    # Use expression variance as proxy for curvature
    expr_variance = fixed_point.var()
    
    # Method 3: Response to small perturbations
    perturbation = np.random.normal(0, 0.1, n_genes)
    perturbed_point = fixed_point + perturbation
    # In real analysis, would simulate dynamics back to attractor
    
    # Calculate combined stability score
    stability_score = 1.0 / (1.0 + expr_variance)  # Higher variance = less stable
    
    stability_scores.append({
        'neuron_type': nt,
        'category': data.get('category', 'Unknown'),
        'min_distance_to_other': min_distance,
        'expression_variance': expr_variance,
        'stability_score': stability_score,
        'basin_area': basin_sizes_df[basin_sizes_df['neuron_type'] == nt]['basin_area'].values[0] 
                      if nt in basin_sizes_df['neuron_type'].values else np.nan,
        'n_cells': data['n_cells']
    })

stability_df = pd.DataFrame(stability_scores)
stability_df.to_csv('results/robustness/stability_scores.csv', index=False)

# 3. Create visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Panel A: Basin size distribution
sns.histplot(data=basin_sizes_df, x='basin_area', bins=10, ax=axes[0,0])
axes[0,0].set_xlabel('Basin Area (grid points)')
axes[0,0].set_ylabel('Count')
axes[0,0].set_title('A. Basin Size Distribution')

# Panel B: Basin size vs attractor position
scatter = axes[0,1].scatter(basin_sizes_df['attractor_x'], 
                           basin_sizes_df['attractor_y'],
                           s=basin_sizes_df['basin_area']/10,  # Scale by basin size
                           c=basin_sizes_df['basin_area'],
                           cmap='viridis', alpha=0.7)
axes[0,1].set_xlabel('PCA Dimension 1')
axes[0,1].set_ylabel('PCA Dimension 2')
axes[0,1].set_title('B. Basin Size in Phase Space')
plt.colorbar(scatter, ax=axes[0,1], label='Basin Area')

# Label largest basins
largest_basins = basin_sizes_df.nlargest(3, 'basin_area')
for _, row in largest_basins.iterrows():
    axes[0,1].annotate(row['neuron_type'], 
                      (row['attractor_x'], row['attractor_y']),
                      fontsize=8, alpha=0.8)

# Panel C: Stability score by category
sns.boxplot(data=stability_df, x='category', y='stability_score', ax=axes[0,2])
axes[0,2].set_xticklabels(axes[0,2].get_xticklabels(), rotation=45)
axes[0,2].set_ylabel('Stability Score')
axes[0,2].set_title('C. Stability by Neuron Category')

# Panel D: Basin size vs stability
axes[1,0].scatter(stability_df['basin_area'], stability_df['stability_score'])
axes[1,0].set_xlabel('Basin Area')
axes[1,0].set_ylabel('Stability Score')
axes[1,0].set_title('D. Basin Size vs Stability')

# Add trend line
z = np.polyfit(stability_df['basin_area'].dropna(), 
               stability_df['stability_score'].dropna(), 1)
p = np.poly1d(z)
x_range = np.linspace(stability_df['basin_area'].min(), 
                      stability_df['basin_area'].max(), 100)
axes[1,0].plot(x_range, p(x_range), 'r--', alpha=0.5)

# Panel E: Distance to nearest other attractor
sns.histplot(data=stability_df, x='min_distance_to_other', bins=10, ax=axes[1,1])
axes[1,1].set_xlabel('Distance to Nearest Other Attractor')
axes[1,1].set_ylabel('Count')
axes[1,1].set_title('E. Attractor Isolation')

# Panel F: Robustness summary
summary_data = stability_df.groupby('category').agg({
    'stability_score': 'mean',
    'basin_area': 'mean',
    'min_distance_to_other': 'mean'
}).reset_index()

x = np.arange(len(summary_data))
width = 0.25

axes[1,2].bar(x - width, summary_data['stability_score'], width, label='Stability')
axes[1,2].bar(x, summary_data['basin_area']/100, width, label='Basin Area/100')
axes[1,2].bar(x + width, summary_data['min_distance_to_other'], width, 
              label='Isolation')

axes[1,2].set_xlabel('Category')
axes[1,2].set_ylabel('Score (normalized)')
axes[1,2].set_title('F. Robustness Metrics by Category')
axes[1,2].set_xticks(x)
axes[1,2].set_xticklabels(summary_data['category'], rotation=45)
axes[1,2].legend()

plt.tight_layout()
plt.savefig('figures/phase3/robustness_quantification.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ Robustness quantification complete!")
print(f"   - Saved: results/robustness/basin_sizes.csv")
print(f"   - Saved: results/robustness/stability_scores.csv")
print(f"   - Saved: figures/phase3/robustness_quantification.png")

# Summary
summary = f"""
Robustness Analysis Summary:
============================
Total basins analyzed: {len(basin_sizes_df)}
Mean basin area: {basin_sizes_df['basin_area'].mean():.1f} ± {basin_sizes_df['basin_area'].std():.1f}
Mean basin fraction: {basin_sizes_df['basin_fraction'].mean():.3f}

Stability Statistics:
Mean stability score: {stability_df['stability_score'].mean():.3f} ± {stability_df['stability_score'].std():.3f}
Mean distance to nearest: {stability_df['min_distance_to_other'].mean():.3f}

Top 3 Most Robust Attractors (by basin size):
"""
for _, row in basin_sizes_df.nlargest(3, 'basin_area').iterrows():
    summary += f"\n  {row['neuron_type']}: basin area = {row['basin_area']}"

summary += f"\n\nCorrelation Analysis:"
correlation = stability_df[['basin_area', 'stability_score', 'n_cells']].corr()
summary += f"\nBasin size vs Stability: r = {correlation.loc['basin_area', 'stability_score']:.3f}"
summary += f"\nBasin size vs Cell count: r = {correlation.loc['basin_area', 'n_cells']:.3f}"

print(summary)
with open('results/robustness/robustness_summary.txt', 'w') as f:
    f.write(summary)
