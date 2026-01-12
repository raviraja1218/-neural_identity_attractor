"""
Statistical Analysis of Attractor Properties
Creates: results/stats/attractor_statistics.csv
         figures/phase3/statistical_analysis.png
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from scipy.cluster import hierarchy
from scipy.stats import f_oneway, ttest_ind
import os

# Set style
plt.style.use('default')
sns.set_style("whitegrid")
sns.set_palette("husl")

# Load data
print("📊 Loading attractor data...")
with open('results/grn/centroid_attractors_final.pkl', 'rb') as f:
    attractors = pickle.load(f)

with open('results/grn/20gene_grn_complete.pkl', 'rb') as f:
    grn_data = pickle.load(f)

# Load gene expression data
import scanpy as sc
adata = sc.read_h5ad('processed/adata_neurons_normalized.h5ad')
identity_genes = grn_data['genes']

# 1. Calculate statistical properties
stats_rows = []
for neuron_type, data in attractors.items():
    fp = data['fixed_point']
    centroid = data['centroid']
    
    # Get cells of this type
    mask = adata.obs['neuron_type_broad'] == neuron_type
    if mask.sum() > 0:
        expr_subset = adata[mask, identity_genes].X.toarray()
        mean_expr = expr_subset.mean(axis=0)
        var_expr = expr_subset.var(axis=0)
        cv_expr = np.std(expr_subset, axis=0) / (np.mean(expr_subset, axis=0) + 1e-10)
    else:
        mean_expr = centroid
        var_expr = np.zeros_like(centroid)
        cv_expr = np.zeros_like(centroid)
    
    stats_rows.append({
        'neuron_type': neuron_type,
        'category': data.get('category', 'Unknown'),
        'n_cells': data['n_cells'],
        'expression_norm': np.linalg.norm(fp),
        'mean_expression': fp.mean(),
        'expression_range': fp.max() - fp.min(),
        'var_within': var_expr.mean() if mask.sum() > 0 else 0,
        'cv_within': cv_expr.mean() if mask.sum() > 0 else 0,
        'robustness_score': data.get('robustness_score', 0.5),
        'is_centroid_proxy': data.get('is_centroid_proxy', True)
    })

stats_df = pd.DataFrame(stats_rows)

# 2. Calculate pairwise distances
fixed_points = np.array([data['fixed_point'] for data in attractors.values()])
pairwise_dist = squareform(pdist(fixed_points, metric='euclidean'))
neuron_types = list(attractors.keys())

dist_df = pd.DataFrame(pairwise_dist, index=neuron_types, columns=neuron_types)

# 3. ANOVA across categories
categories = stats_df['category'].unique()
category_means = {}
for cat in categories:
    cat_data = stats_df[stats_df['category'] == cat]['expression_norm']
    category_means[cat] = cat_data.mean()

# Perform ANOVA if we have multiple categories
if len(categories) > 1:
    anova_data = [stats_df[stats_df['category'] == cat]['expression_norm'].values 
                  for cat in categories]
    f_stat, p_value = f_oneway(*anova_data)
else:
    f_stat, p_value = np.nan, np.nan

# 4. Save statistical results
print("💾 Saving statistical results...")
stats_df.to_csv('results/stats/attractor_statistics.csv', index=False)
dist_df.to_csv('results/stats/pairwise_distances.csv', index=True)

# 5. Create visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Panel 1: Expression norm by category
sns.boxplot(data=stats_df, x='category', y='expression_norm', ax=axes[0,0])
axes[0,0].set_title('Expression Norm by Category')
axes[0,0].set_xticklabels(axes[0,0].get_xticklabels(), rotation=45)

# Panel 2: Within vs between variance
if 'var_within' in stats_df.columns:
    axes[0,1].scatter(stats_df['var_within'], stats_df['expression_norm'])
    axes[0,1].set_xlabel('Within-Type Variance')
    axes[0,1].set_ylabel('Expression Norm')
    axes[0,1].set_title('Variance vs Expression Level')

# Panel 3: Pairwise distance heatmap
im = axes[0,2].imshow(pairwise_dist, cmap='viridis')
plt.colorbar(im, ax=axes[0,2])
axes[0,2].set_title('Pairwise Distances')
axes[0,2].set_xticks([])
axes[0,2].set_yticks([])

# Panel 4: Hierarchical clustering
linkage = hierarchy.linkage(pairwise_dist, method='average')
dendro = hierarchy.dendrogram(linkage, labels=neuron_types, ax=axes[1,0], 
                              orientation='left', leaf_font_size=8)
axes[1,0].set_title('Hierarchical Clustering')

# Panel 5: Robustness distribution
sns.histplot(stats_df['robustness_score'], bins=10, ax=axes[1,1])
axes[1,1].set_xlabel('Robustness Score')
axes[1,1].set_ylabel('Count')
axes[1,1].set_title('Robustness Distribution')

# Panel 6: Cell count vs expression
axes[1,2].scatter(stats_df['n_cells'], stats_df['expression_norm'])
axes[1,2].set_xlabel('Number of Cells')
axes[1,2].set_ylabel('Expression Norm')
axes[1,2].set_title('Population Size vs Expression Level')

plt.tight_layout()
plt.savefig('figures/phase3/statistical_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ Statistical analysis complete!")
print(f"   - Saved: results/stats/attractor_statistics.csv")
print(f"   - Saved: results/stats/pairwise_distances.csv")
print(f"   - Saved: figures/phase3/statistical_analysis.png")

# Create summary report
summary = f"""
Statistical Analysis Summary:
=============================
Total attractors analyzed: {len(stats_df)}
Categories: {', '.join(categories)}
Mean expression norm: {stats_df['expression_norm'].mean():.3f} ± {stats_df['expression_norm'].std():.3f}
Mean robustness score: {stats_df['robustness_score'].mean():.3f} ± {stats_df['robustness_score'].std():.3f}
ANOVA F-statistic (across categories): {f_stat:.3f}
ANOVA p-value: {p_value:.3f}

Category Statistics:
"""

for cat in categories:
    cat_stats = stats_df[stats_df['category'] == cat]
    summary += f"\n{cat}:"
    summary += f"  N={len(cat_stats)}"
    summary += f"  Mean norm={cat_stats['expression_norm'].mean():.3f}"
    summary += f"  Mean robustness={cat_stats['robustness_score'].mean():.3f}"

with open('results/stats/statistical_summary.txt', 'w') as f:
    f.write(summary)

print(summary)
