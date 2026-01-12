"""
Fixed Statistical Analysis
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from scipy.cluster import hierarchy
from scipy.stats import f_oneway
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
    
    # FIX: Use available metadata column
    # Check what columns exist
    print(f"Available columns in adata.obs: {list(adata.obs.columns)[:10]}...")
    
    # Use broad categories if available, otherwise estimate
    if 'neuron_type' in adata.obs.columns:
        # Find similar cells based on expression
        from scipy.spatial.distance import cdist
        expr_data = adata[:, identity_genes].X.toarray()
        fixed_point_expanded = np.tile(fp, (expr_data.shape[0], 1))
        distances = np.linalg.norm(expr_data - fixed_point_expanded, axis=1)
        closest_idx = np.argsort(distances)[:min(100, len(distances))]
        mean_expr = expr_data[closest_idx].mean(axis=0)
        var_expr = expr_data[closest_idx].var(axis=0)
        cv_expr = np.std(expr_data[closest_idx], axis=0) / (np.mean(expr_data[closest_idx], axis=0) + 1e-10)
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
        'var_within': var_expr.mean() if 'var_expr' in locals() and var_expr.size > 0 else 0,
        'cv_within': cv_expr.mean() if 'cv_expr' in locals() and cv_expr.size > 0 else 0,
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
if len(categories) > 1:
    # Filter out categories with only one sample
    valid_categories = []
    anova_data = []
    for cat in categories:
        cat_data = stats_df[stats_df['category'] == cat]['expression_norm']
        if len(cat_data) > 1:
            valid_categories.append(cat)
            anova_data.append(cat_data.values)
    
    if len(anova_data) > 1:
        f_stat, p_value = f_oneway(*anova_data)
    else:
        f_stat, p_value = np.nan, np.nan
else:
    f_stat, p_value = np.nan, np.nan

# 4. Save statistical results
print("💾 Saving statistical results...")
stats_df.to_csv('results/stats/attractor_statistics.csv', index=False)
dist_df.to_csv('results/stats/pairwise_distances.csv', index=True)

# 5. Create visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Panel 1: Expression norm by category
if len(categories) > 0:
    sns.boxplot(data=stats_df, x='category', y='expression_norm', ax=axes[0,0])
    axes[0,0].set_title('Expression Norm by Category')
    axes[0,0].set_xticklabels(axes[0,0].get_xticklabels(), rotation=45)
else:
    axes[0,0].text(0.5, 0.5, 'No categories available', ha='center', va='center')
    axes[0,0].set_title('No Category Data')

# Panel 2: Within vs between variance
if 'var_within' in stats_df.columns and not stats_df['var_within'].isna().all():
    axes[0,1].scatter(stats_df['var_within'], stats_df['expression_norm'])
    axes[0,1].set_xlabel('Within-Type Variance')
    axes[0,1].set_ylabel('Expression Norm')
    axes[0,1].set_title('Variance vs Expression Level')
else:
    axes[0,1].text(0.5, 0.5, 'No variance data', ha='center', va='center')
    axes[0,1].set_title('No Variance Data')

# Panel 3: Pairwise distance heatmap
im = axes[0,2].imshow(pairwise_dist, cmap='viridis')
plt.colorbar(im, ax=axes[0,2])
axes[0,2].set_title('Pairwise Distances')
axes[0,2].set_xticks(range(len(neuron_types)))
axes[0,2].set_yticks(range(len(neuron_types)))
axes[0,2].set_xticklabels([])
axes[0,2].set_yticklabels([])

# Panel 4: Hierarchical clustering
linkage = hierarchy.linkage(pairwise_dist, method='average')
dendro = hierarchy.dendrogram(linkage, labels=neuron_types, ax=axes[1,0], 
                              orientation='left', leaf_font_size=8)
axes[1,0].set_title('Hierarchical Clustering')

# Panel 5: Robustness distribution
if 'robustness_score' in stats_df.columns:
    sns.histplot(stats_df['robustness_score'], bins=10, ax=axes[1,1])
    axes[1,1].set_xlabel('Robustness Score')
    axes[1,1].set_ylabel('Count')
    axes[1,1].set_title('Robustness Distribution')
else:
    axes[1,1].text(0.5, 0.5, 'No robustness data', ha='center', va='center')
    axes[1,1].set_title('No Robustness Data')

# Panel 6: Cell count vs expression
if 'n_cells' in stats_df.columns:
    axes[1,2].scatter(stats_df['n_cells'], stats_df['expression_norm'])
    axes[1,2].set_xlabel('Number of Cells')
    axes[1,2].set_ylabel('Expression Norm')
    axes[1,2].set_title('Population Size vs Expression Level')
else:
    axes[1,2].text(0.5, 0.5, 'No cell count data', ha='center', va='center')
    axes[1,2].set_title('No Cell Count Data')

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
Categories found: {len(categories)}
Mean expression norm: {stats_df['expression_norm'].mean():.3f} ± {stats_df['expression_norm'].std():.3f}
Mean robustness score: {stats_df['robustness_score'].mean():.3f} ± {stats_df['robustness_score'].std():.3f}
ANOVA F-statistic: {f_stat:.3f if not np.isnan(f_stat) else 'N/A'}
ANOVA p-value: {p_value:.3f if not np.isnan(p_value) else 'N/A'}

Category Statistics:
"""

for cat in categories:
    cat_stats = stats_df[stats_df['category'] == cat]
    if len(cat_stats) > 0:
        summary += f"\n{cat}:"
        summary += f"  N={len(cat_stats)}"
        summary += f"  Mean norm={cat_stats['expression_norm'].mean():.3f}"
        if 'robustness_score' in cat_stats.columns:
            summary += f"  Mean robustness={cat_stats['robustness_score'].mean():.3f}"

with open('results/stats/statistical_summary.txt', 'w') as f:
    f.write(summary)

print(summary)
