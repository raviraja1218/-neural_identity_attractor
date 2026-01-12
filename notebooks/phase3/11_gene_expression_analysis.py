"""
Gene Expression Pattern Analysis
Creates: results/genes/gene_expression_profiles.csv
         figures/phase3/gene_expression_heatmap.png
         results/genes/gene_category_analysis.csv
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore
import os

# Set style
plt.style.use('default')
sns.set_style("whitegrid")
sns.set_palette("viridis")

# Load data
print("🧬 Loading gene expression data...")
with open('results/grn/centroid_attractors_final.pkl', 'rb') as f:
    attractors = pickle.load(f)

with open('results/grn/20gene_grn_complete.pkl', 'rb') as f:
    grn_data = pickle.load(f)

genes = grn_data['genes']
gene_categories = grn_data['gene_categories']
adj_matrix = grn_data['adjacency_matrix']

# Extract expression matrix (attractors × genes)
neuron_types = list(attractors.keys())
n_types = len(neuron_types)
n_genes = len(genes)

expr_matrix = np.zeros((n_types, n_genes))
for i, (nt, data) in enumerate(attractors.items()):
    expr_matrix[i, :] = data['fixed_point']

# 1. Create gene expression profiles dataframe
expr_df = pd.DataFrame(expr_matrix, index=neuron_types, columns=genes)
expr_df['neuron_type'] = neuron_types
expr_df['category'] = [attractors[nt].get('category', 'Unknown') for nt in neuron_types]

# Save full expression matrix
expr_df.to_csv('results/genes/gene_expression_profiles.csv', index=False)

# 2. Analyze by gene category
category_results = []
for gene, cat in zip(genes, gene_categories):
    gene_expr = expr_matrix[:, genes.index(gene)]
    category_results.append({
        'gene': gene,
        'category': cat,
        'mean_expression': gene_expr.mean(),
        'std_expression': gene_expr.std(),
        'max_expression': gene_expr.max(),
        'min_expression': gene_expr.min(),
        'expression_range': gene_expr.max() - gene_expr.min(),
        'specificity_index': gene_expr.std() / (gene_expr.mean() + 1e-10)
    })

category_df = pd.DataFrame(category_results)
category_df.to_csv('results/genes/gene_category_analysis.csv', index=False)

# 3. Create heatmap visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Panel A: Heatmap of gene expression (z-scored)
zscored_expr = zscore(expr_matrix, axis=0)
heatmap_data = pd.DataFrame(zscored_expr, index=neuron_types, columns=genes)

# Sort by neuron category
neuron_categories = expr_df['category'].values
sort_idx = np.argsort(neuron_categories)
sorted_heatmap = heatmap_data.iloc[sort_idx]

sns.heatmap(sorted_heatmap.T, cmap='RdBu_r', center=0, 
            ax=axes[0,0], cbar_kws={'label': 'Z-score'})
axes[0,0].set_title('A. Gene Expression Across Neuron Types (Z-scored)')
axes[0,0].set_xlabel('Neuron Type')
axes[0,0].set_ylabel('Gene')

# Add category color bar
unique_cats = sorted(set(neuron_categories))
cat_palette = sns.color_palette("Set2", len(unique_cats))
cat_to_color = {cat: color for cat, color in zip(unique_cats, cat_palette)}

for i, cat in enumerate(neuron_categories[sort_idx]):
    axes[0,0].add_patch(plt.Rectangle((i, -1), 1, 0.5, 
                       facecolor=cat_to_color[cat], edgecolor='black', lw=0.5))

# Panel B: Expression by gene category
cat_means = category_df.groupby('category')['mean_expression'].mean()
cat_stds = category_df.groupby('category')['std_expression'].mean()

bars = axes[0,1].bar(range(len(cat_means)), cat_means.values, 
                    yerr=cat_stds.values, capsize=5)
axes[0,1].set_xticks(range(len(cat_means)))
axes[0,1].set_xticklabels(cat_means.index, rotation=45)
axes[0,1].set_ylabel('Mean Expression')
axes[0,1].set_title('B. Expression by Gene Category')

# Color bars by category
for bar, cat in zip(bars, cat_means.index):
    bar.set_color(cat_to_color.get(cat, 'gray'))

# Panel C: Specificity index distribution
sns.boxplot(data=category_df, x='category', y='specificity_index', ax=axes[1,0])
axes[1,0].set_xticklabels(axes[1,0].get_xticklabels(), rotation=45)
axes[1,0].set_ylabel('Specificity Index (std/mean)')
axes[1,0].set_title('C. Gene Specificity by Category')

# Panel D: Top specific genes
top_n = 10
specific_genes = category_df.nlargest(top_n, 'specificity_index')
sns.barplot(data=specific_genes, x='specificity_index', y='gene', 
           hue='category', dodge=False, ax=axes[1,1])
axes[1,1].set_xlabel('Specificity Index')
axes[1,1].set_ylabel('Gene')
axes[1,1].set_title(f'D. Top {top_n} Most Specific Genes')
axes[1,1].legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.savefig('figures/phase3/gene_expression_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ Gene expression analysis complete!")
print(f"   - Saved: results/genes/gene_expression_profiles.csv")
print(f"   - Saved: results/genes/gene_category_analysis.csv")
print(f"   - Saved: figures/phase3/gene_expression_heatmap.png")

# Summary
summary = f"""
Gene Expression Analysis Summary:
=================================
Total genes analyzed: {n_genes}
Total neuron types: {n_types}

Gene Categories:
"""
for cat in category_df['category'].unique():
    cat_genes = category_df[category_df['category'] == cat]
    summary += f"\n{cat}: {len(cat_genes)} genes"
    summary += f"  Mean expression: {cat_genes['mean_expression'].mean():.3f}"
    summary += f"  Mean specificity: {cat_genes['specificity_index'].mean():.3f}"

# Top specific genes
summary += "\n\nTop 5 Most Specific Genes:"
for _, row in category_df.nlargest(5, 'specificity_index').iterrows():
    summary += f"\n  {row['gene']} ({row['category']}): specificity={row['specificity_index']:.3f}"

print(summary)
with open('results/genes/gene_analysis_summary.txt', 'w') as f:
    f.write(summary)
