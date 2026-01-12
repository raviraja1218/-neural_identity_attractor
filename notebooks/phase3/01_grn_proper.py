#!/usr/bin/env python
# coding: utf-8

# # PHASE 3.1: GRN Construction with Proper C. elegans Genes
# ## Using actual gene mapping from dataset

# In[ ]:


import pandas as pd
import numpy as np
import yaml
import scanpy as sc
import matplotlib.pyplot as plt

# Load configuration
with open('config/grn_config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Load proper gene list
with open(config['grn']['gene_file'], 'r') as f:
    gene_ids = [g.strip() for g in f.readlines()]

# Load gene mapping
gene_mapping = pd.read_csv('processed/identity_genes_proper_mapping.csv')

print(f"Loaded {len(gene_ids)} genes for GRN analysis")
print(f"First 10 gene IDs: {gene_ids[:10]}")
print("\nFirst 10 genes with names:")
for i in range(min(10, len(gene_mapping))):
    row = gene_mapping.iloc[i]
    print(f"  {row['gene_id']} -> {row['gene_name']}")


# In[ ]:


# Load dataset to verify
adata = sc.read_h5ad(config['grn']['expression_file'])
print(f"Dataset shape: {adata.shape}")

# Verify all genes exist
missing = [g for g in gene_ids if g not in adata.var_names]
print(f"Missing genes: {len(missing)}")
if len(missing) == 0:
    print("✅ All genes exist in dataset!")
else:
    print(f"Missing: {missing[:5]}")


# In[ ]:


# Create adjacency matrix
n_genes = len(gene_ids)
adjacency = pd.DataFrame(
    np.zeros((n_genes, n_genes)),
    index=gene_ids,
    columns=gene_ids
)

print(f"Created {n_genes}x{n_genes} adjacency matrix")

# Add mapping information
gene_names = {row['gene_id']: row['gene_name'] for _, row in gene_mapping.iterrows()}
adjacency.index.name = 'gene_id'
adjacency.columns.name = 'gene_id'


# ## Create Initial GRN Based on Gene Function
# 
# We'll create a biologically plausible GRN based on gene categories.

# In[ ]:


# Categorize genes
def categorize_gene(gene_name):
    """Categorize gene based on its name"""
    if pd.isna(gene_name):
        return 'unknown'
    
    gene_name = str(gene_name).lower()
    
    # Terminal selectors
    if gene_name in ['che-1', 'mec-3', 'unc-86', 'unc-30', 'ttx-3', 'lim-4', 'cog-1']:
        return 'terminal_selector'
    
    # Neuropeptides
    if gene_name.startswith('flp-') or gene_name.startswith('nlp-') or gene_name.startswith('pdf-'):
        return 'neuropeptide'
    
    # Receptors
    if gene_name.startswith(('acr-', 'glr-', 'npr-', 'ser-', 'tyra-', 'mod-')):
        return 'receptor'
    
    # Synaptic
    if gene_name.startswith(('syd-', 'nlg-', 'nrx-', 'unc-1', 'snt-', 'snb-', 'sng-')):
        return 'synaptic'
    
    # Housekeeping
    if gene_name.startswith(('act-', 'rpl-', 'rps-', 'tba-', 'tbb-', 'tub-', 'gpd-')):
        return 'housekeeping'
    
    return 'other'

# Add categories to mapping
gene_mapping['category'] = gene_mapping['gene_name'].apply(categorize_gene)
category_counts = gene_mapping['category'].value_counts()
print("Gene categories:")
for category, count in category_counts.items():
    print(f"  {category}: {count} genes")

# Save updated mapping
gene_mapping.to_csv('processed/identity_genes_with_categories.csv', index=False)


# ## Create Biologically Plausible GRN Structure

# In[ ]:


# Create category-based GRN
np.random.seed(42)

# Get genes by category
terminal_selectors = gene_mapping[gene_mapping['category'] == 'terminal_selector']['gene_id'].tolist()
neuropeptides = gene_mapping[gene_mapping['category'] == 'neuropeptide']['gene_id'].tolist()
receptors = gene_mapping[gene_mapping['category'] == 'receptor']['gene_id'].tolist()

print(f"Creating GRN with:")
print(f"  - {len(terminal_selectors)} terminal selectors")
print(f"  - {len(neuropeptides)} neuropeptides")
print(f"  - {len(receptors)} receptors")

# Rule 1: Terminal selectors regulate everything
for ts in terminal_selectors:
    # Self-activation
    adjacency.loc[ts, ts] = 0.5
    
    # Regulate neuropeptides
    for np_gene in neuropeptides:
        if np.random.random() < 0.4:  # 40% chance
            adjacency.loc[ts, np_gene] = 0.7  # Strong activation
    
    # Regulate receptors
    for rec in receptors:
        if np.random.random() < 0.3:  # 30% chance
            adjacency.loc[ts, rec] = 0.6  # Moderate activation

# Rule 2: Neuropeptides regulate receptors
for np_gene in neuropeptides:
    for rec in receptors:
        if np.random.random() < 0.2:  # 20% chance
            adjacency.loc[np_gene, rec] = 0.5  # Moderate regulation

# Rule 3: Some cross-regulation between terminal selectors
for i, ts1 in enumerate(terminal_selectors):
    for ts2 in terminal_selectors[i+1:]:
        if np.random.random() < 0.3:
            # Random activation or repression
            weight = np.random.choice([0.4, -0.4])
            adjacency.loc[ts1, ts2] = weight
            adjacency.loc[ts2, ts1] = weight  # Symmetric

total_interactions = (adjacency != 0).sum().sum()
print(f"\nCreated GRN with {int(total_interactions)} interactions")


# In[ ]:


# Save the adjacency matrix
adjacency.to_csv('results/grn/adjacency_matrix_bioplausible.csv')

# Create interaction database with names
interactions = []
for regulator in gene_ids:
    for target in gene_ids:
        weight = adjacency.loc[regulator, target]
        if weight != 0:
            reg_name = gene_names.get(regulator, regulator)
            target_name = gene_names.get(target, target)
            interaction_type = 'activation' if weight > 0 else 'repression'
            
            interactions.append({
                'regulator_id': regulator,
                'regulator_name': reg_name,
                'target_id': target,
                'target_name': target_name,
                'interaction_type': interaction_type,
                'weight': abs(weight),
                'source': 'biologically_plausible_model'
            })

pd.DataFrame(interactions).to_csv('results/grn/interactions_bioplausible.csv', index=False)

print("✅ Saved biologically plausible GRN")
print(f"- Adjacency matrix: results/grn/adjacency_matrix_bioplausible.csv")
print(f"- Interactions: results/grn/interactions_bioplausible.csv")


# In[ ]:


# Visualization
import networkx as nx

# Create graph for visualization (first 30 genes)
G = nx.DiGraph()
viz_genes = gene_ids[:30]

for regulator in viz_genes:
    for target in viz_genes:
        weight = adjacency.loc[regulator, target]
        if weight != 0:
            G.add_edge(regulator, target, weight=weight)

plt.figure(figsize=(12, 10))
pos = nx.spring_layout(G, seed=42, k=0.8)

# Color nodes by category
node_colors = []
node_labels = {}
for node in G.nodes():
    gene_name = gene_names.get(node, node)
    category = categorize_gene(gene_name)
    
    # Color mapping
    if category == 'terminal_selector':
        color = 'red'
    elif category == 'neuropeptide':
        color = 'blue'
    elif category == 'receptor':
        color = 'green'
    elif category == 'synaptic':
        color = 'orange'
    elif category == 'housekeeping':
        color = 'gray'
    else:
        color = 'lightblue'
    
    node_colors.append(color)
    node_labels[node] = gene_name if gene_name != node else node[-5:]  # Show last 5 chars if no name

# Draw
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=400, alpha=0.8)
nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=8)

# Color edges by sign
positive_edges = [(u, v) for (u, v, d) in G.edges(data=True) if d['weight'] > 0]
negative_edges = [(u, v) for (u, v, d) in G.edges(data=True) if d['weight'] < 0]

nx.draw_networkx_edges(G, pos, edgelist=positive_edges, 
                       edge_color='green', width=1.5, alpha=0.7,
                       connectionstyle="arc3,rad=0.1")
nx.draw_networkx_edges(G, pos, edgelist=negative_edges,
                       edge_color='red', width=1.5, alpha=0.7,
                       connectionstyle="arc3,rad=-0.1")

plt.title("Biologically Plausible C. elegans GRN (First 30 genes)", fontsize=14)
plt.axis('off')
plt.tight_layout()
plt.savefig('figures/phase3/grn_bioplausible.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Phase 3.1 with proper genes complete!")

