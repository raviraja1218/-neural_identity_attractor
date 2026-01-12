#!/usr/bin/env python
# coding: utf-8

# # PHASE 3.1: GRN Construction with Working Gene Set
# ## Using actual dataset genes (no name mapping issues)

# In[ ]:


import pandas as pd
import numpy as np
import yaml
import scanpy as sc

# Load configuration
with open('config/grn_config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Load working gene list
with open(config['grn']['gene_file'], 'r') as f:
    working_genes = [g.strip() for g in f.readlines()]

print(f"Loaded {len(working_genes)} working genes")
print("First 10 genes:", working_genes[:10])


# In[ ]:


# Load dataset to verify genes exist
adata = sc.read_h5ad(config['grn']['expression_file'])
print(f"Dataset shape: {adata.shape}")

# Verify all working genes are in dataset
missing_genes = [g for g in working_genes if g not in adata.var_names]
print(f"Missing genes: {len(missing_genes)}")
if len(missing_genes) > 0:
    print("First 5 missing:", missing_genes[:5])
else:
    print("✅ All working genes exist in dataset!")


# In[ ]:


# Create adjacency matrix
n_genes = len(working_genes)
adjacency = pd.DataFrame(
    np.zeros((n_genes, n_genes)),
    index=working_genes,
    columns=working_genes
)

print(f"Created {n_genes}x{n_genes} adjacency matrix")


# ## Create Simulated GRN for Testing
# 
# Since we don't have curated interactions for these genes, we'll create a simulated GRN for Phase 3 testing.

# In[ ]:


# Create a simulated GRN for testing
np.random.seed(42)

# Create hub genes (like terminal selectors)
n_hubs = 10
hub_genes = working_genes[:n_hubs]

# Create regulatory network:
# 1. Hubs regulate each other
# 2. Hubs regulate non-hubs
# 3. Some auto-regulation

print("Creating simulated GRN...")

# Hub-hub interactions
for i, hub1 in enumerate(hub_genes):
    for hub2 in hub_genes:
        if hub1 != hub2 and np.random.random() < 0.3:
            # Random activation/repression
            weight = np.random.choice([0.8, -0.8])
            adjacency.loc[hub1, hub2] = weight
            print(f"  Hub interaction: {hub1} -> {hub2}: {weight}")

# Hub regulates non-hubs
non_hubs = working_genes[n_hubs:]
for hub in hub_genes:
    for non_hub in non_hubs[:30]:  # Each hub regulates 30 non-hubs
        if np.random.random() < 0.7:
            weight = np.random.choice([0.6, -0.6])
            adjacency.loc[hub, non_hub] = weight

# Auto-regulation for hubs
for hub in hub_genes:
    adjacency.loc[hub, hub] = 0.5  # Self-activation

print(f"Created {int((adjacency != 0).sum().sum())} interactions")


# In[ ]:


# Save the adjacency matrix
adjacency.to_csv('results/grn/adjacency_matrix_simulated.csv')

# Create interaction database
interactions = []
for regulator in working_genes:
    for target in working_genes:
        weight = adjacency.loc[regulator, target]
        if weight != 0:
            interaction_type = 'activation' if weight > 0 else 'repression'
            interactions.append({
                'regulator': regulator,
                'target': target,
                'interaction_type': interaction_type,
                'weight': abs(weight),
                'source': 'simulated_for_testing'
            })

pd.DataFrame(interactions).to_csv('results/grn/interactions_simulated.csv', index=False)

print("✅ Saved simulated GRN for Phase 3 testing")
print(f"- Adjacency matrix: results/grn/adjacency_matrix_simulated.csv")
print(f"- Interactions: results/grn/interactions_simulated.csv")


# In[ ]:


# Quick visualization
import matplotlib.pyplot as plt
import networkx as nx

# Create graph from first 20 genes
G = nx.DiGraph()
sample_genes = working_genes[:20]

for regulator in sample_genes:
    for target in sample_genes:
        weight = adjacency.loc[regulator, target]
        if weight != 0:
            G.add_edge(regulator, target, weight=weight)

plt.figure(figsize=(10, 8))
pos = nx.spring_layout(G, seed=42)

# Color hubs differently
node_colors = ['red' if gene in hub_genes else 'lightblue' for gene in G.nodes()]

nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=300)
nx.draw_networkx_labels(G, pos, font_size=8)
nx.draw_networkx_edges(G, pos, edge_color=['green' if G[u][v]['weight'] > 0 else 'red' 
                                           for u, v in G.edges()], 
                       width=1, alpha=0.7)

plt.title("Simulated GRN for Testing (First 20 genes)", fontsize=12)
plt.axis('off')
plt.tight_layout()
plt.savefig('figures/phase3/simulated_grn.png', dpi=150, bbox_inches='tight')
plt.show()

print("✅ Phase 3.1 with working genes complete!")

