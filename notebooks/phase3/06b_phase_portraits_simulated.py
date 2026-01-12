#!/usr/bin/env python
"""
PHASE PORTRAITS WITH SIMULATED ATTRACTORS
"""
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

print("="*60)
print("PHASE PORTRAITS WITH SIMULATED ATTRACTORS")
print("="*60)

# Load simulated attractors
print("Loading simulated attractors...")
with open('results/grn/attractors_simulated.pkl', 'rb') as f:
    attractors = pickle.load(f)

if len(attractors) == 0:
    print("❌ No attractors found. Run pragmatic_attractors.py first.")
    exit()

print(f"Loaded {len(attractors)} attractors")

# Prepare data
fp_matrix = np.array([r['fixed_point'] for r in attractors.values()])
type_names = list(attractors.keys())

# Load GRN for dynamics
with open('results/grn/20gene_grn_complete.pkl', 'rb') as f:
    grn_data = pickle.load(f)

adjacency = grn_data['adjacency_matrix']

# Simple linear dynamics for flow field
def linear_dynamics(x, adj_matrix=adjacency, alpha=1.0, beta=0.3):
    return alpha * (adj_matrix @ x) - beta * x

# PCA
pca = PCA(n_components=2, random_state=42)
fp_pca = pca.fit_transform(fp_matrix)

# ============================================================================
# FIGURE 1b: FLOW FIELD
# ============================================================================
print("\n" + "="*60)
print("CREATING FIGURE 1b: Flow Field")
print("="*60)

# Define grid
x_min, x_max = fp_pca[:, 0].min(), fp_pca[:, 0].max()
y_min, y_max = fp_pca[:, 1].min(), fp_pca[:, 1].max()

margin = 0.3
x_min -= margin * (x_max - x_min)
x_max += margin * (x_max - x_min)
y_min -= margin * (y_max - y_min)
y_max += margin * (y_max - y_min)

# Create grid
grid_size = 12
xx, yy = np.meshgrid(np.linspace(x_min, x_max, grid_size),
                     np.linspace(y_min, y_max, grid_size))

# Function to get dynamics in PCA space
def get_pca_dynamics(point_2d):
    point_full = pca.inverse_transform(point_2d.reshape(1, -1))[0]
    dynamics_full = linear_dynamics(point_full)
    dynamics_2d = pca.transform(dynamics_full.reshape(1, -1))[0]
    return dynamics_2d

print("Computing flow vectors...")
U = np.zeros_like(xx)
V = np.zeros_like(yy)

for i in range(grid_size):
    for j in range(grid_size):
        point = np.array([xx[i, j], yy[i, j]])
        dynamics = get_pca_dynamics(point)
        U[i, j] = dynamics[0]
        V[i, j] = dynamics[1]

# Plot
plt.figure(figsize=(12, 10))

# Flow vectors
plt.quiver(xx, yy, U, V, 
           color='gray', alpha=0.5, 
           scale=30, width=0.003,
           headwidth=3, headlength=4)

# Attractors with colors
colors = []
for ntype in type_names:
    if any(motor in ntype.lower() for motor in ['motor', 'DA', 'DB', 'VA', 'VB', 'VC']):
        colors.append('red')
    elif any(sensory in ntype.lower() for sensory in ['sensory', 'ALM', 'PLM', 'AVM', 'PVM']):
        colors.append('blue')
    elif any(inter in ntype.lower() for inter in ['interneuron', 'AVA', 'AVE', 'AVD']):
        colors.append('green')
    else:
        colors.append('purple')

for i, (fp_2d, color) in enumerate(zip(fp_pca, colors)):
    plt.scatter(fp_2d[0], fp_2d[1], c=color, s=350,
               marker='*', edgecolor='white', linewidth=2,
               zorder=10)

# Example trajectories
print("Plotting trajectories...")
n_trajectories = 6
for traj_idx in range(n_trajectories):
    # Random start
    start_2d = np.array([np.random.uniform(x_min, x_max),
                         np.random.uniform(y_min, y_max)])
    
    # Simulate
    trajectory = [start_2d]
    for step in range(30):
        current = trajectory[-1]
        dynamics = get_pca_dynamics(current)
        next_point = current + dynamics * 0.1
        trajectory.append(next_point)
    
    trajectory = np.array(trajectory)
    color = plt.cm.rainbow(traj_idx / n_trajectories)
    plt.plot(trajectory[:, 0], trajectory[:, 1], 
             color=color, alpha=0.7, linewidth=1.5)
    plt.scatter(trajectory[0, 0], trajectory[0, 1], 
                c=color, s=60, marker='o', zorder=5, alpha=0.7)
    plt.scatter(trajectory[-1, 0], trajectory[-1, 1],
                c=color, s=60, marker='s', zorder=5, alpha=0.7)

plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('GRN Flow Field with Attractors', fontsize=14)
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.grid(True, alpha=0.3)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='red', edgecolor='black', label='Motor'),
    Patch(facecolor='blue', edgecolor='black', label='Sensory'),
    Patch(facecolor='green', edgecolor='black', label='Interneuron'),
    Patch(facecolor='gray', linewidth=2, label='Trajectories')
]
plt.legend(handles=legend_elements, loc='upper right', fontsize=10)

plt.tight_layout()
plt.savefig('figures/phase3/Figure1b_flow_field_simulated.png', dpi=300, bbox_inches='tight')
print("✅ Saved: figures/phase3/Figure1b_flow_field_simulated.png")
plt.show()

# ============================================================================
# FIGURE 1c: SIMPLIFIED BASINS
# ============================================================================
print("\n" + "="*60)
print("CREATING FIGURE 1c: Simplified Basin Map")
print("="*60)

print("Creating Voronoi-like basins (approximate)...")
# Simple approach: assign each point to nearest attractor
fine_grid = 40
xx_fine, yy_fine = np.meshgrid(np.linspace(x_min, x_max, fine_grid),
                               np.linspace(y_min, y_max, fine_grid))

basin_grid = np.zeros((fine_grid, fine_grid), dtype=int)

for i in range(fine_grid):
    for j in range(fine_grid):
        point = np.array([xx_fine[i, j], yy_fine[i, j]])
        # Find closest attractor
        distances = [np.linalg.norm(point - fp) for fp in fp_pca]
        basin_grid[i, j] = np.argmin(distances)

# Plot
plt.figure(figsize=(12, 10))

# Colormap
n_basins = len(fp_pca)
cmap = plt.cm.tab20c(np.linspace(0, 1, n_basins))

# Plot basins
for basin_id in range(n_basins):
    mask = basin_grid == basin_id
    if mask.sum() > 0:
        plt.contourf(xx_fine, yy_fine, mask.astype(float), 
                     levels=[0.5, 1.5], 
                     colors=[cmap[basin_id]], alpha=0.2)

# Attractors
for i, (fp, ntype) in enumerate(zip(fp_pca, type_names)):
    plt.scatter(fp[0], fp[1], 
                c=[cmap[i]], marker='*', s=400,
                edgecolor='black', linewidth=2,
                zorder=10)
    
    # Label major ones
    if i < 6:
        plt.annotate(ntype.split('_')[0] if '_' in ntype else ntype[:6],
                    (fp[0], fp[1]),
                    xytext=(8, 8), textcoords='offset points',
                    fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.9))

plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Approximate Basins of Attraction', fontsize=14)
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/phase3/Figure1c_basins_simulated.png', dpi=300, bbox_inches='tight')
print("✅ Saved: figures/phase3/Figure1c_basins_simulated.png")
plt.show()

# Save basin data
basin_data = {
    'grid': basin_grid,
    'xx': xx_fine,
    'yy': yy_fine,
    'attractors': fp_pca,
    'attractor_names': type_names
}
np.save('results/grn/basin_data_simulated.npy', basin_data)

print("\n" + "="*60)
print("PHASE PORTRAITS COMPLETE")
print("="*60)
print(f"\n✅ ALL FIGURES CREATED:")
print(f"1. Figure 1a: figures/phase3/Figure1a_simulated_attractors.png")
print(f"2. Figure 1b: figures/phase3/Figure1b_flow_field_simulated.png")
print(f"3. Figure 1c: figures/phase3/Figure1c_basins_simulated.png")
print(f"\n📊 Data saved: results/grn/basin_data_simulated.npy")
