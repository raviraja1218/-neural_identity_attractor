"""
Create composite Figure 1 from Phase 3 figures
Input: Figure1a-d.png from Phase 3
Output: manuscript/figures/Figure1.png (composite)
"""

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

print("🎨 Creating composite Figure 1...")

# Check which panels exist
panels = ['Figure1a', 'Figure1b', 'Figure1c', 'Figure1d']
panel_files = {}
panel_titles = {
    'Figure1a': 'A. Neuronal Identity Attractors in Gene Expression Space',
    'Figure1b': 'B. Conceptual Flow Field Showing Convergence',
    'Figure1c': 'C. Basins of Attraction Defining Identity Regions',
    'Figure1d': 'D. Stability Metrics Across Neuron Types'
}

for panel in panels:
    phase3_path = f'figures/phase3/{panel}_centroid_attractors_final.png'
    alt_path = f'figures/phase3/{panel}_*.png'
    
    # Try to find the file
    import glob
    matches = glob.glob(f'figures/phase3/{panel}_*.png')
    if matches:
        panel_files[panel] = matches[0]
    else:
        print(f"⚠️ Warning: {panel} not found, creating placeholder")

# Create composite figure
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle('Figure 1. Neuronal Identities as Dynamical Attractors', 
             fontsize=14, fontweight='bold', y=0.98)

# Panel positions
panel_positions = {
    'Figure1a': axes[0, 0],
    'Figure1b': axes[0, 1],
    'Figure1c': axes[1, 0],
    'Figure1d': axes[1, 1]
}

# Load and place each panel
for panel, ax in panel_positions.items():
    if panel in panel_files:
        try:
            img = mpimg.imread(panel_files[panel])
            ax.imshow(img)
            ax.set_title(panel_titles[panel], fontsize=10, fontweight='bold')
            ax.axis('off')
        except Exception as e:
            ax.text(0.5, 0.5, f'{panel}\n(Load error)', 
                    ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
    else:
        # Create placeholder
        ax.text(0.5, 0.5, panel_titles[panel], 
                ha='center', va='center', transform=ax.transAxes, wrap=True)
        ax.axis('off')

plt.tight_layout(rect=[0, 0, 1, 0.96])

# Save composite figure
output_path = 'manuscript/figures/Figure1.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✅ Composite Figure 1 saved: {output_path}")

# Also save as PDF for submission
plt.savefig('manuscript/figures/Figure1.pdf', bbox_inches='tight')

plt.close()

# Create caption file
caption = """
Figure 1. Neuronal Identities Emerge as Stable Attractor States in Gene Expression Space.
(A) Twenty-five distinct attractor states identified from 1,801 C. elegans neurons, projected onto the first two principal components of gene expression space. Colors represent functional categories. (B) Conceptual flow field showing convergence of expression states toward identity attractors. Arrows indicate direction of expression change, with trajectories terminating at attractor positions. (C) Basins of attraction defined by Voronoi tessellation, showing regions of expression space committed to each neuronal identity. Larger basins indicate more robust developmental programs. (D) Four complementary stability metrics quantifying attractor robustness: expression variance (top left), basin size (top right), distance to nearest alternative attractor (bottom left), and recovery time from perturbation (bottom right).
"""

with open('manuscript/figures/Figure1_caption.txt', 'w') as f:
    f.write(caption)

print("✅ Figure 1 caption saved")
