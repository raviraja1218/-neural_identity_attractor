"""
Create complete submission package for manuscript
"""

import os
import shutil
import json
from datetime import datetime

print("📦 Creating submission package...")

# Create submission directory
submission_dir = 'submission_package'
os.makedirs(submission_dir, exist_ok=True)

# Copy key files
files_to_copy = [
    # Manuscript
    ('manuscript/main_text.md', 'manuscript/main_text.md'),
    
    # Figures
    ('manuscript/figures/Figure1.png', 'figures/Figure1.png'),
    ('manuscript/figures/Figure1.pdf', 'figures/Figure1.pdf'),
    ('manuscript/figures/Figure2.png', 'figures/Figure2.png'), 
    ('manuscript/figures/Figure2.pdf', 'figures/Figure2.pdf'),
    ('manuscript/figures/Figure3.png', 'figures/Figure3.png'),
    ('manuscript/figures/Figure3.pdf', 'figures/Figure3.pdf'),
    
    # Figure captions
    ('manuscript/figures/Figure1_caption.txt', 'figures/Figure1_caption.txt'),
    ('manuscript/figures/Figure2_caption.txt', 'figures/Figure2_caption.txt'),
    ('manuscript/figures/Figure3_caption.txt', 'figures/Figure3_caption.txt'),
    
    # Tables
    ('manuscript/tables/Table1.csv', 'tables/Table1.csv'),
    ('manuscript/tables/Table1.tex', 'tables/Table1.tex'),
    ('manuscript/tables/Table2.csv', 'tables/Table2.csv'),
    ('manuscript/tables/Table2.tex', 'tables/Table2.tex'),
    
    # Supplementary figures
    ('manuscript/supplementary/figures/Extended_Data_Fig1.png', 'supplementary/Extended_Data_Fig1.png'),
    ('manuscript/supplementary/figures/Extended_Data_Fig2.png', 'supplementary/Extended_Data_Fig2.png'),
    ('manuscript/supplementary/figures/Extended_Data_Fig3.png', 'supplementary/Extended_Data_Fig3.png'),
    ('manuscript/supplementary/figures/Extended_Data_Fig4.png', 'supplementary/Extended_Data_Fig4.png'),
    ('manuscript/supplementary/figures/Extended_Data_Fig5.png', 'supplementary/Extended_Data_Fig5.png'),
    ('manuscript/supplementary/figures/Extended_Data_Fig6.png', 'supplementary/Extended_Data_Fig6.png'),
    
    # Key data files (symbolic or small samples)
    ('results/grn/20gene_grn_complete.pkl', 'data/20gene_grn_complete.pkl'),
    ('results/grn/centroid_attractors_final.pkl', 'data/centroid_attractors_final.pkl'),
    ('results/grn/adjacency_matrix_20gene.csv', 'data/adjacency_matrix_20gene.csv'),
    ('results/grn/validation_predictions.csv', 'data/validation_predictions.csv'),
    
    # Code samples
    ('notebooks/phase3/07_final_centroid_attractors.py', 'code/07_final_centroid_attractors.py'),
    ('notebooks/phase4/create_figure2.py', 'code/create_figure2.py'),
    ('notebooks/phase4/create_figure3.py', 'code/create_figure3.py'),
    
    # Documentation
    ('environment.yml', 'code/environment.yml'),
    ('requirements.txt', 'code/requirements.txt'),
    ('README.md', 'README.md')
]

print("📁 Copying files...")
copied_files = []
for src, dst in files_to_copy:
    dst_path = os.path.join(submission_dir, dst)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    
    try:
        if os.path.exists(src):
            shutil.copy2(src, dst_path)
            copied_files.append(dst)
            print(f"  ✓ {dst}")
        else:
            print(f"  ⚠️ Missing: {src}")
    except Exception as e:
        print(f"  ✗ Error copying {src}: {e}")

# Create manifest
manifest = {
    "submission_date": datetime.now().isoformat(),
    "project": "Neuronal Identity as Dynamical Attractor",
    "version": "1.0",
    "files_copied": copied_files,
    "total_files": len(copied_files),
    "package_size_mb": sum(os.path.getsize(os.path.join(submission_dir, f)) for f in copied_files if os.path.exists(os.path.join(submission_dir, f))) / (1024 * 1024),
    "note": "This package contains all necessary files for manuscript submission. Full datasets available upon request."
}

with open(os.path.join(submission_dir, 'MANIFEST.json'), 'w') as f:
    json.dump(manifest, f, indent=2)

# Create README
readme_content = f"""
Submission Package for "Neuronal Identity as a Dynamical Attractor in C. elegans Gene Expression Space"
=======================================================================================================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

CONTENTS:
---------
1. MANUSCRIPT:
   - main_text.md: Complete manuscript text in Markdown format
   
2. FIGURES (Main text):
   - Figure1.png/.pdf: Neuronal identity attractors (4 panels)
   - Figure2.png/.pdf: Gene expression validation (4 panels)  
   - Figure3.png/.pdf: Biological validation (4 panels)
   
3. SUPPLEMENTARY FIGURES:
   - Extended_Data_Fig1-6.png: Supplementary analyses
   
4. TABLES:
   - Table1.csv/.tex: Attractor properties
   - Table2.csv/.tex: Identity genes
   
5. DATA:
   - Key analysis outputs for verification
   
6. CODE:
   - Key analysis scripts for reproducibility
   
7. MANIFEST:
   - MANIFEST.json: Package contents and metadata

USAGE:
------
- For manuscript submission: Use main_text.md with Figures 1-3
- For review: Supplementary figures provide additional validation
- For reproducibility: Code and data allow verification of key results

CONTACT:
--------
For full datasets and complete code repository, please contact the authors.

This work is submitted for publication consideration.
"""

with open(os.path.join(submission_dir, 'README.txt'), 'w') as f:
    f.write(readme_content)

# Create zip archive
print("📦 Creating zip archive...")
import zipfile

zip_path = 'submission_package.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(submission_dir):
        for file in files:
            file_path = os.path.join(root, file)
            arcname = os.path.relpath(file_path, submission_dir)
            zipf.write(file_path, arcname)

print(f"✅ Submission package created:")
print(f"   Directory: {submission_dir}/")
print(f"   Zip file: {zip_path}")
print(f"   Total files: {len(copied_files)}")
print(f"   Manifest: {submission_dir}/MANIFEST.json")
print("\n🎉 READY FOR SUBMISSION!")
