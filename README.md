# Morphology-Focused Adversarial Defense in Histopathology

A comprehensive investigation of spurious feature learning and adversarial robustness in deep learning models for cancer histopathology classification.

## Overview

This project demonstrates that standard CNNs trained on histopathology images (PatchCamelyon dataset) learn to exploit **spurious correlations** like stain artifacts and tissue boundaries rather than true morphological features. We develop methods to:

1. **Detect implicit backdoors** through Grad-CAM clustering
2. **Generate adversarial trigger patches** that expose color-based vulnerabilities
3. **Train robust models** that focus on morphology over artifacts
4. **Evaluate robustness** across multiple dimensions

## Key Findings

### Baseline Model Vulnerabilities

- **65.3% flip rate**: A learned 12×12 trigger patch flips normal tissue predictions to tumor
- **Stain-driven predictions**: Model relies on color palettes rather than cellular morphology
- **Multiple spurious clusters**: Grad-CAM analysis reveals 5/6 clusters focus on non-diagnostic cues

### Robust Model Improvements

- **Maintained performance**: AUC ~0.93 on clean data
- **Grayscale resilience**: Only 0.6% AUC drop when color removed (vs baseline degradation)
- **Shifted attention**: 3/6 clusters now focus on true pathological features
- **Residual vulnerabilities**: 69.8% flip rate shows structured adversarial patches still succeed

## Repository Structure
```
├── pcam_baseline.py           # Train baseline CNN + initial Grad-CAM analysis
├── pcam_robust.py             # Train robust model with augmentations
├── pcam_cluster_gradcam.py    # Cluster Grad-CAM heatmaps to find spurious patterns
├── pcam_filter_search.py      # Learn universal adversarial trigger patches (both models)
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Installation
```bash
# Create environment
conda create -n pcam-morphology python=3.9
conda activate pcam-morphology

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Step 1: Train Baseline Model
```bash
python pcam_baseline.py
```

**Outputs:**
- `pcam_baseline_model.keras` - Trained baseline model
- `gradcam_outputs/` - Initial Grad-CAM visualizations
- Performance metrics on RGB vs grayscale test sets

**Key Results:**
- Tests model on both RGB and grayscale images to measure color dependence
- Generates initial Grad-CAM heatmaps for visual inspection

### Step 2: Adversarial Trigger Search (Baseline Model)
```bash
python pcam_filter_search.py
```

**Outputs:**
- `trigger_search_outputs/trigger_patch_tumor.png` - Learned 12×12 adversarial patch (baseline)
- `trigger_search_outputs/example_patched.png` - Example patched image (baseline)
- `trigger_search_outputs_robust/trigger_patch_tumor.png` - Adversarial patch (robust)
- `trigger_search_outputs_robust/example_patched.png` - Example patched image (robust)

**Key Results:**
- Baseline model: 18.4% → 72.3% tumor probability, **65.3% flip rate**
- Robust model: 28.6% → 81.8% tumor probability, **69.8% flip rate**
- Automatically generates triggers for both baseline and robust models

### Step 3: Train Robust Model
```bash
python pcam_robust.py
```

**Augmentation Strategy:**
- Color jitter (brightness, contrast, saturation, hue)
- 30% grayscale conversion
- Spatial transformations (flips, rotations)
- Counterfactual trigger-patch augmentation using learned trigger

**Outputs:**
- `pcam_robust_model.keras` - Robust model

**Key Results:**
- RGB Test AUC: 0.928
- Grayscale Test AUC: 0.923 (only 0.5% drop vs baseline)

### Step 4: Cluster Analysis (Both Models)
```bash
python pcam_cluster_gradcam.py
```

**Note:** Edit the script to switch between baseline and robust model analysis by changing:
```python
model = tf.keras.models.load_model("pcam_baseline_model.keras")  # or "pcam_robust_model.keras"
```

**Outputs:**
- `clusters/` - Grad-CAM overlays organized by cluster (baseline)
- `clusters_robust/` - Grad-CAM overlays organized by cluster (robust)
- `pcam_step2_clusters.npz` - Cluster assignments and metadata

**Baseline Clusters:**
- **Cluster 0**: Morphology-driven (correct behavior)
- **Cluster 1**: Tissue boundaries and edges (spurious)
- **Cluster 2**: Stain artifacts and fibrous tissue (spurious)
- **Cluster 3**: Dense irregular nuclei (correct)
- **Cluster 4**: "Natural poisoning" - signals from noise (spurious)
- **Cluster 5**: Hybrid stain/morphology patterns (spurious)

**Robust Clusters:**
- **Cluster 0**: Tissue borders and empty space (residual spurious)
- **Cluster 1**: Dense malignant nuclei (correct)
- **Cluster 2**: Mixed nuclei and stain patterns (partially corrected)
- **Cluster 3**: Large-scale tissue structures (safer heuristic)
- **Cluster 4**: Normal tissue, low confidence (correct)
- **Cluster 5**: Dense malignant nuclei, high confidence (correct)

## Complete Workflow
```bash
# 1. Train baseline model
python pcam_baseline.py

# 2. Generate adversarial triggers (automatically runs for both models)
python pcam_filter_search.py

# 3. Train robust model using the baseline trigger
python pcam_robust.py

# 4. Analyze baseline model clusters
# (Edit pcam_cluster_gradcam.py to use pcam_baseline_model.keras)
python pcam_cluster_gradcam.py

# 5. Analyze robust model clusters
# (Edit pcam_cluster_gradcam.py to use pcam_robust_model.keras)
python pcam_cluster_gradcam.py
```

## Methodology

### Grad-CAM Clustering

1. Generate Grad-CAM heatmaps for 5,000 test images
2. Flatten heatmaps into vectors
3. Apply PCA (20 components) + K-Means (6 clusters)
4. Visualize representative examples per cluster
5. Manually analyze cluster semantics

### Adversarial Patch Optimization

Optimize a universal 12×12 patch δ to maximize tumor probability on normal tissue:
```
maximize: mean(model(normal_images + δ))
subject to: L2(δ - 0.5) and TotalVariation(δ) regularization
```

The script automatically:
- Loads 2,000 normal test images
- Optimizes trigger patches for both baseline and robust models
- Evaluates flip rates and saves visualizations

### Robustness Training

Multi-pronged augmentation:
- **Color domain**: Random brightness/contrast/saturation/hue + grayscale
- **Spatial domain**: Flips and 90° rotations
- **Adversarial**: Counterfactual trigger patches during training

## Technical Details

- **Dataset**: PatchCamelyon (PCam) - 96×96×3 histopathology patches
- **Architecture**: Simple CNN (3 conv layers + global pooling)
- **Baseline Training**: 20K train samples, 5K validation, 5K test (subset mode available)
- **Robust Training**: Full dataset by default (configurable via N_TRAIN/N_VAL/N_TEST)
- **Trigger patch**: 12×12 pixels at position (4, 4)
- **Optimization**: 500 steps, LR=0.05, L2_λ=1e-3, TV_λ=1e-3

## Key Insights

### Baseline Model Failures

1. **Stain palette vulnerability**: Learned trigger resembles color mosaic, not biology
2. **Boundary bias**: Multiple clusters focus on tissue edges, not cells
3. **False confidence**: High predictions on empty space with artifacts

### Robust Model Behavior

1. **Morphology shift**: 3/6 clusters now focus on nuclei and cellular density
2. **Color invariance**: Maintains performance on grayscale images
3. **Residual backdoors**: Cluster 0 still shows edge/lumen focus
4. **Texture vulnerability**: New trigger patch is smoother, texture-like

### Clinical Implications

- Standard training creates **implicit backdoors** that could be exploited
- Robustness training **improves** but doesn't eliminate spurious correlations
- Need for **mechanistic interpretability** beyond accuracy metrics
- Importance of **diverse evaluation**: color removal, adversarial triggers, attribution clustering

## Future Work

- Test on full PCam dataset (262K train samples)
- Extend to other histopathology datasets (CAMELYON17, TCGA)
- Investigate feature disentanglement methods
- Develop automated spurious cluster detection
- Explore certified defenses against patch attacks

## Citation

If you use this code or methodology, please cite:
```bibtex
@project{morphology-adi-2024,
  title={Morphology-Focused Adversarial Defense in Histopathology},
  author={Rustom Dubash},
  year={2025},
  note={Capstone project on implicit backdoors and robust training}
}
```

## Acknowledgments

- PatchCamelyon dataset from Veeling et al. (2018)
- Grad-CAM implementation based on Selvaraju et al. (2017)
- Inspired by adversarial machine learning and interpretability research

---

**Contact**: rustommdubash@gmail.com