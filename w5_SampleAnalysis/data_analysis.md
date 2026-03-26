# B Cell Dataset Analysis (H&E Breast Cancer Images)

## 1. Dataset Overview

| Property | Value |
|---|---|
| Total images | **4,987** PNG files |
| Cell type label | B Cells (single-class folder) |
| Tissue source | Breast cancer biopsy sections |
| Staining method | Haematoxylin & Eosin (H&E) |
| Sampled for analysis | 2,000 (random seed = 42) |

### Image Size Distribution

All images have **variable dimensions**, ranging approximately from **212×211 px to 305×300 px**.  
This variability arises because each image is cropped around an individual cell and its local tissue context — larger crops correspond to cells with more surrounding tissue captured.  
All images were resized to **100×100 px** for uniform analysis.

![Sample Grid — 25 Random B Cells](visualizations/01_sample_grid.png)

---

## 2. Pixel-Level Colour Analysis

### Channel Intensity Distributions (`02_pixel_histograms.png`)

H&E staining produces a characteristic colour signature:

- **Haematoxylin (blue/purple)** stains nuclei → elevated Blue and Green channels
- **Eosin (pink/red)** stains cytoplasm and extracellular matrix → elevated Red channel

| Channel | Mean Pixel Value (approx.) | Observation |
|---|---|---|
| Red | High | Eosin (cytoplasm/connective tissue) |
| Green | Medium | Mixed haematoxylin + eosin overlap |
| Blue | Medium-low | Haematoxylin (nuclei) |

![Pixel Intensity Histograms — RGB Channels](visualizations/02_pixel_histograms.png)

### Channel Correlations (`05_channel_correlation.png`)

- **R–G**: Very high positive correlation — both respond to background tissue brightness
- **R–B**: Moderate correlation — diverges depending on nucleus-vs-cytoplasm ratio
- **G–B**: Moderate correlation — driven by haematoxylin staining intensity

The Red–Green axis is the primary brightness axis; the Red–Blue axis encodes the relative staining balance (nuclear density vs. cytoplasmic content) and is the most biologically informative channel pair.

![RGB Channel Correlation Scatter Plots](visualizations/05_channel_correlation.png)

### Mean and Std Images (`03_mean_std_image.png`)

- The **mean image** shows a typical B cell morphology: a large round/oval nucleus occupying most of the cell body, with thin cytoplasm rim
- The **standard deviation image** is highest at the nucleus boundary and the periphery — these regions carry the most cell-to-cell morphological variation

![Mean Image and Standard Deviation Map](visualizations/03_mean_std_image.png)

![Per-Image Brightness and Channel Statistics](visualizations/04_per_image_stats.png)

---

## 3. PCA on Raw Pixels

> Input: 2000 images × 30,000 features (100×100×3 standardised pixels)

### Variance Explained (`06_pca_scree_raw.png`)

| PCs | Cumulative variance |
|---|---|
| 10 | ~20% |
| 50 | ~40% |
| ~400+ | 90% |

![PCA Scree Plot — Raw Pixels](visualizations/06_pca_scree_raw.png)

**Interpretation**: Raw-pixel PCA captures very little structure in early components. This is expected — pixel-space is high-dimensional and sensitive to translation, rotation, and lighting, all of which vary across crops.

### PC1 Scatter (`07_pca_scatter_raw.png`)

PC1 is primarily a **brightness axis**: cells with lighter (more eosin-pink) backgrounds sit at one extreme while darker (denser haematoxylin-stained) cells sit at the other. This is a technical artefact, not a morphological difference.

![PCA Scatter — PC1 vs PC2/PC3 (Raw Pixels)](visualizations/07_pca_scatter_raw.png)

### Eigencells (`08_pca_eigencells.png`)

The first eigenvectors capture:
- **PC1–PC3**: Global brightness gradient (stain intensity variation)
- **PC4–PC7**: Coarse shape / nucleus position
- **PC8–PC10**: Texture and fine nuclear detail

This confirms that raw PCA separates cells primarily by stain density and tissue background rather than biologically meaningful identity features.

![Eigencells — Top 10 PCA Eigenvectors](visualizations/08_pca_eigencells.png)

![Raw PCA PC1 Extremes](visualizations/09_pca_extremes_pc1.png)

---

## 4. CNN Feature Extraction (ResNet18, GPU)

> Hardware: NVIDIA GeForce RTX 4070 Laptop GPU  
> Model: ResNet18 (ImageNet pre-trained), classifier head removed → 512-dimensional feature vector per image

### PCA on CNN Features (`10_pca_scree_cnn.png`)

| PCs | Cumulative variance |
|---|---|
| 10 | ~60–70% |
| 20 | ~80% |
| ~30–35 | 90% |

![PCA Scree Plot — CNN Features (ResNet18)](visualizations/10_pca_scree_cnn.png)

CNN features are far **more compact** than raw pixels — the deep convolutional layers have already encoded texture, shape, and staining into a low-dimensional manifold.

### CNN-PCA Scatter (`11_pca_scatter_cnn.png`, `12_pca_cnn_he_stain.png`)

- PC1 in CNN space still correlates with brightness/stain intensity
- PC2–PC3 begin to capture **nuclear size, eccentricity, and chromatin texture** — features that are biologically relevant for distinguishing cell types  
- Colouring by mean red / green mean reveals that the H&E staining gradient is captured along a diagonal in CNN-PC space, separate from morphological variation

![CNN PCA Scatter — PC1 vs PC2/PC3](visualizations/11_pca_scatter_cnn.png)

![CNN PCA — Coloured by H&E Stain Intensity](visualizations/12_pca_cnn_he_stain.png)

### CNN Extremes (`13_cnn_extremes_pc1.png`)

Cells at high CNN-PC1 values tend to show densely stained, compact nuclei with little cytoplasm (consistent with lymphocyte / immune cell morphology). Cells at low CNN-PC1 values show paler, larger nuclei surrounded by more cytoplasm.

![CNN PC1 Extremes — High vs Low Feature Values](visualizations/13_cnn_extremes_pc1.png)

### t-SNE (`14_tsne_cnn.png`)

The t-SNE plot of all 2000 cells shows **a continuous distribution** rather than tight discrete clusters. This is expected since:
1. We are only looking at **one cell type** (B cells) — no ground truth clusters exist within this folder
2. The continuous spread reflects genuine morphological variability (cell cycle stage, activation state, local tissue microenvironment)

When the **full multi-class dataset** (including other cell types) is loaded, the t-SNE should show clearly separated clusters per cell type.

![t-SNE of CNN Features — 2000 B Cells](visualizations/14_tsne_cnn.png)

---

## 5. Key Data Characteristics Summary

| Characteristic | Finding |
|---|---|
| Dataset size | 4,987 images — moderate; sufficient for transfer learning, marginal for training from scratch |
| Image variability | High (variable crop size, stain intensity, tissue background) |
| Dominant signal | Stain intensity / brightness (technical noise) |
| Biologically informative | Nuclear morphology, chromatin texture, cytoplasm ratio |
| Best representation | CNN features (ResNet18 512-d) > PCA on raw pixels |
| Within-class diversity | Continuous (no obvious sub-clusters in t-SNE) |
| Missing data / labels | No metadata CSV provided with this folder — **only one class (B Cells) available** |

---

*Generated using `sample.py` · Visualisations in `visualizations/`*
