# 🧠 Principal Component Analysis (PCA) From Scratch: Image Compression

> A ground-up implementation of Dimensionality Reduction and Image Compression using pure Linear Algebra in Python. 

This project demonstrates the mathematical foundation of Latent Space representation (often used in Deep Learning Autoencoders) by compressing the Olivetti Faces dataset. Instead of relying on pre-built machine learning libraries like `sklearn.decomposition.PCA`, the entire linear algebra engine—including mean centering, covariance computation, and eigendecomposition—is built from scratch using `numpy`.

## 🌟 Key Results
* **Mathematical Precision:** Successfully extracted 400 "Eigenfaces" (Principal Components) from a 4096-dimensional pixel space.
* **Optimal Compression:** Calculated the Cumulative Explained Variance to mathematically prove that only **66 components** are required to retain **90%** of the dataset's visual information.
* **Massive Efficiency:** Achieved a **98.4% compression rate** (reducing the data footprint from 4096 numbers per image to just 66) while successfully rebuilding recognizable human faces.

---

## 🛠️ Tech Stack & Dependencies
* **Python 3.x**
* **NumPy:** For the core linear algebra engine (matrix multiplications, broadcasting).
* **SciPy (`scipy.sparse.linalg`):** For efficient eigenvalue/eigenvector extraction (`eigsh`).
* **Matplotlib:** For visualizing the original faces, reconstructed faces, and the Scree Plot.
* **Scikit-Learn:** *Strictly used as a helper to download the Olivetti Faces dataset.*

---

## 🧮 The Mathematical Engine

This project implements the following mathematical pipeline without black-box ML libraries:

1. **Mean Centering:** Translating the dataset to the origin so the first principal component aligns with the direction of maximum variance.
   $X_{centered} = X - \mu$

2. **Covariance Matrix:** Calculating the relationships between all 4096 pixels.
   $C = \frac{X^T X}{N-1}$

3. **Eigendecomposition:** Extracting the eigenvalues ($\lambda$) and eigenvectors ($V$) to find the axes of maximum variance (the "Latent Space").

4. **Dimensionality Reduction (Projection):** Compressing the high-dimensional data into $k$ dimensions.
   $X_{reduced} = X \cdot V_k$

5. **Data Recovery (Reconstruction):** Mapping the compressed data back to the original pixel space and adding the mean face back to restore brightness.
   $X_{reconstructed} = X_{reduced} \cdot V_k^T + \mu$

---

## 🚀 Project Pipeline

The Jupyter Notebook (`main.ipynb`) is structured into 5 professional phases:

* **Phase 1: Data Preparation & Preprocessing** - Loading the 400 images, flattening them into an $(N \times D)$ matrix, calculating the "Mean Face," and centering the data.
* **Phase 2: The Core Math Engine** - Computing the Covariance Matrix and performing Eigendecomposition to extract the top components.
* **Phase 3: The Compression Toolkit** - Building the functions to project data into a lower-dimensional space and mathematically reconstruct it.
* **Phase 4: Visualizing the Compression** - Side-by-side plotting of the original images against images reconstructed with $k=10$, $k=50$, and $k=200$ components.
* **Phase 5: The Scree Plot (Explained Variance)** - Calculating $\frac{\sum \lambda_k}{\sum \lambda_{total}}$ to plot the cumulative variance, proving the exact "elbow" point where maximum information is retained with minimal data.

---

## 💻 How to Run Locally

1. Clone this repository:
   ```bash
   git clone [https://github.com/AbdulHadi640/Principal-Component-Analysis.git](https://github.com/AbdulHadi640/Principal-Component-Analysis.git)
