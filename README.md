# Regression and Cloud-Ready AI Infrastructure

 **Machine Learning Regression Analysis** - From scratch implementation of Linear and Polynomial Regression with Gradient Descent, deployed on AWS SageMaker.



## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Part 1: Linear Regression (Single Feature)](#part-1-linear-regression-single-feature)
- [Part 2: Polynomial Regression (Multiple Features)](#part-2-polynomial-regression-multiple-features)
- [AWS SageMaker Execution Evidence](#aws-sagemaker-execution-evidence)
- [Installation and Usage](#installation-and-usage)
- [Author](#author)

---

## Overview

This project implements **regression algorithms from scratch** using only NumPy, demonstrating:

- **Linear Regression** with gradient descent (vectorized and non-vectorized)
- **Polynomial/Multi-feature Regression** with feature engineering
- **Cost function visualization** (3D surfaces)
- **Convergence analysis** with different learning rates
- **Cloud deployment** on AWS SageMaker

### Dataset: Stellar Mass-Luminosity Relation

The dataset models the astrophysical relationship between stellar mass (M) and luminosity (L):

$$L \propto M^{3.5}$$

| Feature | Description | Units |
|---------|-------------|-------|
| M | Stellar Mass | Solar masses (M) |
| T | Effective Temperature | Kelvin (K) |
| L | Stellar Luminosity | Solar luminosities (L) |

---

## Project Structure

```
Regression-and-cloud-ready-AI-infrastructure/
├── 01_part1_linreg_1feature.ipynb   # Linear regression (single feature)
├── 02_part2_polyreg.ipynb           # Polynomial regression (multiple features)
├── MEDIA/                           # Screenshots and evidence
│   ├── IM1.png - IM8.png           # AWS SageMaker execution screenshots
├── .gitignore                       # Git ignore configuration
└── README.md                        # This file
```

---

## Part 1: Linear Regression (Single Feature)

### Implemented Components

1. **Predict Function** - Computes $\hat{L} = wM + b$
2. **MSE Cost Function** - $J(w,b) = \frac{1}{m} \sum_{i=1}^{m} (f_{w,b}(M^{(i)}) - L^{(i)})^2$
3. **Gradient Computation** - Partial derivatives $\frac{\partial J}{\partial w}$ and $\frac{\partial J}{\partial b}$
4. **Gradient Descent** - Both loop-based and vectorized implementations
5. **Cost Surface Visualization** - 3D plot of $J(w,b)$
6. **Convergence Analysis** - Loss vs. iterations for different learning rates
7. **Residual Analysis** - Systematic error detection

### Key Results

- Demonstrates that linear models **underfit** the mass-luminosity relation
- Residuals show systematic U-shaped pattern, indicating the need for polynomial features

---

## Part 2: Polynomial Regression (Multiple Features)

### Feature Engineering

| Model | Features | Description |
|-------|----------|-------------|
| M1 | M, T | Linear baseline |
| M2 | M, T, M^2 | Quadratic in mass |
| M3 | M, T, M^2, MxT | Full interaction model |

### Model Comparison Results

| Model | Final MSE | Improvement |
|-------|-----------|-------------|
| M1 | 14.21 | Baseline |
| M2 | 1.99 | 86% reduction |
| M3 | 2.08* | Best theoretical capacity |

*M3 requires more iterations due to higher dimensionality

### Inference Demo

The trained model predicts luminosity for new stars:
- Input: M = 1.3 solar masses, T = 6600 K
- Predicted: L = 3.0 solar luminosities (within expected range)

---

## AWS SageMaker Execution Evidence

### Upload Method

The notebooks were uploaded to AWS SageMaker using the following steps:

1. **Terminal Access**: Connected to the SageMaker instance via terminal
2. **File Creation**: Created the `.ipynb` files directly in SageMaker
3. **Content Copy**: Copied the source code from each cell and pasted it into the SageMaker notebooks
4. **Execution**: Executed all cells sequentially

### Screenshots

#### Notebooks Visible in SageMaker

![SageMaker Notebooks View](MEDIA%20/IM1.png)
*Figure 1: Both notebooks open in the AWS SageMaker environment*

![SageMaker File Browser](MEDIA%20/IM2.png)
*Figure 2: File browser showing the project notebooks*

#### Successful Execution - Part 1 (Linear Regression)

![Part 1 Execution](MEDIA%20/IM3.png)
*Figure 3: Cell execution of the linear regression notebook*

![Part 1 Output](MEDIA%20/IM4.png)
*Figure 4: Outputs and gradient descent results*

#### Successful Execution - Part 2 (Polynomial Regression)

![Part 2 Execution](MEDIA%20/IM5.png)
*Figure 5: Polynomial regression notebook execution*

![Part 2 Results](MEDIA%20/IM6.png)
*Figure 6: Model comparison results*

#### Plots Rendered in SageMaker

![Plot in SageMaker 1](MEDIA%20/IM7.png)
*Figure 7: Data visualization and plots generated in SageMaker*

![Plot in SageMaker 2](MEDIA%20/IM8.png)
*Figure 8: Convergence and prediction plots rendered correctly*

### Comparison: Local vs SageMaker

| Aspect | Local Execution | AWS SageMaker |
|--------|-----------------|---------------|
| **Performance** | Depends on local hardware | ML-optimized instances |
| **Configuration** | Requires dependency installation | Pre-configured environment with libraries |
| **Reproducibility** | Variable depending on system | Consistent in the cloud |
| **Numerical Results** | Identical | Identical |
| **Visualizations** | Matplotlib works | Matplotlib works |
| **Execution Time** | Similar | Similar (small dataset) |

**Observations:**
- Numerical results were **identical** in both environments
- Visualizations (3D plots, convergence graphs) rendered correctly in both
- No significant differences observed due to the small dataset size
- SageMaker facilitates collaboration and versioning in teams

---

## Installation and Usage

### Prerequisites

```bash
pip install numpy matplotlib
```

### Running Locally

```bash
# Clone the repository
git clone https://github.com/Juan-cely-l/Regression-and-cloud-ready-AI-infrastructure.git

# Navigate to project
cd Regression-and-cloud-ready-AI-infrastructure

# Open Jupyter
jupyter notebook
```

### Running on AWS SageMaker

1. Access AWS SageMaker Studio or Notebook Instance
2. Create new notebooks or upload the `.ipynb` files
3. Execute cells sequentially

---

## Author

**Juan Esteban Cely Lopez**

- Escuela Colombiana de Ingenieria Julio Garavito


---
