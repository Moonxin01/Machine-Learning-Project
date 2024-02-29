# Principal Component Regression (PCR) and Partial Least Squares (PLS) Analysis

This repository contains a Jupyter notebook (`02_PLS_&_PCR_top_1000.ipynb`) that showcases the implementation and comparison of two powerful dimensionality reduction techniques: Principal Component Regression (PCR) and Partial Least Squares (PLS). The focus is on analyzing the top 1000 observations from a high-dimensional dataset to predict outcomes effectively.

## Description

The notebook demonstrates how to apply PCR and PLS techniques for dimensionality reduction and predictive modeling. It includes:
- A bespoke `PCRegressor` class that combines PCA with regression analysis, offering a choice between Mean Squared Error (MSE) and Huber loss functions for optimization.
- Detailed steps for standardizing the dataset, applying PCA for dimension reduction, fitting a regression model based on the preferred loss function, and making predictions on new data.
- Evaluation of model performance through out-of-sample \(R^2\) values, providing insights into the effectiveness of PCR and PLS in handling high-dimensional data.

## Features

- **Dimensionality Reduction**: Techniques to reduce the number of variables in high-dimensional datasets while preserving essential information.
- **Predictive Modeling**: Strategies to build models that can predict outcomes on unseen data with a focus on PCR and PLS methods.
- **Custom `PCRegressor` Class**: A Python class that integrates PCA and regression analysis for flexible, optimized modeling.

## Installation

To run the notebook in your local environment, follow these steps:

1. Clone this repository:
2. Ensure you have Python installed, preferably via Anaconda to manage packages and virtual environments.
3. Install the required libraries:
4. Launch Jupyter Notebook or JupyterLab
5. Navigate to the `02_PLS_&_PCR_top_1000-3.ipynb` notebook and open it.

## Usage

The notebook is divided into sections for easy navigation:
- Introduction to PCR and PLS
- Data Preparation and Standardization
- Implementation of the `PCRegressor` Class
- Model Fitting and Predictions
- Results and Discussion

Follow the instructions and code cells in the notebook to replicate the analysis or apply the techniques to your dataset.

## Contact

For any questions or suggestions, please open an issue in the GitHub repository or contact me directly at 597963mr@eur.nl

## Acknowledgments
- Thank you to all the contributors and users of the `sklearn` library for providing the essential tools for this analysis i also would like all my teammember from the EUR in this ML Project!

## Resources

Gu, Kelly & Xiu (2020), **Empirical Asset Pricing via Machine Learning**.  
https://academic.oup.com/rfs/article/33/5/2223/5758276

