# Principal Component Regression (PCR) and Partial Least Squares (PLS) Analysis

This repository contains a Jupyter notebook (`02_PLS_&_PCR_top_1000.ipynb`) that showcases the implementation and comparison of two powerful dimensionality reduction techniques: Principal Component Regression (PCR) and Partial Least Squares (PLS). The focus is on analyzing the top 1000 observations from a high-dimensional dataset to predict outcomes effectively.

## Description

The notebook demonstrates how to apply PCR and PLS techniques for dimensionality reduction and predictive modeling. It includes:
- A bespoke `PCRegressor` class that combines PCA with regression analysis, offering a choice between Mean Squared Error (MSE) and Huber loss functions for optimization.
- Detailed steps for standardizing the dataset, applying PCA for dimension reduction, fitting a regression model based on the preferred loss function, and making predictions on new data.
- Evaluation of model performance through out-of-sample \(R^2\) values, providing insights into the effectiveness of PCR and PLS in handling high-dimensional data.

## Results

In the study conducted by Gu, Kelly, and Liu, the application of Principal Components Regression (PCR) and Partial Least Squares (PLS) techniques led to notable improvements in predictive performance, as evidenced by the out-of-sample R2 values of 0.26\% and 0.27\%, respectively for the total sample. For the top 1000 companies by market value PLS: -0.14 and PCR 0.06 out-of-sample R2 by.

These methods efficiently reduced the dimensionality of the predictor set to a few linear combinations of predictors, demonstrating promising enhancements in predictive accuracy. For both models, $K$ is a hyperparameter that can be determined adaptively from the validation sample.

However, my analysis on a subsample spanning from 1996 to 2016 (21 years) revealed less favorable outcomes. In this subset, we observed out-of-sample R2 values of 0.00\% for PLS and 0.09\% for PCR. These figures indicate a limited ability of our models to explain the variance in unseen data.

Several factors may contribute to these discrepancies. Differences in data characteristics, such as distributional shifts or varying levels of noise, could influence model performance. Additionally, variations in modeling techniques, parameter tuning, and sample size between our analysis and the study by Gu, Kelly, and Liu may also play a significant role.

Furthermore, the size of the dataset utilized in our analysis can impact the stability and generalizability of our models. Larger datasets tend to provide more representative samples of the underlying population, potentially leading to more reliable and robust model performance. Consequently, differences in sample size could contribute to variations in model performance, particularly in terms of out-of-sample evaluation.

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
5. Navigate to the `02_PLS_&_PCR_top_1000.ipynb` notebook and open it.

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
I would like to thank all my team members from my EUR-team in our ML project!

## Resources
The methodologies and analyses presented in this project are inspired by and based upon the principles discussed in the following reference:

- Gu, Kelly & Xiu (2020), **Empirical Asset Pricing via Machine Learning**.   https://academic.oup.com/rfs/article/33/5/2223/5758276
- Gareth James, Daniela Witten, Trevor Hastie, and Robert Tibshirani. *An Introduction to Statistical Learning with Applications in Python*. 2nd ed. Springer, 2023, New York, NY. https://link.springer.com/book/10.1007/978-3-031-38747-0
