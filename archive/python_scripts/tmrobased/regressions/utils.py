import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid

def huber(actual, predicted, xi):
    actual, predicted = np.array(actual).flatten(), np.array(predicted).flatten()
    resid = actual - predicted
    huber_loss = np.where(np.abs(resid) <= xi, resid ** 2, 2 * xi * np.abs(resid) - xi ** 2)
    return np.mean(huber_loss)


# Scoring Function
# out-of-sample R squared
def R_oos(actual, predicted):
    actual, predicted = np.array(actual), np.array(predicted).flatten()
    predicted = np.where(predicted < 0, 0, predicted)
    return 1 - (np.dot((actual - predicted), (actual - predicted))) / (np.dot(actual, actual))


# Validation Function
def val_fun(model, params: dict, X_trn, y_trn, X_vld, y_vld, illustration=True, sleep=0, is_NN=False):
    best_ros = None
    lst_params = list(ParameterGrid(params))
    for param in lst_params:
        if best_ros == None:
            if is_NN:
                mod = model().set_params(**param).fit(X_trn, y_trn, X_vld, y_vld)
            else:
                mod = model().set_params(**param).fit(X_trn, y_trn)
            best_mod = mod
            y_pred = mod.predict(X_vld)
            best_ros = R_oos(y_vld, y_pred)
            best_param = param
            if illustration:
                print(f'Model with params: {param} finished.')
                print(f'with out-of-sample R squared on validation set: {best_ros * 100:.5f}%')
                print('*' * 60)
        else:
            time.sleep(sleep)
            if is_NN:
                mod = model().set_params(**param).fit(X_trn, y_trn, X_vld, y_vld)
            else:
                mod = model().set_params(**param).fit(X_trn, y_trn)
            y_pred = mod.predict(X_vld)
            ros = R_oos(y_vld, y_pred)
            if illustration:
                print(f'Model with params: {param} finished.')
                print(f'with out-of-sample R squared on validation set: {ros * 100:.5f}%')
                print('*' * 60)
            if ros > best_ros:
                best_ros = ros
                best_mod = mod
                best_param = param
    if illustration:
        print('\n' + '#' * 60)
        print('Tuning process finished!!!')
        print(f'The best setting is: {best_param}')
        print(f'with R2oos {best_ros * 100:.2f}% on validation set.')
        print('#' * 60)
    return best_mod


# Pairwise Comparison
# Diebold-Mariano test statistics

# Evaluation Output
def evaluate(actual, predicted, insample=False):
    if insample:
        print('*' * 15 + 'In-Sample Metrics' + '*' * 15)
        print(f'The in-sample R2 is {r2_score(actual, predicted) * 100:.2f}%')
        print(f'The in-sample MSE is {mean_squared_error(actual, predicted):.3f}')
    else:
        print('*' * 15 + 'Out-of-Sample Metrics' + '*' * 15)
        print(f'The out-of-sample R2 is {R_oos(actual, predicted) * 100:.2f}%')
        print(f'The out-of-sample MSE is {mean_squared_error(actual, predicted):.3f}')


# gradient of mse
def grad_mse(X, y, theta):
    K = X.shape[1]
    X = np.array(X)
    N = len(y)
    y = np.array(y).reshape((N, 1))
    theta = np.array(theta).reshape((K, 1))
    return (X.T @ (y - X @ theta)) / N


# gradient of huber loss
def grad_huber(X, y, theta, xi):
    K = X.shape[1]
    X = np.array(X)
    N = len(y)
    y = np.array(y).reshape((N, 1))
    theta = np.array(theta).reshape((K, 1))
    resid = y - X @ theta
    ind_m = np.where(np.abs(resid) <= xi)
    ind_u = np.where(resid > xi)
    ind_l = np.where(resid < -xi)
    try:
        grad_m = X[ind_m].T @ (y[ind_m] - X[ind_m] @ theta)
    except:
        grad_m = np.zeros((K, 1))
    try:
        grad_u = 2 * xi * X[ind_u].T @ np.ones((len(ind_u[0]), 1))
    except:
        grad_u = np.zeros((K, 1))
    try:
        grad_l = -2 * xi * X[ind_l].T @ np.ones((len(ind_l[0]), 1))
    except:
        grad_l = np.zeros((K, 1))
    return (grad_m + grad_u + grad_l) / N


# proximal operator
def prox(theta, lmd, rho, gamma):
    return (1 / (1 + lmd * gamma * rho)) * softhred(theta, (1 - rho) * gamma * lmd)


# soft-thresholding operator
def softhred(x, mu):
    x = np.where(np.abs(x) <= mu, 0, x)
    x = np.where((np.abs(x) > mu) & (x > 0), x - mu, x)
    x = np.where((np.abs(x) > mu) & (x < 0), x + mu, x)
    return x

def mse(actual, predicted):
    actual, predicted = np.array(actual).flatten(), np.array(predicted).flatten()
    resid = actual - predicted
    return np.mean(resid ** 2)
