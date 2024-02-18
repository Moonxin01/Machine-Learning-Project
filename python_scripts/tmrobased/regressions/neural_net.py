import random
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Input, Dense, BatchNormalization
from keras.regularizers import L1L2
from keras.optimizers import Adam
import os
import warnings

import numpy as np
import pandas as pd
from group_lasso import GroupLasso
from numpy.linalg import svd
from tqdm import tqdm

from python_scripts.tmrobased.regressions.utils import val_fun, evaluate, grad_mse, grad_huber, prox


data_directory = '/home/dirk/Documents/GitHub/data/replication'
os.chdir(data_directory)


def R_oos_tf(y_true, y_pred):
    resid = tf.square(y_true - y_pred)
    denom = tf.square(y_true)
    return 1 - tf.divide(tf.reduce_mean(resid), tf.reduce_mean(denom))


# data standardization
# please standardize the data if BatchNormalization is not used
def standardize(X_trn, X_vld, X_tst):
    mu_trn = np.mean(np.array(X_trn), axis=0).reshape((1, X_trn.shape[1]))
    sigma_trn = np.std(np.array(X_trn), axis=0).reshape((1, X_trn.shape[1]))

    X_trn_std = (np.array(X_trn) - mu_trn) / sigma_trn
    X_vld_std = (np.array(X_vld) - mu_trn) / sigma_trn
    X_tst_std = (np.array(X_tst) - mu_trn) / sigma_trn
    return X_trn_std, X_vld_std, X_tst_std


# NN class
class NN:

    def __init__(
            self, n_layers=1, loss='mse', l1=1e-5, l2=0, learning_rate=.01, BatchNormalization=True, patience=5,
            epochs=100, batch_size=3000, verbose=1, random_state=12308, monitor='val_R_oos_tf', base_neurons=5
    ):
        self.n_layers = n_layers
        self.l1 = l1
        self.l2 = l2
        self.learning_rate = learning_rate
        self.BatchNormalization = BatchNormalization
        self.patience = patience
        self.epochs = epochs
        self.batch_size = batch_size
        self.verbose = verbose
        self.random_state = random_state
        self.monitor = monitor
        self.base_neurons = base_neurons

    def set_params(self, **params):
        for param in params.keys():
            setattr(self, param, params[param])
        return self

    def fit(self, X_trn, y_trn, X_vld, y_vld):
        # fix random seed for reproducibility
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        tf.random.set_seed(self.random_state)

        # model construction
        mod = Sequential()
        mod.add(Input(shape=(X_trn.shape[1],)))

        for i in np.arange(self.n_layers, 0, -1):
            if self.n_layers > self.base_neurons:
                if self.n_layers == i:
                    mod.add(Dense(2 ** i, activation='relu'))
                else:
                    mod.add(Dense(2 ** i, activation='relu', kernel_regularizer=L1L2(self.l1, self.l2)))
            else:
                if self.n_layers == i:
                    mod.add(Dense(2 ** (self.base_neurons - (self.n_layers - i)), activation='relu'))
                else:
                    mod.add(Dense(2 ** (self.base_neurons - (self.n_layers - i)),
                                  activation='relu', kernel_regularizer=L1L2(self.l1, self.l2)))
            if self.BatchNormalization:
                mod.add(BatchNormalization())

        mod.add(Dense(1, kernel_regularizer=L1L2(self.l1, self.l2)))

        # early stopping
        earlystop = tf.keras.callbacks.EarlyStopping(monitor=self.monitor, patience=self.patience)

        # Adam solver
        opt = Adam(learning_rate=self.learning_rate)

        # compile the model
        mod.compile(loss=self.loss,
                    optimizer=opt,
                    metrics=[R_oos_tf])

        # fit the model
        mod.fit(X_trn, np.array(y_trn).reshape((len(y_trn), 1)), epochs=self.epochs, batch_size=self.batch_size,
                callbacks=[earlystop], verbose=self.verbose,
                validation_data=(X_vld, np.array(y_vld).reshape((len(y_vld), 1))))

        self.model = mod
        return self

    def predict(self, X):
        return self.model.predict(X, verbose=self.verbose)


X_trn = pd.read_pickle("top/x_train.pkl")
X_vld = pd.read_pickle("top/x_validate.pkl")
X_tst = pd.read_pickle("top/x_test.pkl")
y_trn = pd.read_pickle("top/y_train.pkl")
y_vld = pd.read_pickle("top/y_validate.pkl")
y_tst = pd.read_pickle("top/y_test.pkl")


# params = {
#     'n_layers': [1],
#     'loss': ['mse'],
#     'l1': [1e-5,1e-3],
#     'learning_rate': [.001,.01],
#     'batch_size': [int(X_trn.shape[0]/50)],
#     'epochs': [100],
#     'random_state': [12308],
#     'BatchNormalization': [True],
#     'patience':[5],
#     'verbose': [0],
#     'monitor':['val_loss','val_R_oos_tf']
# }
# NN1 = val_fun(NN,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld,is_NN=True,sleep=5)
# evaluate(y_trn, NN1.predict(X_trn), insample=True)
# evaluate(y_tst, NN1.predict(X_tst))
#
# params = {
#     'n_layers': [2],
#     'loss': ['mse'],
#     'l1': [1e-5,1e-3],
#     'learning_rate': [.001,.01],
#     'batch_size': [int(X_trn.shape[0]/50)],
#     'epochs': [100],
#     'random_state': [12308],
#     'BatchNormalization': [True],
#     'patience':[5],
#     'verbose': [0],
#     'monitor':['val_loss','val_R_oos_tf']
# }
# NN2 = val_fun(NN,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld,is_NN=True,sleep=5)
# evaluate(y_trn, NN2.predict(X_trn), insample=True)
# evaluate(y_tst, NN2.predict(X_tst))
#
# params = {
#     'n_layers': [3],
#     'loss': ['mse'],
#     'l1': [1e-5,1e-3],
#     'learning_rate': [.001,.01],
#     'batch_size': [int(X_trn.shape[0]/50)],
#     'epochs': [100],
#     'random_state': [12308],
#     'BatchNormalization': [True],
#     'patience':[5],
#     'verbose': [0],
#     'monitor':['val_loss','val_R_oos_tf']
# }
# NN3 = val_fun(NN,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld,is_NN=True,sleep=5)
# evaluate(y_trn, NN3.predict(X_trn), insample=True)
# evaluate(y_tst, NN3.predict(X_tst))
#
# params = {
#     'n_layers': [4],
#     'loss': ['mse'],
#     'l1': [1e-5,1e-3],
#     'learning_rate': [.001,.01],
#     'batch_size': [int(X_trn.shape[0]/50)],
#     'epochs': [100],
#     'random_state': [12308],
#     'BatchNormalization': [True],
#     'patience':[5],
#     'verbose': [0],
#     'monitor':['val_loss','val_R_oos_tf']
# }
# NN4 = val_fun(NN,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld,is_NN=True,sleep=5)
# evaluate(y_trn, NN4.predict(X_trn), insample=True)
# evaluate(y_tst, NN4.predict(X_tst))
#
# params = {
#     'n_layers': [5],
#     'loss': ['mse'],
#     'l1': [1e-5,1e-3],
#     'learning_rate': [.001,.01],
#     'batch_size': [int(X_trn.shape[0]/50)],
#     'epochs': [100],
#     'random_state': [12308],
#     'BatchNormalization': [True],
#     'patience':[5],
#     'verbose': [0],
#     'monitor':['val_loss','val_R_oos_tf']
# }
# NN5 = val_fun(NN,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld,is_NN=True,sleep=5)
# evaluate(y_trn, NN5.predict(X_trn), insample=True)
# evaluate(y_tst, NN5.predict(X_tst))

params = {
    'n_layers': [6],
    'loss': ['mse'],
    'l1': [1e-5,1e-3],
    'learning_rate': [.001,.01],
    'batch_size': [int(X_trn.shape[0]/50)],
    'epochs': [100],
    'random_state': [12308],
    'BatchNormalization': [True],
    'patience':[5],
    'verbose': [0],
    'monitor':['val_loss','val_R_oos_tf']
}
NN6 = val_fun(NN,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld,is_NN=True,sleep=5)
evaluate(y_trn, NN6.predict(X_trn), insample=True)
evaluate(y_tst, NN6.predict(X_tst))
