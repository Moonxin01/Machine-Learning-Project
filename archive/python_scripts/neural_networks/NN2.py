import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from torch import nn
from sklearn.model_selection import ParameterGrid
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

def df_to_tensor(df):
    return torch.tensor(df.values, dtype=torch.float32)


def series_to_tensor(series):
    return torch.tensor(series.values, dtype=torch.float32).view(-1, 1)


def initialize_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)


class EarlyStopping:
    def __init__(self, patience=5):
        self.patience = patience
        self.counter = 0
        self.best_loss = None
        self.stop = False

    def __call__(self, loss):
        if self.best_loss is None:
            self.best_loss = loss
        elif loss > self.best_loss:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        else:
            self.best_loss = loss
            self.counter = 0


class NN(nn.Module):
    def __init__(self, n_layers):
        super(NN, self).__init__()
        layers = []
        neurons = 32
        input_val = 919 if top_or_bottom == "bottom" else 913 if top_or_bottom == "top" else 94
        layers.append(nn.Linear(input_val, neurons))
        layers.append(nn.ReLU())
        for i in range(1, n_layers):
            layers.append(nn.Linear(neurons // (2 ** (i - 1)), neurons // (2 ** i)))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(neurons // (2 ** (n_layers - 1)), 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


def train(model, criterion, optimizer, X_train, y_train, X_val, y_val, params):
    # print("start_training")
    early_stop = EarlyStopping(patience=5)
    epochs = params['epochs']
    l1_penalty = params.get('l1_penalty', 0.0)  # Default value is 0.0 if not provided
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(dataset=train_dataset, batch_size=3333, shuffle=True)
    for epoch in range(epochs):
        for X_train, y_train in train_loader:
            # Forward Propagation
            y_pred = model(X_train)
            # Compute and print loss
            loss = criterion(y_pred, y_train)

            # L1 regularization
            if l1_penalty != 0.0:
                l1_reg = torch.tensor(0.0).to(device=device) # Create a tensor that doesn't require gradient
                for param in model.parameters():
                    l1_reg += torch.norm(param, 1)
                loss += l1_penalty * l1_reg

            # Zero the gradients
            optimizer.zero_grad()
            # perform a backward pass (back-propagation)
            loss.backward()
            # Update the parameters
            optimizer.step()

        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = criterion(val_pred, y_val)
        early_stop(val_loss)
        if early_stop.stop:
            # print(f"Early stopping at epoch: {epoch}")
            break
    return model


def evaluate(model, X_val, y_val):
    y_pred = model(X_val)
    mse = ((y_pred - y_val) ** 2).mean().item()
    return 1 - mse / y_val.var().item()  # r2_score


def parameter_valuation(X_train, y_train, X_val, y_val, params):
    best_model = None
    best_r2oos = -float('inf')

    lst_params = list(ParameterGrid(params))
    for param in lst_params:
        model = NN(param['n_layers']).to('cuda')
        model.apply(initialize_weights)
        criterion = nn.MSELoss()  
        optimizer = torch.optim.Adam(model.parameters(), lr=param['learning_rate'])

        trained_model = train(model, criterion, optimizer, X_train, y_train, X_val, y_val, param)
        r2oos = evaluate(trained_model, X_val, y_val)

        if r2oos > best_r2oos:
            best_r2oos = r2oos
            best_model = trained_model
    return best_model


def train_ensemble(ensemble_size, X_train, y_train, X_val, y_val, params):
    models = []
    for _ in tqdm(range(ensemble_size)):
        model = parameter_valuation(X_train, y_train, X_val, y_val,
                        params)
        models.append(model)
    return models

def predict_ensemble(models, input_data):
    predictions = [model(input_data) for model in models]
    ensemble_predictions = torch.stack(predictions).mean(dim=0)
    return ensemble_predictions


def evaluate_ensemble(y_true, y_pred):
    if not isinstance(y_true, np.ndarray):
        y_true = y_true.cpu().detach().numpy()
    if not isinstance(y_pred, np.ndarray):
        y_pred = y_pred.cpu().detach().numpy()
    # reshape y_true and y_pred to be 1D
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    return r2_score(y_true, y_pred)


def train_and_evaluate_model(n_layers):
    params = {
        'n_layers': [n_layers],
        'learning_rate': [.001, .01],
        'epochs': [100],
        'l1_penalty': [0.001, 0.00001]
    }
    model = parameter_valuation(X_train_torch, y_train_torch, X_val_torch, y_val_torch,
                    params)
    r2oos_val = evaluate(model=model, y_val=y_val_torch, X_val=X_val_torch)
    r2oos_test = evaluate(model, X_test_torch, y_test_torch)
    print(f"For {n_layers} layer model-")
    print(f"Validation R^2 Out-Of-Sample: {r2oos_val}")
    print(f"Testing R^2 Out-Of-Sample: {r2oos_test}")
    return model


def train_and_evaluate_ensemble(n_layers):
    params = {
        'n_layers': [n_layers],
        'learning_rate': [.001, .01],
        'epochs': [100],
        'l1_penalty': [0.001, 0.00001]
    }
    models = train_ensemble(10, X_train=X_train_torch, y_train=y_train_torch,
                            X_val=X_val_torch, y_val=y_val_torch, params=params)
    # Predict with ensemble and calculate R^2 for Validation set
    ensemble_predictions = predict_ensemble(models, X_val_torch)
    r2_val = evaluate_ensemble(y_val_torch, ensemble_predictions)

    # Predict with ensemble and calculate R^2 for Test set
    ensemble_predictions = predict_ensemble(models, X_test_torch)
    r2_test = evaluate_ensemble(y_test_torch, ensemble_predictions)

    print(f"For ensemble of {n_layers} layer models-")
    print(f"Validation R^2 Out-Of-Sample: {r2_val}")
    print(f"Testing R^2 Out-Of-Sample: {r2_test}")

    return models


def extract_variable_importance(model):
    feature_names = X_train.columns.tolist()
    # Retrieve the weights of the first layer
    first_layer_weights = model.layers[0].weight.data.cpu().numpy()

    # Compute the absolute sum of weights for each feature
    feature_importance = np.abs(first_layer_weights).sum(axis=0)

    importance_dict = {}
    for i, feature_name in enumerate(feature_names):
        if feature_name in company_characteristics:
            importance_dict[feature_name] = feature_importance[i]

    return importance_dict


def extract_ensemble_variable_importance(models):
    feature_names = X_train.columns.tolist()
    num_models = len(models)
    total_importance = np.zeros(len(feature_names))  # Initialize total importance array

    # Aggregate importance from all models
    for model in models:
        model_importance = np.abs(model.layers[0].weight.data.cpu().numpy()).sum(axis=0)
        total_importance += model_importance

    # Compute average importance
    average_importance = total_importance / num_models

    # Create a dictionary to store feature importance
    importance_dict = {}
    for i, feature_name in enumerate(feature_names):
        if feature_name in company_characteristics:
            importance_dict[feature_name] = average_importance[i]

    return importance_dict

def save_variable_importance_to_csv(importance_dict, filename):
    df = pd.DataFrame(list(importance_dict.items()), columns=['Feature', 'Importance'])
    df.to_csv(filename, index=False)


def main():
    # Train and evaluate models and ensembles for 1 to 5 layers
    for n_layers in range(1, 6):
        model = train_and_evaluate_model(n_layers)
        importance = extract_variable_importance(model)
        save_variable_importance_to_csv(importance_dict=importance, filename=importance_dir+f"single_NN_{top_or_bottom}_{n_layers}layers.csv")
        ensemble_models = train_and_evaluate_ensemble(n_layers)
        ensemble_importance =extract_ensemble_variable_importance(ensemble_models)
        save_variable_importance_to_csv(importance_dict=ensemble_importance, filename=importance_dir+f"ensemble_NN_{top_or_bottom}_{n_layers}layers.csv")

if __name__ == '__main__':
    device = ("cuda" if torch.cuda.is_available()
              else "mps"
    if torch.backends.mps.is_available()
    else "cpu")
    company_characteristics = ['invest', 'pricedelay', 'lev', 'pchsale_pchrect', 'ear', 'pctacc', 'indmom', 'age',
                               'nincr',
                               'mom12m', 'chtx', 'rd_mve', 'rd_sale', 'maxret', 'mve_ia', 'cash', 'std_dolvol',
                               'pchcapx_ia',
                               'cfp', 'pchgm_pchsale', 'acc', 'salerec', 'std_turn', 'mvel1', 'roavol', 'beta',
                               'cfp_ia', 'ill',
                               'baspread', 'rsup', 'mom1m', 'convind', 'pchcurrat', 'aeavol', 'bm_ia', 'ms', 'tang',
                               'lgr',
                               'secured', 'zerotrade', 'realestate', 'rd', 'cashdebt', 'chcsho', 'cinvest', 'gma',
                               'grcapx',
                               'roaq', 'herf', 'bm', 'pchdepr', 'quick', 'chpmia', 'dy', 'operprof', 'pchsale_pchinvt',
                               'salecash', 'chinv', 'sin', 'betasq', 'mom6m', 'roeq', 'pchsaleinv', 'mom36m', 'divo',
                               'retvol',
                               'chatoia', 'pchsale_pchxsga', 'saleinv', 'chmom', 'tb', 'dolvol', 'egr', 'depr',
                               'securedind',
                               'turn', 'pchquick', 'stdcf', 'sp', 'ep', 'cashpr', 'orgcap', 'divi', 'grltnoa', 'stdacc',
                               'currat', 'absacc', 'roic', 'sgr', 'agr', 'ps', 'hire', 'idiovol', 'chempia']
    top_or_bottom = "top"

    # top_or_bottom = "bottom"
    for top_or_bottom in ["top", "bottom"]:
        if top_or_bottom == "top":
            continue
        dir = f"/home/dirk/Documents/GitHub/data/Data_1996_2016/{top_or_bottom}/"

        X_train = pd.read_pickle(dir + "X_train20.pkl")
        y_train = pd.read_pickle(dir + "y_train20.pkl")
        X_val = pd.read_pickle(dir + "X_validation20.pkl")
        y_val = pd.read_pickle(dir + "y_validation20.pkl")
        X_test = pd.read_pickle(dir + "X_test20.pkl")
        y_test = pd.read_pickle(dir + "y_test20.pkl")

        X_train_torch = df_to_tensor(X_train).to(device=device)
        y_train_torch = series_to_tensor(y_train).to(device=device)

        X_val_torch = df_to_tensor(X_val).to(device=device)
        y_val_torch = series_to_tensor(y_val).to(device=device)

        X_test_torch = df_to_tensor(X_test).to(device=device)
        y_test_torch = series_to_tensor(y_test).to(device=device)
        importance_dir = "/home/dirk/Documents/GitHub/data/Data_1996_2016/importance/"
        main()