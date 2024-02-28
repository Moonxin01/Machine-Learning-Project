import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader

from torch.utils.data import Dataset
from tqdm import tqdm

data_directory = '/home/dirk/Documents/GitHub/data'
os.chdir(data_directory)


def xvar(data):
    return data.drop(['DATE','permno'], axis=1).astype("float32")

def xy(data):
    return data.drop(['RET'], axis=1), data.RET

pool_train = pd.read_pickle("train_big_1000.pkl")
pool_val = pd.read_pickle("validate_big_1000.pkl")
pool_test = pd.read_pickle("test_big_1000.pkl")

class CustomDataset(Dataset):
    def __init__(self, X, Y):
        self.x_data=torch.FloatTensor(X.values)
        self.y_data=torch.FloatTensor(Y.values.reshape(-1,1))
    def __len__(self):
        return len(self.x_data)
    def __getitem__(self,idx):
        x=self.x_data[idx]
        y=self.y_data[idx]
        return x, y

from sklearn.preprocessing import StandardScaler
def stdscaler(data_tensor):
    scalers = {}
    for i in range(data_tensor.shape[0]):
        scalers[i] = StandardScaler()
        data_tensor[i, :, :] = torch.tensor(scalers[i].fit_transform(data_tensor[i, :, :]))
    return data_tensor

cuda = torch.cuda.is_available()
if cuda:
    device = 'cuda'
else:
    device = 'cpu'


class Net1(nn.Module):
    def __init__(self):
        self.name = 'Net1'
        super(Net1, self).__init__()
        self.fc1 = nn.Linear(922, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class Net2(nn.Module):
    def __init__(self):
        self.name = 'Net2'
        super(Net2, self).__init__()
        self.fc1 = nn.Linear(922, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class Net3(nn.Module):
    def __init__(self):
        self.name = 'Net3'
        super(Net3, self).__init__()
        self.fc1 = nn.Linear(922, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 8)
        self.fc4 = nn.Linear(8, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x


class Net4(nn.Module):
    def __init__(self):
        self.name = 'Net4'
        super(Net4, self).__init__()
        self.fc1 = nn.Linear(922, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 8)
        self.fc4 = nn.Linear(8, 4)
        self.fc5 = nn.Linear(4, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        return x


class Net5(nn.Module):
    def __init__(self):
        self.name = 'Net5'
        super(Net5, self).__init__()
        self.fc1 = nn.Linear(922, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 8)
        self.fc4 = nn.Linear(8, 4)
        self.fc5 = nn.Linear(4, 2)
        self.fc6 = nn.Linear(2, 1)


    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x))
        f = self.fc6(x)
        return x



def ros_nn(model, CustomData):
    model.eval()
    pred = model(CustomData.x_data.to(device)).cpu().detach().numpy().reshape(-1)
    real = CustomData.y_data.numpy().reshape(-1)
    ros = 1- ((pred - real)**2).mean()/(real**2).mean()
    return ros, pred


def torch_train(model, train_loader, valid_loader, period=1, ite=100, lr=0.001):
    criterion = torch.nn.MSELoss(reduction="mean")
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_array_train = []
    loss_array_valid = []

    patience = 0
    min_loss = np.inf

    for i in tqdm(range(ite)):
        loss_array_train_tmp = []

        model.train()
        for batch_idx, samples in enumerate(train_loader):
            trainX_tensor, trainY_tensor = samples
            optimizer.zero_grad()
            out = model(trainX_tensor.to(device))
            loss = criterion(out, trainY_tensor.to(device))
            loss.backward()
            optimizer.step()
            loss_array_train_tmp.append(loss.item())
        loss_array_train.append(np.mean(loss_array_train_tmp))

        torch.cuda.empty_cache()

        model.eval()
        loss_array_valid_tmp = []
        with torch.no_grad():
            for batch_idx, val_samples in enumerate(valid_loader):
                validX_tensor, validY_tensor = val_samples
                val_out = model(validX_tensor.to(device))
                val_loss = criterion(val_out, validY_tensor.to(device))
                loss_array_valid_tmp.append(val_loss.item())
            loss_array_valid.append(np.mean(loss_array_valid_tmp))

        ## update the minimum loss
        if min_loss > loss_array_valid[-1]:
            patience = 0
            min_loss = loss_array_valid[-1]
        else:
            patience += 1
        if patience > 10:  ## early stop when patience become larger than 10
            break

        torch.cuda.empty_cache()

    path = f"./NN_save/{model.name}_{period}"
    torch.save(model.state_dict(), path + "_state")
    torch.save(model, path)

    train_loss, valid_loss = loss_array_train[-1], loss_array_valid[-1]
    print('Model: {}, period: {}, Train Loss: {:.4e}, Valid Loss: {:.4e}'.format(model.name, period, train_loss,
                                                                                 valid_loss))
    print(patience)
    plt.plot(loss_array_train, label='Train Loss')
    plt.plot(loss_array_valid, label='Valid Loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.yscale('log')
    plt.legend()
    plt.show()

    torch.cuda.empty_cache()
    return model, valid_loss, train_loss

nets = [Net1(), Net2(), Net3(), Net4(), Net5()]

results = pd.DataFrame(columns=['model', 'period', 'r_squared', 'valid_loss', 'train_loss'])
results.to_csv('NN_test_res_rolling0_11.csv', index=False)
model_name = [i.name for i in nets]
preds = pd.DataFrame(columns=model_name)
preds.to_csv('NN_test_pred0_11.csv', index=False)

train_set, val_set, test_set = pool_train, pool_val, pool_test
train_x, train_y = xy(xvar(train_set))
val_x, val_y = xy(xvar(val_set))
test_x, test_y = xy(xvar(test_set))

train_data, valid_data = CustomDataset(train_x, train_y), CustomDataset(val_x, val_y)
test_data = CustomDataset(test_x, test_y)

train_loader = DataLoader(train_data, batch_size=10000, shuffle=False, pin_memory=True)
valid_loader = DataLoader(valid_data, batch_size=10000, shuffle=False, pin_memory=True)

r_squared, valid_loss, train_loss = [], [], []
predicted = []
for model in nets:
    model = model.to(device)
    model_trained, val_loss, tr_loss = torch_train(model, train_loader, valid_loader)
    valid_loss.append(val_loss)
    train_loss.append(tr_loss)

    r_sq, pred_res = ros_nn(model, test_data)
    r_squared.append(r_sq)
    predicted.append(pred_res)
    print(r_sq)

res_temp = pd.DataFrame({"model": model_name, "period": [1] * 5, "r_squared": r_squared,
                         "valid_loss": valid_loss, "train_loss": train_loss})

pred_temp = pd.DataFrame({"Net1": predicted[0], "Net2": predicted[1], "Net3": predicted[2],
                          "Net4": predicted[3], "Net5": predicted[4]})

res_temp.to_csv('NN_test_res_rolling0_11.csv', index=False, header=False, mode='a')
pred_temp.to_csv('NN_test_pred0_11.csv', index=False, header=False, mode='a')