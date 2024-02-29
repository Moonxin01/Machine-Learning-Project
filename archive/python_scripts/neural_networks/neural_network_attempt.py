import os
from pprint import pprint

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import Dataset, TensorDataset
from tqdm import tqdm


class CustomDataset(Dataset):
    def __init__(self, X, Y):
        self.x_data=torch.tensor(X.values)
        self.y_data=torch.tensor(Y.values.reshape(-1,1))
    def __len__(self):
        return len(self.x_data)
    def __getitem__(self,idx):
        x=self.x_data[idx]
        y=self.y_data[idx]
        return x, y


data_directory = '/home/dirk/Documents/GitHub/data'
os.chdir(data_directory)


device = ("cuda" if torch.cuda.is_available()
          else "mps"
          if torch.backends.mps.is_available()
          else "cpu")
print(device)


def x_variables(df:pd.DataFrame):
    return df.drop(["DATE", "permno"], axis=1).astype("float32")


def X_Y_split(df:pd.DataFrame):
    return df.drop(["RET"], axis=1), df.RET




class NN1(nn.Module):
    def __init__(self):
        super(NN1, self).__init__()
        self.fc1 = nn.Linear(922, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class NN2(nn.Module):
    def __init__(self):
        super(NN2, self).__init__()
        self.fc1 = nn.Linear(922, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class NN3(nn.Module):
    def __init__(self):
        super(NN3, self).__init__()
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


class NN4(nn.Module):
    def __init__(self):
        super(NN4, self).__init__()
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


class NN5(nn.Module):
    def __init__(self):
        super(NN5, self).__init__()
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
        x = self.fc6(x)
        return x

class NN6(nn.Module):
    def __init__(self):
        super(NN6, self).__init__()
        self.fc1 = nn.Linear(922, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 16)
        self.fc4 = nn.Linear(16, 8)
        self.fc5 = nn.Linear(8, 4)
        self.fc6 = nn.Linear(4, 2)
        self.fc7 = nn.Linear(2, 1)


    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x))
        x = F.relu(self.fc6(x))
        x =self.fc7(x)
        return x


class NNT(nn.Module):
    def __init__(self):
        super(NNT, self).__init__()
        self.fc1 = nn.Linear(922, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 32)
        self.fc4 = nn.Linear(32, 32)
        self.fc5 = nn.Linear(32, 16)
        self.fc6 = nn.Linear(16, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x))
        x = self.fc6(x)
        return x


#data
train_df = pd.read_pickle("train_big_1000.pkl")
validate_df = pd.read_pickle("validate_big_1000.pkl")
test_df = pd.read_pickle("test_big_1000.pkl")
train_x, train_y = X_Y_split(x_variables(train_df))
validate_x, validate_y = X_Y_split(x_variables(validate_df))
test_x, test_y = X_Y_split(x_variables(test_df))

#parameters
input_size = 922
num_classes = 1
learning_rate = 0.001
batch_size = 10_000
number_of_epochs = 100

#initiate model



# modified_train_df = train_df.drop(["DATE", "permno"], axis=1)
# target = modified_train_df["RET"].astype("float32")
# features = modified_train_df.drop("RET", axis=1).astype("float32")

# print(len(target))
# print(len(features))
# print(target)
# print(features)


# missing_values = features.isnull().sum().tolist()
# print("Missing values:\n", missing_values)
# print(sum(missing_values))


train = CustomDataset(train_x, train_y)
val = CustomDataset(validate_x, validate_y)
test = CustomDataset(test_x, test_y)

# train = TensorDataset(features, target)
train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val, batch_size=batch_size)
test_loader = DataLoader(test, batch_size=batch_size)

def train(optimizer, criterion, neural_instance):
    best_val_loss = 999999
    for epoch in tqdm(range(number_of_epochs)):
        neural_instance.train()
        for batch_id, (data, target) in enumerate(train_loader):
            data = data.to(device=device)
            target = target.to(device=device)
            scores = neural_instance(data)
            loss = criterion(scores, target)
            loss.backward()
            optimizer.step()

        # Validation
        neural_instance.eval()  # Set model to evaluation mode
        val_loss = 0.0
        with torch.no_grad():
            for batch_inputs, batch_targets in val_loader:
                batch_inputs = batch_inputs.to(device=device)
                batch_targets =batch_targets.to(device=device)
                batch_outputs = neural_instance(batch_inputs)
                val_loss += criterion(batch_outputs, batch_targets).item() * len(batch_inputs)
            val_loss /= len(val)

        # print(f'Epoch {epoch+1}/{number_of_epochs}, Validation Loss: {val_loss:.4f}')

        # Check for early stopping
        test_value = 0
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            test_value = 0
        else:
            test_value+=1
        if test_value >= 10:
            print("Validation loss stopped improving. Early stopping.")
            break


def predict1(model, device=device):
    model.eval()
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device=device)
            target = target.to(device=device)

            output = model(data)
            all_predictions.extend(output.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)

    r2 = r2_score(all_targets, all_predictions)
    print(r2)

def check_accuracy(loader, model, device=device):
    model.eval()

    predictions = []
    real_values = []

    with torch.no_grad():
        for batch in loader:
            x_data, y_data = batch
            x_data = x_data.to(device)
            y_data = y_data.to(device)

            pred = model(x_data).cpu().detach().numpy().reshape(-1)
            real = y_data.cpu().numpy().reshape(-1)

            predictions.append(pred)
            real_values.append(real)
    # print("list")
    # pprint(predictions)
    # pprint(real_values)
    predictions = np.concatenate(predictions)
    real_values = np.concatenate(real_values)
    print("np")
    pprint(predictions)
    pprint(real_values)
    ros = 1 - ((predictions - real_values) ** 2).mean() / (real_values ** 2).mean()
    r_squared = r2_score(real_values, predictions)
    return ros, r_squared, predictions

# loss and opti
criterion = nn.MSELoss(reduction="mean")
for model in [NN1().to(device=device), NN2().to(device=device), NN3().to(device=device), NN4().to(device=device), NN5().to(device=device), NN6().to(device=device), NNT().to(device=device)]:
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    train(optimizer=optimizer, criterion=criterion, neural_instance=model)
    # predict1(model=model)
    ros, r2, pred =check_accuracy(test_loader, model)
    print(ros)
    print(r2)
    pprint(pred)
    predict1(model)