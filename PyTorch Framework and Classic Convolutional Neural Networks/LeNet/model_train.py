import torch
from torchvision.datasets import FashionMNIST
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt
from model import LeNet
import torch.nn as nn
import copy
import time

def train_val_data_process():
    train_data = FashionMNIST(
        root='./data',
        train=True,
        transform=transforms.Compose([
            transforms.Resize(size=28),
            transforms.ToTensor()
        ]),
        download=True
    )

    train_data, val_data = Data.random_split(
        train_data,
        [round(0.8 * len(train_data)), round(0.2 * len(train_data))]
    )

    train_dataloader = Data.DataLoader(
        dataset=train_data,
        batch_size=128,
        shuffle=True,
        num_workers=8
    )

    val_dataloader = Data.DataLoader(
        dataset=val_data,
        batch_size=128,
        shuffle=True,
        num_workers=8
    )

    return train_dataloader, val_dataloader

def train_model_process(model, train_dataloader, val_dataloader, epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001) #优化器


    criterion = nn.CrossEntropyLoss() #损失函数

    model = model.to(device)

    best_model_wts = copy.deepcopy(model.state_dict())

    best_acc = 0.0

    train_loss_list = []
    val_loss_list = []
    val_acc_list = []
    since = time.time()
