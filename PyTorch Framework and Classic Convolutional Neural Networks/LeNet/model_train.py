import torch
from torchvision.datasets import FashionMNIST
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt
from model import LeNet
import torch.nn as nn
import copy
import time

def train_val_data_process():
    # FashionMNIST 原图已是 28×28，整套数据只转换一次，约占 180 MiB 内存。
    raw = FashionMNIST(root='./data', train=True, download=True)
    images = raw.data.unsqueeze(1).float().div_(255)
    train_data = Data.TensorDataset(images, raw.targets)

    train_data, val_data = Data.random_split(
        train_data,
        [round(0.8 * len(train_data)), round(0.2 * len(train_data))]
    )

    train_dataloader = Data.DataLoader(
        dataset=train_data,
        batch_size=128,
        shuffle=True,
        num_workers=0
    )

    val_dataloader = Data.DataLoader(
        dataset=val_data,
        batch_size=128,
        shuffle=False,
        num_workers=0
    )

    return train_dataloader, val_dataloader

def train_model_process(model, train_dataloader, val_dataloader, epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("训练设备", torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001) #优化器


    criterion = nn.CrossEntropyLoss() #损失函数


    best_model_wts = copy.deepcopy(model.state_dict())

    best_acc = -1.0

    train_loss_all = []
    train_acc_all = []
    val_loss_all = []
    val_acc_all = []
    since = time.time()


    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        print("Epoch {}/{}".format(epoch, epochs - 1))
        print("-" * 10)

        #初始化参数
        #训练集损失函数
        train_loss = 0.0
        #训练集正确率
        train_corrects = 0
        #验证集损失函数
        val_loss = 0.0
        #验证集正确率
        val_corrects = 0
        #训练集样本数量
        train_num = 0
        #验证集样本数量
        val_num = 0

        model.train()
        #对每个mini-batch进行训练和计算
        for step, (b_x, b_y) in enumerate(train_dataloader):
            #将特征值放入训练设备中
            b_x = b_x.to(device)
            #将标签值放入训练设备中
            b_y = b_y.to(device)
            #前向传播过程，输为一个batch，输出为一个batch中对应的预测
            outputs = model(b_x)
            #查找你每行中最大值的索引，返回一个一维张量，里面存放的是每行最大值的索引
            pre_lab = torch.argmax(outputs, dim=1)
            #计算一个batch的损失函数
            loss = criterion(outputs, b_y)

            #将梯度初始化为0
            optimizer.zero_grad()
            #反向传播
            loss.backward()
            #更新参数
            optimizer.step()
            #对损失函数累加
            train_loss += loss.detach() * b_x.size(0)
            #如果预测正确，对正确率进行累加
            train_corrects += torch.sum(pre_lab == b_y)
            #计算训练集样本数量
            train_num += b_x.size(0)
