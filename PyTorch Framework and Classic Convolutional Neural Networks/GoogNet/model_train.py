from pathlib import Path
from torchvision import transforms
import torch
from torchvision.datasets import FashionMNIST
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt
from model import GoogLeNet, Inception
import torch.nn as nn
import copy
import time
import pandas as pd

def train_val_data_process():
    train_data = FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
)

    train_data, val_data = Data.random_split(
        train_data,
        [round(0.8 * len(train_data)), round(0.2 * len(train_data))]
    )

    train_dataloader = Data.DataLoader(
        dataset=train_data,
        batch_size=32,
        shuffle=True,
        num_workers=0
    )

    val_dataloader = Data.DataLoader(
        dataset=val_data,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    return train_dataloader, val_dataloader

def train_model_process(model, train_dataloader, val_dataloader, epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("训练设备", torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001) #优化器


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


        model.eval()
        for step, (b_x, b_y) in enumerate(val_dataloader):
            #将特征值放入训练设备中
            b_x = b_x.to(device)
            #将标签值放入训练设备中
            b_y = b_y.to(device)
            #前向传播过程，输为一个batch，输出为一个batch中对应的预测
            with torch.no_grad():
                outputs = model(b_x)
                loss = criterion(outputs, b_y)
            #查找你每行中最大值的索引，返回一个一维张量，里面存放的是每行最大值的索引
            pre_lab = torch.argmax(outputs, dim=1)


            #对损失函数累加
            val_loss += loss.detach() * b_x.size(0)
            #如果预测正确，对正确率进行累加
            val_corrects += torch.sum(pre_lab == b_y)
            #计算验证集样本数量
            val_num += b_x.size(0)

        #计算并保存每一次迭代的训练集损失函数
        train_loss_all.append(train_loss.item() / train_num)
        #计算并保存每一次迭代的训练集正确率
        train_acc_all.append(train_corrects.double().item() / train_num)
        #计算并保存每一次迭代的验证集损失函数
        val_loss_all.append(val_loss.item() / val_num)
        #计算并保存每一次迭代的验证集正确率
        val_acc_all.append(val_corrects.double().item() / val_num)

        print('{} Train Loss: {:.4f} Acc: {:.4f}'.format(epoch, train_loss_all[-1], train_acc_all[-1]))
        print('{} Val Loss: {:.4f} Acc: {:.4f}'.format(epoch, val_loss_all[-1], val_acc_all[-1]))

        print(f"本轮耗时 {time.perf_counter() - epoch_start:.2f} 秒")

        if val_acc_all[-1] > best_acc:
            #保存当前的最高准确率
            best_acc = val_acc_all[-1]
            best_model_wts = copy.deepcopy(model.state_dict())

    #计算耗时
    time_used = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(time_used // 60, time_used % 60))

    #选择最优参数
    #加载最高准确率下的模型参数
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), Path(__file__).with_name("best_model.pth"))


    train_process = pd.DataFrame(data={"epoch": range(epochs),
                                        "train_loss_all": train_loss_all,
                                        "val_loss_all": val_loss_all,
                                        "train_acc_all": train_acc_all,
                                        "val_acc_all": val_acc_all})

    return train_process


def matplot_acc_loss(train_process):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_process["epoch"], train_process.train_loss_all, 'ro-', label='train_loss')
    plt.plot(train_process["epoch"], train_process.val_loss_all, 'bs-', label='val_loss')
    plt.legend()
    plt.xlabel('epoch')
    plt.ylabel('loss')


    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_process["epoch"], train_process.train_acc_all, 'ro-', label='train_acc')
    plt.plot(train_process["epoch"], train_process.val_acc_all, 'bs-', label='val_acc')
    plt.legend()
    plt.xlabel('epoch')
    plt.ylabel('acc')
    plt.legend()
    plt.show()



if __name__ == "__main__":
    #将模型实例化
    model = GoogLeNet(Inception)
    train_dataloader, val_dataloader = train_val_data_process()
    train_process = train_model_process(model, train_dataloader, val_dataloader, epochs=20)
    matplot_acc_loss(train_process)