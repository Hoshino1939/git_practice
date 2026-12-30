# 从卷积原理到 LeNet 训练

这里记录我学习 PyTorch 和卷积神经网络的过程。第一章用手算理解网络如何提取特征，第二章对照 LeNet-5 和 AlexNet 的结构，第三章用 FashionMNIST 训练分类模型，分析训练轮次对验证结果的影响。第四章跟着一张图片走完前向传播，再看一个批次的损失如何通过反向传播和 Adam 改变权重。第五章跟随一张照片走过 AlexNet，理解分组卷积怎样交换信息、连续卷积怎样扩大感受野，以及模型怎样学习和分类。第六章从 AlexNet 走到 VGG-16，用一张比格犬图片观察五个卷积块的实际响应。第七章从 GoogLeNet 原论文结构图出发，沿主干看九个 Inception 块、两条辅助分支和最终的分类结果，再用 FashionMNIST 的 20 轮曲线学习怎样选择权重。第八章跟踪一张短靴图片走过 ResNet-18，比较特征拼接与逐元素相加。

[学习笔记](#学习笔记) · [运行 LeNet](#运行-lenet) · [训练结果](#训练结果) · [Git 与树莓派](#git-与树莓派)

## 学习笔记

| 章节 | 从一个问题开始 | 主要内容 |
| --- | --- | --- |
| [第一章 · CNN 神经网络算法原理](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/第一章%20CNN神经网络算法原理.md) | 一个卷积核怎样计算出一张特征图？ | 前向传播、损失函数、梯度下降、填充、多通道卷积与池化 |
| [第二章 · LeNet-5 与 AlexNet](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/第二章Lenex与AlexNet原理.md) | 图片经过每一层后，尺寸和通道数怎样变化？ | 两种经典网络的层次结构、特征提取与分类 |
| [第三章 · LeNet 网络搭建与训练](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/第三章LeNet网络搭建.md) | 为什么训练到第 100 轮，保存的却是第 87 轮的模型？ | 数据划分、训练与验证循环、最优权重、曲线分析与本机提速 |
| [第四章 · LeNet 的前向传播与训练原理](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/第四章前三章总结.md) | 模型怎样给一张图片打分，又怎样从预测误差中学习？ | 特征提取、分类得分、交叉熵、反向传播与 Adam 更新 |
| [第五章 · AlexNet 算法与原理](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/第五章AlexNet算法与原理.md) | AlexNet 怎样从局部线索判断整张照片的类别？ | ReLU、局部响应归一化、重叠池化、分组卷积、感受野、训练与多视角预测 |
| [第六章 · VGG 算法原理与实战](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/第六章VGG算法原理与实战.md) | 只用 3 × 3 的卷积，为什么能看到大半张脸？ | 对比 AlexNet、五个卷积块、感受野与参数量、VGG-16 预训练模型推理 |
| [第七章 · GoogLeNet 原理与实战](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/第七章GoogLeNet原理与.md) | 四条路径都读入 192 个通道，为什么最后拼成 256 个？ | 论文结构图、四路拼接、全局平均池化、[20 轮训练曲线](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/第七章GoogLeNet原理与.md#78fashionmnist-训练实测)与 4d 参数量对照 |
| [第八章 · ResNet 原理与实战](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/第八章ResNet原理与实战.md) | 加深网络以后，怎样让新增的卷积层保留已有特征？ | ResNet-18 四组结构、网络退化、残差学习、恒等与投影捷径、层数核对 |

读代码时，可以先打开[100 轮训练程序框图](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/picture/lenet-train-100-flow.png)，从 `model_train.py` 末尾的 `__main__` 入口开始，沿着训练批次、验证批次和训练轮次三条回路往下看。

## 运行 LeNet

在仓库根目录打开终端，激活已安装 PyTorch 和 torchvision 的 Python 环境。下面的命令适用于 Windows PowerShell。

```powershell
python -m pip install numpy matplotlib pandas torchsummary
$lenetDir = "PyTorch Framework and Classic Convolutional Neural Networks/LeNet"
```

| 想做什么 | 脚本 | 运行命令 |
| --- | --- | --- |
| 查看 FashionMNIST 的 64 张样本和类别标签 | [plot.py](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/LeNet/plot.py) | `python "$lenetDir/plot.py"` |
| 检查各层输出形状和参数量 | [model.py](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/LeNet/model.py) | `python "$lenetDir/model.py"` |
| 训练模型、保存最优权重并绘制曲线 | [model_train.py](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/LeNet/model_train.py) | `python "$lenetDir/model_train.py"` |

从仓库根目录运行时，`plot.py` 和 `model_train.py` 会先检查 `./data/` 下的 FashionMNIST 数据。仓库已包含这套数据，文件完整时直接读取，缺失时才尝试下载。可视化脚本把图片放大到 224 × 224 方便查看，训练脚本使用原始的 **28 × 28 单通道图片**。

训练脚本默认运行 100 轮，可在入口处修改 `epochs=100`。程序优先使用 CUDA，不可用时使用 CPU。每次运行都会重新初始化模型，训练结束后将验证准确率最高的权重写入 `LeNet/best_model.pth`。再次训练前，记得另存需要保留的同名文件。

## 训练结果

将 FashionMNIST 的 60,000 张训练图片随机划分为 48,000 张训练样本和 12,000 张验证样本。每批最多 128 张，使用 Adam 优化器，学习率为 0.001。

| 训练轮数 | 最后一轮验证准确率 | 最高验证准确率 | 最佳轮次 | 曲线 |
| ---: | ---: | ---: | ---: | --- |
| 20 | 87.05% | 87.05% | 第 20 轮 | [损失](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/picture/lenet-20-loss.png) · [准确率](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/picture/lenet-20-accuracy.png) |
| 50 | 88.56% | 88.82% | 第 49 轮 | [查看曲线](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/picture/lenet-50-curves.png) |
| 100 | 89.34% | **89.80%** | **第 87 轮** | [查看曲线](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/picture/lenet-100-curves.png) |

![LeNet 训练 100 轮的损失和准确率曲线，下排放大第 71 至 100 轮](PyTorch%20Framework%20and%20Classic%20Convolutional%20Neural%20Networks/picture/lenet-100-curves.png)

在 100 轮实验中，第 87 轮的验证准确率最高，第 90 轮的验证损失最低。脚本按验证准确率选择权重，因此保留了第 87 轮的模型。

三次训练独立运行，初始权重和数据划分可能不同。表中记录的是验证集表现，独立测试集的结果尚未记录。第三章 3.9 节还比较了同一次训练中第 20、50、100 轮的表现。

## Git 与树莓派

- [Git 学习笔记](hello.md) 结合实际提交记录，梳理暂存、分支合并、撤销、远程同步和冲突处理。
- [从 Windows 远程使用树莓派](Raspberry%20Pi/Raspberry_Pi.md) 记录局域网 SSH、跨网络访问、USB 摄像头取帧和声卡录音回放。

## 课程来源

PyTorch 与 CNN 部分的学习笔记参考了 [B 站课程视频（BV1e34y1M7wR）](https://www.bilibili.com/video/BV1e34y1M7wR/?p=9)，并补充了个人推导、代码调试记录与本机实验结果。
