# 第三章　用 PyTorch 搭建、训练和评估 LeNet

[第二章](第二章Lenex与AlexNet原理.md)推导了网络尺寸。这一章对照练习仓库的四个文件，跟踪一批 FashionMNIST 图片怎样从灰度值变成类别得分，又怎样用真实标签更新 61,706 个参数。

[模型](#31-lenet-的网络结构与参数) · [前向传播](#32-模型创建与前向传播) · [看样本](#33-fashionmnist-数据读取与可视化) · [训练准备](#34-训练数据划分与训练初始化) · [批次更新](#35-从一个批次到一轮训练) · [验证与保存](#36-验证与模型保存) · [曲线](#37-训练记录与曲线分析) · [速度](#38-本机训练速度优化) · [轮次对照](#39-训练轮次对照)

**先分清三个数字。** 图片宽高是 28 × 28，训练批量是 128，脚本默认训练 100 轮。`plot.py` 中的 224 × 224 和 64 张只用于展示。3.7 与 3.9 保留了三次独立训练的历史记录。

## 程序总览

![当前训练脚本从创建模型到完成 100 轮训练，每轮先训练 375 批再验证 94 批](picture/lenet-train-100-flow.png)

*图 3-0　从上往下读 [model_train.py](LeNet/model_train.py)。蓝色回路更新参数，绿色回路只评估，最右侧回路进入下一轮。*

直接运行脚本时，Python 从上到下执行导入和函数定义。到第 190 行的入口后，第 192 行创建模型，第 193 行划分数据，第 194 行调用训练函数。函数返回后，第 195 行才绘图。

- **跟一批图片。** 第 83 行读入训练批次，第 89 行 `model(b_x)` 把 `[128, 1, 28, 28]` 变为 `[128, 10]`。第 93 行计算损失，第 96、98、100 行清梯度、求梯度、更新参数。下一批用新权重。
- **跟一轮训练。** 375 次更新后，第 109 行切到评估模式，固定这组权重验证 94 批。第 131～137 行记录本轮指标。若验证准确率创新高，第 147 行复制当前参数。
- **跟一次完整运行。** 每次回到第 62 行，只重置本轮统计量。权重、Adam 历史、四条曲线和最佳副本都保留。100 轮结束后，第 155～156 行恢复并保存最佳权重。

旧版的 [20 轮程序图](picture/lenet-training-flow.png) 对应 3.7 的历史实验。下文代码按当前脚本分段摘录，省略部分注释、空行和打印语句。

## 3.1 LeNet 的网络结构与参数

### 3.1.1 文件分工

[model.py](LeNet/model.py) 定义网络结构。[plot.py](LeNet/plot.py) 直接从数据集取图，用真实标签标注图片，不调用模型。它可以独立运行，训练前也无需先运行它。

[model_train.py](LeNet/model_train.py) 和 [model_test.py](LeNet/model_test.py) 都通过 `from model import LeNet` 导入同一个类。训练脚本创建模型并更新参数，测试脚本重新创建模型，再加载指定的权重。**共享类定义只保证结构一致，训练得到的数值要靠权重文件传递。**

### 3.1.2 模型的初始化与调用

`LeNet` 继承 `nn.Module`。`__init__` 定义模型包含哪些层，`forward` 决定输入数据经过这些层的顺序。

![两种写法都在卷积后使用 Sigmoid，当前模型的三个全连接层直接相连](picture/lenet-activation-positions.png)

*图 3-1　上方是两种写法共有的特征提取过程。下面两行只画到最后一个得分层，数字是每张图的输出特征数。*

`class LeNet(nn.Module)` 声明继承关系。创建 `LeNet()` 时，`super(LeNet, self).__init__()` 在这里等价于 `super().__init__()`。它按方法解析顺序从 `LeNet` 之后查找初始化方法。在本例中调用的是 `nn.Module.__init__`，为登记子模块和参数做好准备。

随后，`self.c1 = nn.Conv2d(...)` 创建卷积层，并将它登记为当前模型的子模块。因此，`model.parameters()` 能找到各层的权重和偏置，`model.to(device)` 能将它们一起移到指定设备，`model.train()` 和 `model.eval()` 也能统一切换各层的运行模式。

`c1` 和 `c3` 的输入、输出通道数不同，各自保存一组权重和偏置。`nn.Sigmoid()` 没有可训练参数，每次都对传入的元素执行相同的计算，因此两次卷积后可以调用同一个 `self.sig`。

调用 `model(x)` 时，PyTorch 通过 `nn.Module.__call__` 执行 `forward`，并处理注册在模块上的钩子。`torchsummary` 就是利用前向钩子记录各层的输入和输出形状。直接调用 `model.forward(x)` 会绕过模型本身的调用机制。

训练时，PyTorch 会记录需要求导的运算。计算损失后，`loss.backward()` 沿计算图求出各参数的梯度，优化器再据此更新参数。

### 3.1.3 张量维度与各层参数

前两章用高、宽、通道数描述单张图片。当前网络按 `(N, C, H, W)` 接收一批图片，四个维度依次表示样本数、通道数、高度和宽度。64 张灰度图的输入形状为 `(64, 1, 28, 28)`。只送入一张时，仍保留批次维，形状为 `(1, 1, 28, 28)`。

**1. 二维卷积层 `nn.Conv2d`**

```python
self.c1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
self.c3 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
```

- `in_channels` 指每个普通卷积核要读几个输入通道，`out_channels` 指每个样本会得到几张输出特征图。`c1` 的 6 个输出经过池化后仍有 6 个通道，恰好对应 `c3` 的 6 个输入。
- `kernel_size=5` 表示 5 × 5 的窗口。两层都用默认步长 1。`c1` 每侧补 2 格，`c3` 省略 `padding`，即不补边。
- 两层都使用默认的偏置。权重按 `[输出通道, 输入通道, 核高, 核宽]` 排列。`c1.weight` 为 `[6, 1, 5, 5]`，加 6 个偏置，共 **156** 个参数。`c3.weight` 为 `[16, 6, 5, 5]`，加 16 个偏置，共 **2,416** 个参数。

**一张灰度图怎么会有 6 个通道？** 输入时，每个位置只有一个亮度值。`c1` 的 6 个卷积核各自观察同一块区域，分别给出一个响应值。把同一个核在各个位置的响应排成一张图，就有了一个特征通道。这 6 张图仍然描述同一件衣服，通道数由卷积核的个数决定，不受 RGB 三种颜色的限制。

**从 `c3.weight` 读到 `c3.bias`。** 在同一个输出位置，6 个通道各算一份贡献，先相加，再加这一个输出通道的偏置。16 个完整卷积核一共有 96 片二维权重，给每个样本生成 16 张输出图。`c3.bias` 的形状是 `[16]`，每个值供对应输出图的全部 10 × 10 个位置共用，也供整批样本共用。实际权重见[第一章图 1-18](picture/cnn-matrices-weights.png)。

![一个卷积核的六份通道贡献按位置相加，左上角合计 21。整张图的四个位置都加同一个偏置 2，左上角最终为 23。](picture/cnn-review-bias.png)

*图 3-1a*　为看清加法，只取输出中的 2 × 2 个位置举例。上排展示各输入通道经过对应权重计算后的贡献，实际实现可以一边计算一边累加。图中四个位置用了四次偏置，训练时只需学习一个数。

**2. 激活函数层：`nn.Sigmoid`**

`self.sig = nn.Sigmoid()` 对每个元素独立计算激活值，保持输入形状不变，可训练参数量为 0。

**3. 二维平均池化层：`nn.AvgPool2d`**

`s2` 和 `s4` 都使用 `nn.AvgPool2d(kernel_size=2, stride=2)`。每个 2 × 2 区域取一次平均值，高和宽各减半，通道数保持不变。省略步长时，平均池化默认使用窗口大小，卷积则默认使用步长 1。

经过 `s2` 后，张量从 `[N, 6, 28, 28]` 变为 `[N, 6, 14, 14]`。到了 `s4`，若一批有 32 个样本，每个样本的 16 张 10 × 10 特征图会分别缩成 5 × 5。窗口大小和步长由设计者设定，平均池化和最大池化都没有可训练参数。

**4. 展平层：`nn.Flatten`**

`nn.Flatten()` 默认从维度 1 开始，把通道、高和宽三个维度合成一个特征维，保留第 0 维的样本数。

![两个样本各有两张 2×2 的特征图。第一个样本的八个数排在第一行，第二个样本的八个数排在第二行。](picture/cnn-review-flatten.png)

*图 3-1b*　从左边的第一个样本开始读。先把绿色通道的两行接在一起，再接上紫色通道的四个数。换到第二个样本时，另起一行。

把同一条规则用到 LeNet 的最后一次池化，假设本批有 32 个样本。

- **展平前**　`[32, 16, 5, 5]` 中有 32 × 16 = 512 张二维特征图。每个样本占 16 张，一共 32 个样本。
- **展平后**　`[32, 400]` 中每行对应一个样本。第 1 张图的 25 个数排在前面，接着排第 2 张图，直到第 16 张。整批仍有 32 × 400 = 12,800 个数，数值不变，没有新增参数。

`[32, 1, 1, 400]` 也能容纳这么多数，但它保留了两个长度为 1 的维度。默认展平直接合并后三维，所以输出是二维张量。若从维度 0 开始展平，连不同样本也会排进同一条向量。

**5. 全连接层（线性层）：`nn.Linear`**

构造参数为 `nn.Linear(in_features, out_features, bias=True)`，对二维输入 `(N, in_features)` 执行加权求和并加偏置，输出 `(N, out_features)`。

- `self.f5 = nn.Linear(16 * 5 * 5, 120)`（把 `400` 写成 `16 * 5 * 5` 能清晰标明该数值来自 `16` 个通道的 `5 × 5` 特征图，参数量为 `400 × 120 + 120 = 48,120`）；
- `self.f6 = nn.Linear(120, 84)`（参数量为 `120 × 84 + 84 = 10,164`）；
- `self.f7 = nn.Linear(84, 10)`（输出 10 个类别的原始得分，参数量为 `84 × 10 + 10 = 850`）。

### 3.1.4 分类得分与 Softmax

最后一层 `f7` 输出形状为 `(N, 10)` 的原始得分（logits）。每一行对应一张图片，每一列对应一个类别。

训练时，`nn.CrossEntropyLoss()` 直接接收原始得分，内部已经包含对数 Softmax 的计算。如果提前转成概率，损失函数会把这些概率当作新的一组得分，改变损失和梯度。

预测类别时，Softmax 保持各类别得分的大小顺序，因此直接用 `torch.argmax(output, dim=1)` 就能得到每张图得分最高的类别编号。需要查看各类别的概率时，再计算 `torch.softmax(output, dim=1)`。

### 3.1.5 读懂当前模型的结构摘要

下面按 `model.py` 的实际调用顺序列出 `summary` 核心输出。先看每行中间的输出形状，再看最右边的参数量。

```text
Layer             Output Shape           Param #
Conv2d-1          [-1, 6, 28, 28]            156
Sigmoid-2         [-1, 6, 28, 28]              0
AvgPool2d-3       [-1, 6, 14, 14]              0
Conv2d-4          [-1, 16, 10, 10]         2,416
Sigmoid-5         [-1, 16, 10, 10]             0
AvgPool2d-6       [-1, 16, 5, 5]               0
Flatten-7         [-1, 400]                    0
Linear-8          [-1, 120]               48,120
Linear-9          [-1, 84]                10,164
Linear-10         [-1, 10]                   850
Total params                              61,706
```

`[-1, 6, 28, 28]` 中的 `-1` 是批次大小的占位符。一次送入 128 张图，这一层就输出 `[128, 6, 28, 28]`。每张图有 4,704 个响应值，整批共用同一套 156 个参数。

同一个 `self.sig` 被调用了两次，所以有两行 Sigmoid。最后三行都是 Linear。若按第二章示例在 `f5`、`f6` 后各加一次 Sigmoid，表中会多出两行，参数总量仍是 61,706。

![以 32 个样本为例，LeNet 在第二次池化后从四维张量展平为 32 行、每行 400 个数。右列对照课件版 AlexNet。](picture/alexnet-ch5-batch.png)

*图 3-1c*　先沿 LeNet 一列看每行开头的 32，再看展平前后的形状。右边换了网络，保留批次维的规则相同。

## 3.2 模型创建与前向传播

### 3.2.1 方法定义与作用范围

[model.py](LeNet/model.py) 中的 `self.c1 = nn.Conv2d(...)` 创建并保存卷积层，`self.c1(x)` 才会用这层的权重和偏置对输入做卷积。把创建网络和执行网络放在一起看，注意两个方法的缩进。下面保留当前文件的完整计算顺序。

```python
import torch
from torch import nn
from torchsummary import summary

class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        self.c1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
        self.sig = nn.Sigmoid()
        self.s2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.c3 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.s4 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()
        self.f5 = nn.Linear(in_features=5 * 5 * 16, out_features=120)
        self.f6 = nn.Linear(in_features=120, out_features=84)
        self.f7 = nn.Linear(in_features=84, out_features=10)

    def forward(self, x):
        x = self.sig(self.c1(x))
        x = self.s2(x)
        x = self.sig(self.c3(x))
        x = self.s4(x)
        x = self.flatten(x)
        x = self.f5(x)
        x = self.f6(x)
        x = self.f7(x)
        return x

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LeNet().to(device)
    print(summary(model, input_size=(1, 28, 28)))
```

Python 通过缩进划分代码块。以下缩进分别对应文件、类和方法中的代码。

| 代码位置 | 缩进 | 所属范围 |
| --- | --- | --- |
| `self.f7 = nn.Linear(...)` | 8 个空格 | `__init__` 的最后一条语句 |
| `def forward(self, x):` | 4 个空格 | 与 `def __init__` 对齐，两个方法都属于 `LeNet` 类 |
| `x = ...` 和 `return x` | 8 个空格 | `forward` 的方法体 |
| `if __name__ == "__main__":` | 顶格 | 已经离开 `LeNet` 类，进入文件级代码 |
| `device = ...` 和 `model = ...` | 4 个空格 | 属于上面的 `if` 语句块 |

### 3.2.2 模型实例与输入张量

调用 `model(images)` 时，PyTorch 会执行当前模型的 `forward(self, x)`。

- `self` 引用当前的模型实例。`self.c1` 访问初始化时保存在这个实例中的第一层卷积。
- `x` 是这一次传入的数据。刚进入方法时，它引用 `images`。后面每完成一次运算，局部变量 `x` 就指向该步的输出。
- `forward` 是 PyTorch 约定的方法名。`self` 是 Python 实例方法第一个形参的惯用名，`x` 可以换成 `images` 等其他合法名称。

读第一行 `x = self.sig(self.c1(x))` 时，先看最内层的括号。把它拆开，就能看出中间结果去了哪里。

```python
z = self.c1(x)      # 先用 C1 的权重和偏置计算卷积结果
x = self.sig(z)     # 再将每个位置的卷积结果送入 Sigmoid
```

例如某个位置的卷积结果为 0，这个位置经过 Sigmoid 后就是 0.5。接下来的 `self.s2(x)` 收到的是激活后的特征图。

Python 会先计算右侧表达式，再把结果交给左侧的变量名。因此 `x = self.c1(x)` 可以把原先的单通道输入换成六通道特征图。重新给局部变量赋值不会把外面保存的原图改成六通道。若只写 `self.c1(x)` 却不接收结果，下一行的 `x` 仍指向原来的输入。

### 3.2.3 两张灰度图的前向传播

以两张 28 × 28 的灰度图为例，输入形状为 `(2, 1, 28, 28)`。下表记录当前模型中每次赋值后 `x` 的形状。

| 右侧表达式 | 得到的形状 | 这一步发生了什么 |
| --- | --- | --- |
| `self.sig(self.c1(x))` | `(2, 6, 28, 28)` | 第一层卷积提取 6 张特征图，Sigmoid 保持形状 |
| `self.s2(x)` | `(2, 6, 14, 14)` | 每个通道分别做平均池化 |
| `self.sig(self.c3(x))` | `(2, 16, 10, 10)` | 第二层卷积综合 6 个输入通道，产生 16 个输出通道，再激活 |
| `self.s4(x)` | `(2, 16, 5, 5)` | 每张特征图缩小到 5 × 5 |
| `self.flatten(x)` | `(2, 400)` | 每张图独立展开，16 × 5 × 5 = 400 |
| `self.f5(x)` | `(2, 120)` | 每个样本的 400 个特征映射为 120 个 |
| `self.f6(x)` | `(2, 84)` | 每个样本保留 84 个输出特征 |
| `self.f7(x)` | `(2, 10)` | 每个样本得到 10 个类别的原始分数 |

`return x` 把最后的两行分数交给调用者。两张图合计有 800 个池化结果，但 `f5` 的 `in_features` 仍是 400，因为同一个全连接层分别处理每张图。第一维的 2 始终表示样本数。

**激活函数位置对计算结果的影响**

对照图 3-1。当前模型只在 `c1` 和 `c3` 后使用 Sigmoid。`f5`、`f6` 和 `f7` 之间没有激活函数，这会直接改变分类器能表达的函数。

例如，第一层计算 `u = 2x + 1`，第二层计算 `v = 3u − 4`，代入可得 `v = 6x − 1`。同理，当前模型连续的三个全连接层在数学上可以合成一次仿射变换，前面两次卷积后的非线性仍然保留。

如果在两层之间加入 Sigmoid，结果就变成 `v = 3σ(2x + 1) − 4`，一般无法再合成一次仿射变换。这也是仅凭参数量和输出形状无法判断两个模型是否等价的原因。

### 3.2.4 程序入口与执行顺序

Python 执行到 `def forward(self, x):` 时，会定义这个方法。只有模型收到输入并被调用时，方法体里的卷积、池化等计算才会开始。直接运行这份文件时，先要看类定义结束后的入口判断 `if __name__ == "__main__":`。`__name__` 是 Python 为当前模块设置的名称。`==` 判断这个名称是否等于字符串 `"__main__"`。

- 直接运行 `python model.py` 时，`__name__` 等于 `"__main__"`，会选择设备、创建模型并打印结构摘要。
- 训练脚本执行 `from model import LeNet` 时，Python 按模块搜索路径找到同目录的 `model.py`。这次模块名为 `"model"`，会执行顶层导入和类定义，跳过入口中的自检。

### 3.2.5 设备选择与模型创建

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LeNet().to(device)
```

条件表达式的顺序为 `条件成立时的值 if 条件 else 条件不成立时的值`。这里根据 CUDA 是否可用选择设备。

拆成普通的 `if / else` 后，两行代码的执行顺序就清楚了。

```python
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model = LeNet()
model = model.to(device)
```

1. `torch.cuda.is_available()` 检查当前 PyTorch 环境能否使用 CUDA，返回布尔值。
2. `torch.device(...)` 创建描述目标设备的对象。这时只选好了计算位置，还没有创建网络。
3. `LeNet()` 创建实例，调用 `__init__`，建立卷积层和全连接层等组件。
4. `.to(device)` 将模型注册的参数和缓冲区移到目标设备，并返回这个模型本身。之后输入张量也要放在与模型匹配的设备上。

### 3.2.6 模拟输入与运行结果

`LeNet().to(device)` 完成模型创建和设备选择。接下来，当前文件执行以下语句。

```python
print(summary(model, input_size=(1, 28, 28)))
```

`input_size` 只描述单张图片的通道数、高和宽。`torchsummary` 根据这个形状生成一批随机张量并调用模型，所以没有手动传入图片，也能看到各层的输出形状。`summary()` 本身会打印统计表，外层的 `print` 还会打印它的返回值 `None`。

本次结构统计见 3.1.5。若要指定确切批量，可以在创建好 `model` 的同一个环境中执行下面这段检查。

```python
with torch.no_grad():
    images = torch.zeros(4, 1, 28, 28, device=device)
    outputs = model(images)
print(outputs.shape)  # torch.Size([4, 10])
print(sum(p.numel() for p in model.parameters() if p.requires_grad))  # 61706
```

这里只能确认输入形状、输出形状和参数量。接下来先看真实图片和标签，再进入训练。

## 3.3 FashionMNIST 数据读取与可视化

[plot.py](LeNet/plot.py) 从训练集中取出一批真实样本，将 64 张图片排成 4 行 16 列。每张图片上方的名称由样本标签查表得到。整个过程没有调用模型，因此这些名称表示数据集提供的真实类别。

### 3.3.1 模块与别名

```python
from torchvision.datasets import FashionMNIST
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt
```

`FashionMNIST` 是数据集类，`train_data` 是用这个类创建的数据集对象。`transforms` 处理每一张图片，`Data.DataLoader` 把多张图和标签组成批次。`Data` 是 `torch.utils.data` 的别名。最后用 NumPy 处理数组，用 Matplotlib 画图。

### 3.3.2 单张图片的读取与预处理

```python
train_data = FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=transforms.Compose([
        transforms.Resize(size=224),
        transforms.ToTensor()
    ])
)
```

- `root='./data'` 指向运行程序时工作目录下的 `data` 文件夹。从 `git_practice` 启动时，对应的就是 `git_practice/data`。
- `train=True` 选择 60,000 张训练样本。这里的 `train` 用来选择数据集划分，执行这一行不会训练模型。
- `download=True` 允许下载缺失的数据。已有完整数据时会复用本地文件。

`train_data` 支持按下标取样。执行 `image, label = train_data[0]`，取出的就是第 0 张图片和它的数字标签。**取样时**才会按 `Compose` 列表的顺序处理这张图片。

| 操作 | 图片的变化 |
| --- | --- |
| 读取原图 | 得到一张 28 × 28 的灰度图 |
| `Resize(size=224)` | 将短边缩放到 224，保持宽高比。原图是正方形，所以得到 224 × 224 |
| `ToTensor()` | 得到形状为 `[1, 224, 224]` 的张量，灰度值由 0 到 255 缩放到 0 到 1 |

形状中的第一个 `1` 表示灰度通道。放大图片只改变高和宽，通道数和类别标签保持不变。

**为什么不能把放大的图直接送入当前分类器？** 28 像素的边长依次变为 28 → 14 → 10 → 5，展平后是 16 × 5 × 5 = 400 个数。换成 224 像素，边长变为 224 → 112 → 108 → 54，展平后有 16 × 54 × 54 = 46,656 个数，和 `f5` 的 400 个输入对不上。训练脚本直接从原始 28 × 28 图像取数。

### 3.3.3 批次大小与样本顺序

```python
train_loader = Data.DataLoader(
    dataset=train_data,
    batch_size=64,
    shuffle=True,
    num_workers=0
)
```

`dataset` 指定从哪里取样，`batch_size` 指定每批取多少个样本。一次遍历有 937 个完整批次，最后剩下 32 张。默认保留最后一批，所以 `len(train_loader)` 是 **938**，而 `len(train_data)` 是 **60,000**。

`shuffle=True` 打乱取样的索引顺序。每个索引同时对应一张图片和它的标签，所以每次取出的第一张图可能不同，图片与标签仍一一对应。

`num_workers=0` 表示由当前主进程加载数据，不额外启动加载子进程。这个参数与是否使用独显计算无关。

### 3.3.4 批次解包与张量维度变化

```python
for step, (b_x, b_y) in enumerate(train_loader):
    if step > 0:
        break

    batch_x = b_x.squeeze().numpy()
    batch_y = b_y.numpy()
    class_label = train_data.classes
    print(class_label)
```

`train_loader` 每次返回一对数据 `(图片批次, 标签批次)`。`enumerate` 在外面加上从 0 开始的批次编号，Python 再按照左边的括号把三个值分别赋给 `step`、`b_x` 和 `b_y`。这种写法叫作**解包**。

| 循环过程 | 实际执行的操作 |
| --- | --- |
| `step == 0` | 取到第一批，把图片和标签转换后存入 `batch_x`、`batch_y` |
| `step == 1` | 已取到第二批，刚进入循环体就执行 `break`，没有覆盖上一批保存的数组 |

所以在循环结束后调试时，`b_x` 已经指向第二批，画图用的 `batch_x` 仍然保存第一批。如果只想取一批，也可以用 `b_x, b_y = next(iter(train_loader))` 直接取出，再执行相同的转换。

| 表达式 | 形状 | 含义 |
| --- | --- | --- |
| `b_x` | `[64, 1, 224, 224]` | 批次大小、通道数、高、宽 |
| `b_x.squeeze()` | `[64, 224, 224]` | 去掉长度为 1 的灰度通道维 |
| `batch_x` | `(64, 224, 224)` | `.numpy()` 转成 NumPy 数组，形状保持不变 |
| `batch_x[0, :, :]` | `(224, 224)` | 取第 0 张图片的所有行、所有列 |
| `batch_y` | `(64,)` | 每张图片对应一个整数类别编号 |

`squeeze()` 默认移除所有长度为 1 的维度。这一批只有通道维满足条件。如果一次只取一张图片，批次维也会被移除。写成 `b_x.squeeze(1)` 可以只去掉下标为 1 的通道维，保留批次维。

### 3.3.5 图片与类别名称的对应关系

```python
plt.figure(figsize=(12, 5))
for ii in np.arange(len(batch_y)):
    plt.subplot(4, 16, ii + 1)
    plt.imshow(batch_x[ii, :, :], cmap=plt.cm.gray)
    plt.title(class_label[batch_y[ii]], size=10)
    plt.axis("off")
    plt.subplots_adjust(wspace=0.05)
plt.show()
```

`plt.figure` 创建宽 12 英寸、高 5 英寸的画布。`np.arange(len(batch_y))` 生成 0 到 63 的整数，每个 `ii` 同时索引一张图片和它的标签。

以 `ii = 0` 为例，假设第一张图片的标签是 9。

1. `plt.subplot(4, 16, 1)` 选中 4 行 16 列中的第一个位置。数组下标从 0 开始，子图位置从 1 开始，所以要加 1。
2. `plt.imshow(batch_x[0, :, :], cmap=plt.cm.gray)` 取出第一张图片，用灰度显示。
3. `batch_y[0]` 取出数字 9，再用 `class_label[9]` 查到 `Ankle boot`（短靴）。`plt.title` 把这个名称写在图片上方，字号为 10。
4. `plt.axis("off")` 隐藏坐标轴，`wspace=0.05` 控制子图间的水平间距。循环结束后，`plt.show()` 显示整张图。

这也解释了为什么 `print(class_label)` 只打印 10 个名称，画布上却有 64 张图。**`class_label` 是整个数据集共用的类别名称表，`batch_y` 才是这一批 64 张图各自的类别编号。** 同一个编号可以出现多次。

## 3.4 训练数据划分与训练初始化

[model_train.py](LeNet/model_train.py) 开始训练前做两件事。`train_val_data_process()` 把图片和标签分成两套加载器。`train_model_process(...)` 在进入轮次循环前配置设备、损失函数、优化器和记录变量。

![从六万张官方训练数据中分出四万八千张训练图和一万二千张验证图，另一万张测试图单独读取](picture/lenet-splits.png)

*图 3-2　左侧两组来自同一份官方训练数据，训练开始前随机划分一次。右侧是官方测试集，训练脚本不读取。*

### 3.4.1 从入口找到数据和模型

第 192 行先创建 `LeNet()`，第 193 行才调用数据准备函数。生成初始权重、随机划分数据和打乱批次都可能使用随机数。复现实验时，即使种子相同，也要留意这些操作的顺序。

训练脚本用 `torch` 管理设备和梯度，`torch.nn` 提供交叉熵，`copy` 负责备份最佳权重，`Path` 定位保存目录，`time` 计时，`pandas` 把各轮记录整理成表格。

### 3.4.2 从原始图片到两个互不重叠的子集

```python
raw = FashionMNIST(root='./data', train=True, download=True)
images = raw.data.unsqueeze(1).float().div_(255)
train_data = Data.TensorDataset(images, raw.targets)

train_data, val_data = Data.random_split(
    train_data,
    [round(0.8 * len(train_data)), round(0.2 * len(train_data))]
)
```

`raw.data` 的形状为 `[60000, 28, 28]`。`unsqueeze(1)` 插入灰度通道维，`float().div_(255)` 把像素从 0～255 映射到 0～1。现在图片形状为 `[60000, 1, 28, 28]`，`raw.targets` 保存 60,000 个类别编号。

`TensorDataset` 让第 i 张图和第 i 个标签成为一对。`random_split` 把这些样本对随机分到两个子集，训练集 48,000 张，验证集 12,000 张。赋值后变量 `train_data` 指向训练子集。后续每一轮只改变训练样本的读取顺序，验证集的成员保持不变。

### 3.4.3 两个加载器与末批大小

```python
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
```

两个加载器都用主进程取数据，批量上限都是 128。训练时 `shuffle=True`，验证时 `shuffle=False`。函数最后返回 `train_dataloader, val_dataloader`。

- **训练集**刚好分为 375 批，每批图片形状都是 `[128, 1, 28, 28]`，标签形状是 `[128]`。
- **验证集**有 93 个满批和 1 个尾批。因为 12,000 − 93 × 128 = 96，最后一批图片形状变为 `[96, 1, 28, 28]`，标签也只剩 96 个。

最后一批的例子会在 3.6.2 解释为什么统计整轮损失要乘以实际批量。

### 3.4.4 优化器、交叉熵损失与设备迁移顺序

```python
def train_model_process(model, train_dataloader, val_dataloader, epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("训练设备", torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001) #优化器

    criterion = nn.CrossEntropyLoss() #损失函数
```

`model.to(device)` 先把模型移到目标设备，再让 Adam 接收参与训练的参数。`model.parameters()` 提供 5 层的权重和偏置共 10 个张量，里面一共有 61,706 个可学习的数。

**优化器保存什么？** 普通梯度下降直接使用当前梯度。Adam 为每个参数分别维护梯度和梯度平方的指数移动平均。前者保留符号，后者用于调节步幅。`lr=0.001` 给出基础学习率，实际更新量还要结合这两份记录。创建优化器时，模型尚未学习任何图片。

**损失函数接收什么？** 一批原始得分 `outputs` 的形状为 `[N, 10]`。真实标签 `b_y` 的形状为 `[N]`，每个整数从 0 到 9，指向这一行应当关注的列。沿用第二章的记号，单张损失和整批损失分别为

$$
\ell=\ln\left(\sum_{j=0}^{9}e^{z_j}\right)-z_y,\qquad
L=\frac1N\sum_{i=1}^N\ell_i.
$$

把类别数临时缩到 3，代入第二章的 [3, 1, 0]。三项共用 $\ln(e^3+e^1+e^0)\approx3.1698$。标签若为 0，就减去第 0 列的 3，损失约为 **0.1698**。标签换成 1 或 2，损失分别约为 **2.1698**、**3.1698**。

准确率只要知道第一名是谁，交叉熵还需要知道真实类别与其他类别的分差。传给 `criterion` 的是所有列的得分和真实标签。

### 3.4.5 最优参数深拷贝、记录列表与计时起点

```python
    best_model_wts = copy.deepcopy(model.state_dict())

    best_acc = -1.0

    train_loss_all = []
    train_acc_all = []
    val_loss_all = []
    val_acc_all = []
    since = time.time()
```

**最佳权重和当前权重需要分开保存。** `model.state_dict()` 返回的字典里，张量仍与当前模型共享存储。把这个字典直接赋给变量，下一批更新时里面的数值也会变化。`copy.deepcopy(...)` 会复制出独立的张量，让验证最好的那一轮保留下来。

准确率取值在 0 和 1 之间。初始 `best_acc = -1.0`，所以即使首轮验证准确率为零，也能建立第一份有效记录。后续只在超过历史最高值时替换副本。

四个空列表按轮次记录训练损失、训练准确率、验证损失和验证准确率。`since` 记录进入轮次循环前的时刻，供最后计算累计用时。

## 3.5 从一个批次到一轮训练

### 3.5.1 入口、轮次和缩进

先把文件末尾入口中的四条语句连起来看。`Lenet` 是本次创建的模型实例，`train_process` 是训练结束后返回的指标表。

```python
if __name__ == "__main__":
    Lenet = LeNet()
    train_dataloader, val_dataloader = train_val_data_process()
    train_process = train_model_process(Lenet, train_dataloader, val_dataloader, epochs=100)
    matplot_acc_loss(train_process)
```

`epochs=100` 传入函数形参 `epochs`，`range(epochs)` 依次产生 0～99。因此日志中的 `Epoch 0/99` 表示第 1 轮，`Epoch 99/99` 表示第 100 轮。循环、进度打印和生成指标表都使用同一个形参，写成未定义的 `num_epochs` 会触发 `NameError`。

下面截取外层循环开头。每轮重新初始化六个统计量，模型、优化器和历史列表则在循环外创建。

```python
for epoch in range(epochs):
    epoch_start = time.perf_counter()
    print("Epoch {}/{}".format(epoch, epochs - 1))
    print("-" * 10)

    train_loss = 0.0
    train_corrects = 0
    val_loss = 0.0
    val_corrects = 0
    train_num = 0
    val_num = 0
```

`epoch` 是轮次下标，`step` 是当前加载器里的批次下标。验证时也有 `step`，但不会更新权重。按当前设置，100 轮共执行 100 × 375 = **37,500 次参数更新**。

```text
train_model_process
├─ 开始前建立优化器、最优权重副本和四个历史列表
├─ 每轮执行一次
│  ├─ 将本轮的损失总和、正确数、样本数清零
│  ├─ 遍历 375 个训练批次，逐批更新参数
│  ├─ 遍历 94 个验证批次，只统计结果
│  ├─ 给四个历史列表各追加一个数
│  └─ 比较验证准确率，必要时复制当前权重
└─ 所有轮次结束后加载最优权重、保存文件并返回表格
```

**沿缩进检查执行次数。** 若只有打印语句留在 `for epoch` 里面，就算打印了 100 个轮次，也只训练一遍。若把 `append` 放进验证批次循环，则每轮会追加 94 个值。正确的结果是四个列表各有 100 个元素。

### 3.5.2 从图片得到预测类别

```python
model.train()
for step, (b_x, b_y) in enumerate(train_dataloader):
    b_x = b_x.to(device)
    b_y = b_y.to(device)
    outputs = model(b_x)
    pre_lab = torch.argmax(outputs, dim=1)
    loss = criterion(outputs, b_y)
```

完整批次中，`b_x` 的形状为 `[128, 1, 28, 28]`，`b_y` 的形状为 `[128]`。两者分别是图片和真实类别编号，经过 `.to(device)` 后与模型位于同一设备。前向传播得到 `[128, 10]` 的 `outputs`，每行对应一张图，每列对应一个类别。

沿用 3.4.4 的三分类例子，把实际的 10 列缩减为 3 列，观察 `dim=1` 沿哪个方向查找最大值。

| 样本 | 类别 0 得分 | 类别 1 得分 | 类别 2 得分 | 最大值所在列 | 真实标签 | 是否正确 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A | 3 | 1 | 0 | 0 | 0 | 是 |
| B | 0 | 2 | 1 | 1 | 2 | 否 |
| C | −1 | 0 | 4 | 2 | 2 | 是 |

`torch.argmax(outputs, dim=1)` 沿每一行找出得分最高的列，得到 `[0, 1, 2]`。与标签 `[0, 2, 2]` 逐项比较得到 `[True, False, True]`，求和为 2，批次准确率为 2/3 ≈ 66.67%。

同一份输出有两种用途。统计准确率时只需知道哪一列最大，Softmax 保留得分的大小顺序，可以直接取最大值下标。计算交叉熵时要保留全部得分，才能衡量模型给真实类别分配了多少概率。因此传给 `criterion` 的是 `outputs` 和 `b_y`。

### 3.5.3 梯度清零、反向传播和更新参数

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
train_loss += loss.detach() * b_x.size(0)
train_corrects += torch.sum(pre_lab == b_y)
train_num += b_x.size(0)
```

这段代码接在 3.5.2 的训练批次循环内部。前三行完成一次更新，后三行累计指标。

| 语句 | 执行后的变化 |
| --- | --- |
| `optimizer.zero_grad()` | 清除上一个批次保留的参数梯度，权重和 Adam 的历史统计量仍保留 |
| `loss.backward()` | 从当前批次的平均损失沿计算图反向求导，把梯度累积到相应参数的 `.grad` 中 |
| `optimizer.step()` | Adam 根据本批梯度、历史统计量和学习率更新参数，下一个批次使用更新后的权重 |

例如某个权重上批留下梯度 0.3，本批求出的梯度为 −0.1。如果没有清空，反向传播后会累积成 0.2，连方向都与本批梯度相反。本例每批更新一次，因此每次求导前先清空梯度。

> **注意统计时刻。** 代码在 `step()` 后累计正确数，但 `pre_lab` 和 `loss` 都来自更新前的预测。更新参数不会自动重算这两个值。3.7.3 会用这一点分析首轮的训练与验证差距。

## 3.6 验证与模型保存

### 3.6.1 验证阶段仍然需要前向传播

```python
model.eval()
for step, (b_x, b_y) in enumerate(val_dataloader):
    b_x = b_x.to(device)
    b_y = b_y.to(device)
    with torch.no_grad():
        outputs = model(b_x)
        loss = criterion(outputs, b_y)
    pre_lab = torch.argmax(outputs, dim=1)

    val_loss += loss.detach() * b_x.size(0)
    val_corrects += torch.sum(pre_lab == b_y)
    val_num += b_x.size(0)
```

`model.eval()` 将网络切换到评估模式，影响 Dropout、BatchNorm 等层的行为。本章 LeNet 没有这两类层。`torch.no_grad()` 关闭作用范围内的梯度记录，减少存储计算图的开销。验证阶段也没有执行 `backward()` 或 `step()`，所以全部验证批次使用同一组参数。

初稿曾漏写验证循环中的 `loss = criterion(outputs, b_y)`。Python 的循环不会建立独立的变量作用域，训练结束后 `loss` 仍保存着最后一个训练批次的值。漏算时程序可能照常输出数字，却会把这一批训练损失重复累计到整个验证集。每次得到验证输出后都要用本批真实标签重新计算损失。

### 3.6.2 为什么要乘以 b_x.size(0)

默认交叉熵给出当前批次的平均损失。设第 k 批有 nₖ 张图，平均损失为 Lₖ，那么这一批的损失总和为 nₖLₖ。整轮平均损失为 **Σ(nₖLₖ) / Σnₖ**，整轮准确率为 **预测正确总数 / 实际样本总数**。

用验证集最后两批的实际大小举例。表中的损失与正确数为演算设定。

| 批次 | 样本数 | 平均损失 | 损失总和 | 正确数 |
| --- | ---: | ---: | ---: | ---: |
| 第 93 批 | 128 | 0.25 | 32 | 112 |
| 第 94 批 | 96 | 0.50 | 48 | 72 |
| 合计 | 224 | — | 80 | 184 |

若直接平均两个批次，得到 (0.25 + 0.50) / 2 = 0.375，较小的一批所占权重过大。按图片统计得到 80 / 224 ≈ **0.3571**，准确率为 184 / 224 ≈ **82.14%**。整轮验证按同样的方法累计 94 批，分母为 12,000。

```python
train_loss_all.append(train_loss.item() / train_num)
train_acc_all.append(train_corrects.double().item() / train_num)
val_loss_all.append(val_loss.item() / val_num)
val_acc_all.append(val_corrects.double().item() / val_num)
```

`loss.detach()` 让统计用的张量脱离计算图，同时保留在原设备上。每轮结束才用 `.item()` 取出 Python 数值。这样既不会让历史列表保留整轮的计算图，也减少了逐批等待 GPU 返回损失值的次数。

### 3.6.3 保存哪一轮的模型

```python
if val_acc_all[-1] > best_acc:
    best_acc = val_acc_all[-1]
    best_model_wts = copy.deepcopy(model.state_dict())
```

`val_acc_all[-1]` 取出刚追加的验证准确率。假如连续三轮分别得到 85%、87%、86%，第二轮会刷新纪录，第三轮仍保留第二轮的副本。条件使用严格大于号，如果后来再得到 87%，仍保留先达到该准确率的那一轮。

```python
model.load_state_dict(best_model_wts)
torch.save(model.state_dict(), Path(__file__).with_name("best_model.pth"))
```

循环内更新的是内存中的独立副本。全部训练结束后，`load_state_dict` 恢复最佳参数，`torch.save` 将它们写入脚本同目录的 `best_model.pth`。再次保存会覆盖同名文件。这个文件不包含四条曲线或 Adam 的历史记录，仅加载它无法原样恢复训练进度。

**训练与测试之间还有一个文件选择。** [model_test.py](LeNet/model_test.py) 默认加载 `best_model50.pth`。刚运行训练脚本生成的是 `best_model.pth`，两个文件名不同。判断某个测试结果对应哪次实验，要先看 `WEIGHTS_PATH` 实际指向哪份权重。

## 3.7 训练记录与曲线分析

### 3.7.1 从四个列表生成一张表

```python
train_process = pd.DataFrame(data={"epoch": range(epochs),
                                    "train_loss_all": train_loss_all,
                                    "val_loss_all": val_loss_all,
                                    "train_acc_all": train_acc_all,
                                    "val_acc_all": val_acc_all})

return train_process
```

`pd.DataFrame` 将轮次编号和四个列表按相同下标拼成行。第 1 行是 `epoch=0` 和第 1 轮的四个指标。默认 100 轮会得到 100 行、5 列。`return train_process` 将表交回入口，再传给绘图函数。

```python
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
```

横轴取 `train_process["epoch"]`，红色圆点连线代表训练集，蓝色方块连线代表验证集。两次 `plt.figure` 各建一张画布。两次 `subplot(1, 2, 1)` 都选各自画布的左半边，所以会出现两张独立的图。

### 3.7.2 历史实验的 20 轮曲线

下面单独看早期把 `epochs` 设为 20 的那次运行。横轴 0～19 对应第 1～20 轮，共进行 7,500 次参数更新。它与 3.9 中那次 100 轮训练的前 20 轮是两段不同的记录。

![训练集与验证集的交叉熵损失曲线](picture/lenet-20-loss.png)

*图 3-3（a）　20 轮训练与验证的平均交叉熵损失。*

![训练集与验证集的分类准确率曲线](picture/lenet-20-accuracy.png)

*图 3-3（b）　20 轮训练与验证的分类准确率。*

下表摘录该次运行的终端记录。损失保留四位小数，准确率由终端小数换算为百分比。

| 实际轮次（横轴） | 训练损失 | 验证损失 | 训练准确率 | 验证准确率 |
| --- | ---: | ---: | ---: | ---: |
| 第 1 轮（0） | 1.1896 | 0.7416 | 55.63% | 71.94% |
| 第 5 轮（4） | 0.5416 | 0.5280 | 79.74% | 79.84% |
| 第 10 轮（9） | 0.4427 | 0.4527 | 83.99% | 83.50% |
| 第 20 轮（19） | 0.3628 | 0.3634 | 86.82% | 87.05% |

前几轮训练损失下降最快，随后两组损失缓慢下降。后半程蓝线有局部波动，但没有出现训练损失持续下降、验证损失却持续上升的趋势。这 20 轮内没有明显的过拟合迹象，仅凭曲线还不能断定继续训练已无收益。

第 20 轮验证准确率为 87.05%，按 12,000 张图折算，约有 12,000 × 0.8705 = 10,446 张分类正确。验证集参与了最优权重的选择，独立测试集的 10,000 张图片仍需另行评估。

### 3.7.3 首轮训练准确率 55.63% 与验证准确率 71.94% 的差距

第一个训练批次使用随机初始化的参数。完成该批预测和损失计算后，优化器才进行第一次更新。第 375 批使用的是已经更新 374 次的参数。把 375 批的正确数相加，前期预测较差的样本也计入了训练准确率。

```text
第 1 批预测 → 更新 1 次 → 第 2 批预测 → … → 第 375 批预测 → 更新第 375 次
└─────────────── 训练准确率统计了整个学习过程 ───────────────┘
                                                           ↓
                                             固定这组参数，验证 94 批
```

因此两条曲线在同一个横坐标上的点，使用参数的时刻并不相同。若要单独比较同一组参数在两个数据集上的表现，可以在轮末固定权重，用评估模式分别重新遍历训练集和验证集。图 3-3 使用的是训练过程中累计的指标。

## 3.8 本机训练速度优化

### 3.8.1 为什么已经使用独显，训练仍然很慢

本机是 i9-13900H、32 GB 内存和 RTX 4060 Laptop GPU。排查时，训练进程出现在 NVIDIA 计算进程列表中，某次采样的 GPU 利用率却为 0%。同时观察到 Windows 数据加载子进程陆续启动，已启动的部分进程各占约 600 MB 内存。单次利用率只能说明采样瞬间的忙闲情况。

`num_workers` 控制数据加载子进程的数量。`model.to(device)` 和批次张量的 `.to(device)` 决定网络与输入放在哪个设备上。因此设为 `num_workers=0` 后，主进程可以直接取数据，卷积和反向传播仍可在 RTX 4060 上执行。

### 3.8.2 把重复的图片转换移到循环外

早期写法在每次取图时执行 `Resize(28)` 和 `ToTensor()`。原图已经是 28 × 28，每次转换的结果相同。当前脚本把转换提到轮次循环外，3.4.2 的两行代码是关键。

```python
images = raw.data.unsqueeze(1).float().div_(255)
train_data = Data.TensorDataset(images, raw.targets)
```

这里用内存换取更少的重复处理。60,000 张单通道图片按每个浮点数 4 字节计算，图片张量占 60,000 × 28 × 28 × 4 = 188,160,000 字节，约 **179.4 MiB**。这个数只计算图片张量，未计入标签、模型和临时数据。

如果改用第二章的随机裁剪和翻转，可以提前完成固定转换，把希望每次变化的操作留在取样时。否则每张图只会得到一份固定的增强结果。

### 3.8.3 两轮对照实测

对照使用同一台电脑和相同随机种子 47，每批 128 张，Adam 学习率为 0.001。两版均使用主进程加载，先运行逐图处理版，再运行优化版。

| 对照项 | 逐图处理版 | 优化版 |
| --- | --- | --- |
| 图片处理 | 读取时逐张转换 | 训练前统一转换 |
| 模型模式 | 每批设置 | 每个阶段设置一次 |
| 损失值传回 CPU | 每批一次 | 训练和验证各一次，每轮合计两次 |
| 验证顺序 | 随机 | 固定 |
| 两轮训练与验证合计 | 约 10 秒 | 约 2 秒 |
| 第 1 轮训练 / 验证准确率 | 56.82% / 73.42% | 56.82% / 73.42% |

优化版两轮分别耗时 1.10 秒和 0.97 秒。每轮从 `epoch_start = time.perf_counter()` 开始计时，到打印指标后计算差值。两版合计耗时来自训练函数的计时输出，未计入导入、数据准备和保存模型的时间。

本次计时区间内约提速 5 倍。两版都已关闭子进程，因此这次对照无法单独衡量加载进程个数的影响。多项改动同时生效，后运行的一版也可能受预热影响。此次两轮测速与图 3-3 的 20 轮训练是两次独立记录。

## 3.9 训练轮次对照

### 3.9.1 先分清三次训练和同一次训练中的三个时刻

每次直接运行 [model_train.py](LeNet/model_train.py)，入口都会重新创建 `LeNet()`，再调用 `train_val_data_process()`。三次运行分别传入 `epochs=20`、`50`、`100`。脚本没有加载上一次的权重继续训练，也没有固定初始化和随机划分的种子。因此三次运行的起点和验证样本可能不同。

三次都使用 FashionMNIST 的 60,000 张训练图片，其中 48,000 张用于更新参数，12,000 张用于验证。批量大小为 128，Adam 学习率为 0.001。每轮有 375 次参数更新，三次运行分别更新 7,500、18,750 和 37,500 次。以下数据来自三次完整的终端输出，程序的 `epoch=0` 对应表中的第 1 轮。

| 独立运行 | 末轮训练损失 | 末轮验证损失 | 末轮训练准确率 | 末轮验证准确率 |
| --- | ---: | ---: | ---: | ---: |
| 20 轮 | 0.3628 | 0.3634 | 86.82% | 87.05% |
| 50 轮 | 0.2853 | 0.3211 | 89.49% | 88.56% |
| 100 轮 | 0.2385 | 0.3127 | 91.12% | 89.34% |

| 独立运行 | 最高验证准确率 | 出现轮次 | 最低验证损失 | 出现轮次 |
| --- | ---: | ---: | ---: | ---: |
| 20 轮 | 87.05% | 第 20 轮 | 0.3634 | 第 20 轮 |
| 50 轮 | 88.82% | 第 49 轮 | 0.3190 | 第 49 轮 |
| 100 轮 | **89.80%** | **第 87 轮** | **0.3023** | **第 90 轮** |

按三次运行各自的最佳验证准确率比较，50 轮比 20 轮高 1.77 个百分点，100 轮比 50 轮高 0.98 个百分点。这些差值描述了本次观察结果。要尽量排除随机划分和初始参数的影响，可以沿着同一次 100 轮训练的曲线往后看。

### 3.9.2 50 轮训练中，最后一轮为什么没有被保存？

![50 轮的损失与准确率，下面两幅图放大第 31 至 50 轮](picture/lenet-50-curves.png)

*图 3-4　50 轮训练。上排为完整曲线，下排放大浅蓝区域，圆圈标出第 49 轮的验证指标。*

从第 49 轮到第 50 轮，训练损失由 0.2874 降到 0.2853，验证损失却由 0.3190 升到 0.3211。验证准确率从 88.82% 回落到 88.56%，下降 0.26 个百分点。

按终端显示的四位小数比较，第 50 轮的验证准确率约为 0.8856，低于第 49 轮的 0.8882。四位小数只用于打印。3.6.3 中的 `val_acc_all[-1] > best_acc` 比较的是正确数除以验证样本数后得到的原始值。第 50 轮没有超过最佳值，因此曲线保留第 50 轮的记录，保存模型时恢复第 49 轮的权重。

### 3.9.3 沿同一次 100 轮训练观察后半程

![100 轮训练与验证曲线，左下标出第 90 轮最低验证损失，右下标出第 87 轮最高验证准确率](picture/lenet-100-curves.png)

*图 3-5　100 轮训练。下排放大第 71～100 轮。左右两幅图的虚线分别标出各自的最优验证指标。*

下表的每一行都取自图 3-5。这里的第 20、50 轮与前两次独立运行的末轮数值有所不同。

| 100 轮运行中的位置 | 训练损失 | 验证损失 | 训练准确率 | 验证准确率 |
| --- | ---: | ---: | ---: | ---: |
| 第 20 轮 | 0.3627 | 0.3679 | 86.79% | 87.09% |
| 第 50 轮 | 0.2868 | 0.3262 | 89.37% | 88.76% |
| 第 87 轮 | 0.2460 | 0.3031 | 90.82% | 89.80% |
| 第 90 轮 | 0.2434 | 0.3023 | 90.88% | 89.70% |
| 第 100 轮 | 0.2385 | 0.3127 | 91.12% | 89.34% |

在同一次运行中，第 20 到第 50 轮的验证准确率从 87.09% 上升到 88.76%，提高了 **1.67 个百分点**。第 50 到第 100 轮又进行了 50 × 375 = 18,750 次参数更新，末轮验证准确率达到 89.34%，比第 50 轮提高 **0.58 个百分点**。后半程的提升变慢，中途还出现过比末轮更好的结果。

### 3.9.4 第 87 轮和第 90 轮，哪个模型更好？

第 87 轮的验证准确率为 89.80%，验证损失为 0.3031。第 90 轮的验证准确率稍低，为 89.70%，但验证损失降到了 0.3023。按 12,000 张验证图片估算，第 87 轮约多分对 12 张图。

准确率只检查得分最高的类别是否正确。交叉熵还考虑分给真实类别的概率。例如，同一张图的真实类别概率从 0.60 提高到 0.90，且两次都排第一，那么两次都计为预测正确，单张图的损失却从 −ln(0.60) ≈ 0.511 降到 −ln(0.90) ≈ 0.105。许多图片的概率变化汇总起来，就可能出现分对的图片稍少、平均损失却更低的情况。

本章的保存条件是 `val_acc_all[-1] > best_acc`。因此这次程序按验证准确率选择**第 87 轮（epoch 86）**。第 90 轮的损失更低，也不会触发这一条件。保存最佳权重与提前停止训练是两件事，当前程序依然会跑完 100 轮。

### 3.9.5 怎样判断有没有过拟合？

观察图 3-5 左下角，训练损失总体继续下降，验证损失在 0.30～0.33 附近波动。到第 100 轮，两者相差 0.3127 − 0.2385 = **0.0742**。右下角的训练准确率与验证准确率相差 91.12% − 89.34% = **1.78 个百分点**。

这说明后期训练集上的改善更明显，验证集收益趋缓。第 87 轮以后验证准确率没有刷新纪录，但第 99 轮仍达到 89.73%。单凭最后一轮回落，不能判定模型从第 88 轮起就持续过拟合。

三次训练都用验证集挑选模型。**89.80% 是一次 100 轮运行中的最高验证准确率。** 若要报告最终测试表现，先根据验证结果确定使用哪份权重，再在独立测试集上评估，避免反复根据测试成绩调整模型。

### 3.9.6 读懂独立测试的输出

在 [model_test.py](LeNet/model_test.py) 中，`LeNet()` 负责创建结构，`load_state_dict` 把指定文件中的数值载入模型。测试加载器使用 `train=False` 的 10,000 张图片，每批 1 张，按原始顺序读取。这里的 `train=False` 用于选数据，`model.eval()` 用于选模型运行模式，`torch.no_grad()` 用于关闭梯度记录。

单张图进入模型时仍带有批次维，输入为 `[1, 1, 28, 28]`，输出为 `[1, 10]`。程序取最高分的下标，与真实编号比较，再通过 `classes` 显示类别名称。最后用正确张数除以实际测试张数。单张图判断正确只贡献一次计数，完整测试准确率需要遍历全体样本后才知道。

[继续阅读第四章 · 从一张图片到一次权重更新](第四章前三章总结.md)
