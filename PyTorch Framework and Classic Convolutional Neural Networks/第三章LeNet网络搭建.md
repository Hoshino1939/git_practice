# 第三章 LeNet-5 网络搭建、训练与结果分析

本章记录 LeNet 的网络结构、前向传播过程和 FashionMNIST 样本的读取方式。模型以 28 × 28 的灰度图为输入，每张图得到 10 个类别得分。在核对各层输出形状和参数量后，使用 FashionMNIST 完成了 20 轮训练与验证，并记录了本机的数据加载优化。

## 程序总览

![LeNet 程序框图，蓝色为训练批次，绿色为验证批次，右侧外层箭头回到下一轮](picture/lenet-training-flow.png)

*图 3-0　LeNet 从创建模型到绘制曲线的执行顺序。行号对应练习仓库 `224bc72` 的 [model_train.py](LeNet/model_train.py)。*

**从文件底部开始读。** 直接运行脚本时，Python 先执行导入和函数定义。到第 190 行的入口后，第 192 行创建模型，第 193 行取得两个加载器，第 194 行调用训练函数。等这个函数完成全部 20 轮并返回表格，第 195 行才开始绘图。

**沿着三条回路看一次参数更新。** 假设刚读完第一批 128 张图，第 89 行 `model(b_x)` 会调用 [model.py](LeNet/model.py) 的 `forward`，把形状为 `[128, 1, 28, 28]` 的输入变成 `[128, 10]` 的得分。第 93 行用真实标签计算损失，第 96、98、100 行依次清梯度、求梯度、更新参数。沿蓝色箭头回到下一批时，模型已经使用新权重。

| 回路 | 回到哪里 | 跨过箭头后保留什么 |
| --- | --- | --- |
| 蓝色训练回路 | 第 83 行取下一批，共 375 批 | 更新后的权重、Adam 的历史统计量和本轮累计指标 |
| 绿色验证回路 | 第 110 行取下一批，共 94 批，末批 96 张 | 同一组模型权重和已累计的验证指标，验证期间不更新参数 |
| 最外层轮次回路 | 第 62 行进入下一轮，共 20 轮 | 当前权重、优化器状态、四个历史列表和最优权重副本，六个本轮统计量重新清零 |

**看清右下角的两个判断。** 验证准确率创新高时，第 147 行在内存中复制权重。无论是否创新高，只要还有下一轮，训练就沿用当前参数继续。全部轮次结束后，第 155 行才恢复最优权重，第 156 行把它写入 `best_model.pth`。图中的菱形也表示 `for` 循环自动进行的判断，源码里无需再写一遍 `if`。

## 3.1 LeNet 的网络结构与参数

### 3.1.1 文件分工

[model.py](LeNet/model.py) 定义网络并用模拟输入检查各层的输出。[plot.py](LeNet/plot.py) 读取真实图片，显示数据集提供的类别名称。两个文件可以独立运行，因此看到带标签的图片并不代表模型已经学会了分类。

后续训练时，训练脚本可以导入 `LeNet`，根据损失更新权重和偏置。测试时再加载保存的参数，用未参与训练的样本评估分类效果。

### 3.1.2 模型的初始化与调用

`LeNet` 继承 `nn.Module`。`__init__` 定义模型包含哪些层，`forward` 决定输入数据经过这些层的顺序。

![LeNet 模型定义、张量形状和分类输出](picture/lenet5-pytorch-tensor-flow.png)

*图 3-1　LeNet 的层次结构、张量形状和分类输出。*

创建 `LeNet()` 时，Python 执行类中定义的 `__init__`。其中的 `super(LeNet, self).__init__()` 调用父类的初始化方法，也可以简写为 `super().__init__()`。这一步建立了登记参数和子模块所需的内部结构。

随后，`self.c1 = nn.Conv2d(...)` 创建卷积层，并将它登记为当前模型的子模块。因此，`model.parameters()` 能找到各层的权重和偏置，`model.to(device)` 能将它们一起移到指定设备，`model.train()` 和 `model.eval()` 也能统一切换各层的运行模式。

`c1` 和 `c3` 的输入、输出通道数不同，各自保存一组权重和偏置。`nn.Sigmoid()` 没有可训练参数，每次都对传入的元素执行相同的计算，因此两次卷积后可以调用同一个 `self.sig`。

调用 `model(x)` 时，PyTorch 通过 `nn.Module.__call__` 执行 `forward`，并处理注册在模块上的钩子。`torchsummary` 就是利用前向钩子记录各层的输入和输出形状。直接调用 `model.forward(x)` 会绕过模型本身的调用机制。

训练时，PyTorch 会记录需要求导的运算。计算损失后，`loss.backward()` 沿计算图求出各参数的梯度，优化器再据此更新参数。

### 3.1.3 张量维度与各层参数

前两章用高、宽、通道数描述单张图片。当前网络按 `(N, C, H, W)` 接收一批图片，四个维度依次表示样本数、通道数、高度和宽度。64 张灰度图的输入形状为 `(64, 1, 28, 28)`。只送入一张时，仍保留批次维，形状为 `(1, 1, 28, 28)`。

**1. 二维卷积层：`nn.Conv2d`**

常用构造参数为 `nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True)`。

| 参数名 | 对应第二章原理中的符号 | 默认值 | 在 LeNet-5 两层卷积中的取值 |
| --- | --- | --- | --- |
| `in_channels` | 输入通道数（单个完整卷积核的深度） | 必填 | `c1` 取 `1`；`c3` 取 `6` |
| `out_channels` | 输出通道数（本层完整卷积核的个数） | 必填 | `c1` 取 `6`；`c3` 取 `16` |
| `kernel_size` | 卷积核高宽 `(FH, FW)`（正方形核可简写为单个整数） | 必填 | `c1` 与 `c3` 均取 `5`（等价于 `(5, 5)`） |
| `stride` | 步长 `S` | `1` | 两层均为 `1`（可省略使用默认值，或显式写出） |
| `padding` | 每侧零填充格数 `P` | `0` | `c1` 取 `2`（保尺寸 28×28）；`c3` 取 `0`（缩为 10×10） |
| `bias` | 是否为每个输出通道启用偏置 `b` | `True` | 保持默认 `True`（后续若后接批归一化 BN 层则常设为 `False`） |

实例化后，PyTorch 会在卷积层内部自动创建四维权重张量 `weight`（形状为 `(out_channels, in_channels, FH, FW)`）和一维偏置张量 `bias`（形状为 `(out_channels,)`）：

- `self.c1` 内部：`c1.weight` 形状为 `(6, 1, 5, 5)`（150 个数），`c1.bias` 形状为 `(6,)`（6 个数），合计 **156** 个参数；
- `self.c3` 内部：`c3.weight` 形状为 `(16, 6, 5, 5)`（2,400 个数），`c3.bias` 形状为 `(16,)`（16 个数），合计 **2,416** 个参数。

**2. 激活函数层：`nn.Sigmoid`**

`self.sig = nn.Sigmoid()` 对每个元素独立计算激活值，保持输入形状不变，可训练参数量为 0。

**3. 二维平均池化层：`nn.AvgPool2d`**

`s2` 和 `s4` 都使用 `nn.AvgPool2d(kernel_size=2, stride=2)`。每个 2 × 2 区域取一次平均值，高和宽各减半，通道数保持不变。省略步长时，平均池化默认使用窗口大小，卷积则默认使用步长 1。

- 经过 `s2` 后，张量从 `(N, 6, 28, 28)` 变为 `(N, 6, 14, 14)`；经过 `s4` 后，张量从 `(N, 16, 10, 10)` 变为 `(N, 16, 5, 5)`。

**4. 展平层：`nn.Flatten`**

`nn.Flatten()` 默认从下标为 1 的维度开始展平，保留批次维。这样，`(N, 16, 5, 5)` 变成 `(N, 400)`，每一行仍对应一张图片。如果从第 0 维开始展平，整个批次就会合成一条长度为 `400N` 的向量。

**5. 全连接层（线性层）：`nn.Linear`**

构造参数为 `nn.Linear(in_features, out_features, bias=True)`，对二维输入 `(N, in_features)` 执行加权求和并加偏置，输出 `(N, out_features)`。

- `self.f5 = nn.Linear(16 * 5 * 5, 120)`（把 `400` 写成 `16 * 5 * 5` 能清晰标明该数值来自 `16` 个通道的 `5 × 5` 特征图，参数量为 `400 × 120 + 120 = 48,120`）；
- `self.f6 = nn.Linear(120, 84)`（参数量为 `120 × 84 + 84 = 10,164`）；
- `self.f7 = nn.Linear(84, 10)`（输出 10 个类别的原始得分，参数量为 `84 × 10 + 10 = 850`）。

### 3.1.4 分类得分与 Softmax

最后一层 `f7` 输出形状为 `(N, 10)` 的原始得分（logits）。每一行对应一张图片，每一列对应一个类别。

训练时，`nn.CrossEntropyLoss()` 直接接收原始得分，内部已经包含对数 Softmax 的计算。如果提前转成概率，损失函数会把这些概率当作新的一组得分，改变损失和梯度。

预测类别时，Softmax 保持各类别得分的大小顺序，因此直接用 `torch.argmax(output, dim=1)` 就能得到每张图得分最高的类别编号。需要查看各类别的概率时，再计算 `torch.softmax(output, dim=1)`。

### 3.1.5 第二章结构的参考实现

下面的实现沿用第二章的激活函数配置，在两层卷积和前两层全连接之后都使用 Sigmoid。当前 `model.py` 只在卷积后使用 Sigmoid，两种写法的差异见 3.2.3。

```python
import torch
from torch import nn
from torchsummary import summary


class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        # 第 2 层：卷积层 C1（输入 1×28×28 -> 输出 6×28×28），参数量 (5×5×1 + 1)×6 = 156
        self.c1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=2)
        # 多处调用同一个 Sigmoid
        self.sig = nn.Sigmoid()
        # 第 3 层：平均池化层 S2（6×28×28 -> 6×14×14），0 参数层
        self.s2 = nn.AvgPool2d(kernel_size=2, stride=2)
        # 第 4 层：卷积层 C3（6×14×14 -> 16×10×10），参数量 (5×5×6 + 1)×16 = 2,416
        self.c3 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1, padding=0)
        # 第 5 层：平均池化层 S4（16×10×10 -> 16×5×5），0 参数层
        self.s4 = nn.AvgPool2d(kernel_size=2, stride=2)

        # 展平层：保留第 0 维 Batch_size，将 (16, 5, 5) 展平为 400
        self.flatten = nn.Flatten()

        # 第 6～8 层：三层全连接层（400 -> 120 -> 84 -> 10）
        self.f5 = nn.Linear(in_features=16 * 5 * 5, out_features=120)
        self.f6 = nn.Linear(in_features=120, out_features=84)
        self.f7 = nn.Linear(in_features=84, out_features=10)

    def forward(self, x):
        # 前半段：两次“卷积 -> Sigmoid 激活 -> 平均池化”提取空间特征
        x = self.sig(self.c1(x))
        x = self.s2(x)
        x = self.sig(self.c3(x))
        x = self.s4(x)

        # 后半段：展平为一维特征向量，经三层全连接输出 10 个类别的原始得分（Logits）
        x = self.flatten(x)
        x = self.sig(self.f5(x))
        x = self.sig(self.f6(x))
        x = self.f7(x)
        return x


if __name__ == "__main__":
    # 1. 自动检测可用计算设备：优先使用 NVIDIA GPU（cuda），否则回退到 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. 实例化模型并将所有参数张量移动到目标设备上
    model = LeNet().to(device)

    summary(model, input_size=(1, 28, 28), device=device.type)
```

参考实现的结构统计如下。表中的 `-1` 是批次大小的占位符，`Param #` 表示该层的参数数量。

```text
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1            [-1, 6, 28, 28]             156
           Sigmoid-2            [-1, 6, 28, 28]               0
         AvgPool2d-3            [-1, 6, 14, 14]               0
            Conv2d-4           [-1, 16, 10, 10]           2,416
           Sigmoid-5           [-1, 16, 10, 10]               0
         AvgPool2d-6             [-1, 16, 5, 5]               0
           Flatten-7                  [-1, 400]               0
            Linear-8                  [-1, 120]          48,120
           Sigmoid-9                  [-1, 120]               0
           Linear-10                   [-1, 84]          10,164
          Sigmoid-11                   [-1, 84]               0
           Linear-12                   [-1, 10]             850
================================================================
Total params: 61,706
Trainable params: 61,706
Non-trainable params: 0
----------------------------------------------------------------
```

这份参考实现调用了四次 `self.sig`，因此统计表中出现四行 Sigmoid。每次调用都不增加参数。两层卷积和三层全连接共有 **156 + 2,416 + 48,120 + 10,164 + 850 = 61,706** 个可训练参数。其中 `f5` 占约 78%，因为它的 120 个输出各自连接了 400 个输入特征。

也可以直接构造一批随机输入，核对输出形状和参数总数。

```python
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LeNet().to(device)

    # 模拟一批 4 张单通道 28×28 灰度图，注意输入张量也要移到与模型相同的 device 上
    dummy_x = torch.randn(4, 1, 28, 28).to(device)
    out = model(dummy_x)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("输出张量形状:", out.shape)        # 预期输出: torch.Size([4, 10])
    print("可训练参数总量:", total_params)   # 预期输出: 61706
```

## 3.2 模型创建与前向传播

### 3.2.1 方法定义与作用范围

[model.py](LeNet/model.py) 中的 `self.c1 = nn.Conv2d(...)` 创建并保存卷积层，`self.c1(x)` 才会用这层的权重和偏置对输入做卷积。下面摘录前向传播和创建模型的部分。

```python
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

当前模型只在 `c1` 和 `c3` 后使用 Sigmoid。与 3.1.5 相比，输出形状和参数总数相同，但最后三层的计算有区别。

例如，第一层计算 `u = 2x + 1`，第二层计算 `v = 3u − 4`，代入可得 `v = 6x − 1`。同理，当前模型连续的三个全连接层在数学上可以合成一次仿射变换，前面两次卷积后的非线性仍然保留。

如果在两层之间加入 Sigmoid，结果就变成 `v = 3σ(2x + 1) − 4`，一般无法再合成一次仿射变换。这也是仅凭参数量和输出形状无法判断两个模型是否等价的原因。

### 3.2.4 程序入口与执行顺序

Python 执行到 `def forward(self, x):` 时，会定义这个方法。只有模型收到输入并被调用时，方法体里的卷积、池化等计算才会开始。直接运行这份文件时，先要看类定义结束后的入口判断。

```python
if __name__ == "__main__":
```

`__name__` 是 Python 为当前模块设置的名称。`==` 判断这个名称是否等于字符串 `"__main__"`。

| 文件如何被使用 | `__name__` 的值 | 是否执行下方两行 |
| --- | --- | --- |
| 直接运行 `python model.py` | `"__main__"` | 是，选择设备并创建模型 |
| 在同目录其他文件中执行 `from model import LeNet` | `"model"` | 否，仍可使用导入的 `LeNet` 类 |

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

本次运行记录了两次 Sigmoid 调用，最后一层输出为 `[-1, 10]`，可训练参数共 61,706 个。这说明模拟输入可以通过整个网络。识别准确率还需要用带标签的测试数据评估。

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

`FashionMNIST` 负责按编号取出图片和标签，`transforms` 负责处理图片，`Data.DataLoader` 负责把样本组成一批。最后用 NumPy 处理数组，用 Matplotlib 画图。

`import torch.utils.data as Data` 将 `torch.utils.data` 简写为 `Data`，所以 `Data.DataLoader` 指向 `torch.utils.data.DataLoader`。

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

> **和 LeNet 输入尺寸的关系**：当前脚本用 224 × 224 做展示。上一节的 LeNet 按 28 × 28 设计，展平后应有 16 × 5 × 5 = 400 个特征。如果直接输入 224 × 224，经过两次卷积和池化后会得到 16 × 54 × 54 个特征，无法接入 `f5`。用这份数据训练当前模型时，可以省去 `Resize`，保留原图尺寸。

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

[model_train.py](LeNet/model_train.py) 将训练准备拆成两个函数：`train_val_data_process()` 负责读取 FashionMNIST 样本并按比例切分为训练集加载器和验证集加载器；`train_model_process(...)` 负责配置计算设备、优化器、损失函数、最优参数副本以及训练过程的记录容器。3.4.1 至 3.4.3 和图 3-2 保留最初逐图转换与多进程加载的写法，便于与 3.8 的实际运行版本对照。

![数据划分、优化器与交叉熵损失及最优参数深拷贝示意](picture/lenet5-train-init-pipeline.png)

*图 3-2　数据划分加载与训练初始化准备。*

### 3.4.1 新增模块与脚本职责

```python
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
```

与 [plot.py](LeNet/plot.py) 相比，这里新增了五项导入，分别对应训练阶段的新增工作。

| 导入语句 | 在训练脚本中的作用 |
| --- | --- |
| `import torch` | 选择计算设备、调用 `torch.optim` 优化器，以及后续在训练与验证中控制梯度开关和保存参数 |
| `from model import LeNet` | 从同目录的 [model.py](LeNet/model.py) 导入网络类定义，避免在训练脚本里重复书写网络结构 |
| `import torch.nn as nn` | 提供 `nn.CrossEntropyLoss()` 等损失函数模块 |
| `import copy` | 使用 `copy.deepcopy` 为模型参数字典建立独立副本，保留验证效果最好的一版权重 |
| `import time` | 使用 `time.time()` 记录时间戳，统计训练耗费的秒数 |

由于 [model.py](LeNet/model.py) 末尾的自检代码放在 `if __name__ == "__main__":` 之下（见 3.2.4），执行 `from model import LeNet` 时只会载入类定义，不会触发 `summary` 打印。

### 3.4.2 输入尺寸还原与训练、验证集划分

```python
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
```

第一段读取 `train=True` 对应的 60,000 张样本，并将预处理中的 `Resize(size=224)` 改回 `Resize(size=28)`。对照 3.3.2 末尾的尺寸说明：当前 `LeNet` 的第一层全连接 `f5` 固定接收 `5 × 5 × 16 = 400` 个输入特征；保持 `28 × 28` 输入时，两次卷积与两次池化后的特征图恰好是 `16 × 5 × 5`，能够与 `f5` 正常衔接。单张样本经 `ToTensor()` 转换后的形状为 `[1, 28, 28]`。

第二段调用 `Data.random_split` 将这 60,000 张样本随机拆成两个互不重叠的子集，再分别赋给左边的 `train_data` 和 `val_data`。

| 子集对象 | 长度计算 | 样本张数 | 用途 |
| --- | --- | ---: | --- |
| 划分前的 `train_data` | `len(train_data)` | 60,000 | FashionMNIST 提供的全部原始训练样本 |
| 划分后的 `train_data` | `round(0.8 * 60000)` | 48,000 | 参与前向传播与反向传播，用于计算梯度并更新权重和偏置 |
| `val_data` | `round(0.2 * 60000)` | 12,000 | 每轮训练结束后评估损失与准确率，检查模型在未参与更新的数据上是否过拟合 |

这里把原始训练集拆出 20% 作为验证集，没有动用 `train=False` 的 10,000 张官方测试集，后者留给训练全部结束后的独立测试脚本使用。60,000 乘以 0.8 和 0.2 恰好都是整数，两项之和等于 60,000。若换用样本总数不能被 5 整除的数据集，两个 `round(...)` 的结果之和可能与总数相差 1，此时可以先算 `n_train = int(0.8 * len(dataset))`，再令验证集长度为 `len(dataset) - n_train`，确保长度之和严格等于原数据集大小。

### 3.4.3 双数据加载器的批次数与多进程读取

```python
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
```

两个子集都按 `batch_size=128` 打包成批次加载器，并作为二元组 `(train_dataloader, val_dataloader)` 返回。按样本总数除以 128，可以算出完整遍历一轮（1 个 epoch）各自的批次数。

| 加载器 | 样本总数 | 批次划分计算 | `len(dataloader)` | 单批图片形状 |
| --- | ---: | --- | ---: | --- |
| `train_dataloader` | 48,000 | `48,000 = 375 × 128`（恰好整除） | **375** | 全部 375 批均为 `[128, 1, 28, 28]` |
| `val_dataloader` | 12,000 | `12,000 = 93 × 128 + 96` | **94** | 前 93 批为 `[128, 1, 28, 28]`，最后一批为 `[96, 1, 28, 28]` |

验证集最后一批只有 96 张图片，不足 128 张。因此后续统计整轮验证集的平均损失和准确率时，应当按实际样本总数 `12,000`（或逐批累加 `b_x.size(0)`）求平均，不能直接把总批次数乘以 128 当作样本总数。验证阶段不更新参数，`val_dataloader` 中的 `shuffle=True` 只改变读取顺序，不会改变整轮验证集汇总出的总损失和总正确数。

`num_workers=8` 表示启动 8 个数据加载子进程，在主进程计算当前批次时预先读取并转换后续批次。在 Windows 系统中实际调用启用了多进程 `num_workers > 0` 的加载器时，启动语句需要放在主脚本的 `if __name__ == "__main__":` 代码块内，防止子进程导入脚本时重复创建新的加载进程。

### 3.4.4 优化器、交叉熵损失与设备迁移顺序

```python
def train_model_process(model, train_dataloader, val_dataloader, epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("训练设备", torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001) #优化器


    criterion = nn.CrossEntropyLoss() #损失函数
```

函数接收四个参数：待训练的模型实例 `model`、上一函数返回的两个数据加载器，以及总训练轮数 `epochs`。进入函数后先选定计算设备，再配置参数更新规则和误差度量方式。

**1. Adam 优化器与学习率**

`model.parameters()` 取出 `LeNet` 中登记的全部 5 层共 61,706 个可训练参数（10 个权重与偏置张量），交给 `torch.optim.Adam`，基础学习率设为 `lr=0.001`。

第一章 1.4 的普通梯度下降对所有参数统一使用 `w ← w − α · g`。`Adam`（Adaptive Moment Estimation，自适应矩估计）在此基础上，为每个参数分别维护两项历史滑动统计量：

- **梯度的一阶矩**（带正负号的历史梯度指数滑动平均）：平滑相邻小批量之间的梯度方向波动；
- **梯度平方的二阶矩**（历史梯度平方的指数滑动平均）：根据参数近期的梯度幅度自动调整有效步长——梯度长期较大的参数步长被适当缩小，梯度较小的参数（如经过多层 Sigmoid 后梯度较弱的前层权重）获得相对放大的有效步长。

> **设备迁移顺序**　先把模型移到目标设备，再把模型参数交给 Adam，使优化器引用实际参与训练的参数。

**2. 多分类交叉熵损失 `nn.CrossEntropyLoss()`**

呼应 3.1.4，模型最后一层 `f7` 输出未归一化的原始得分（logits），形状为 `(N, 10)`；数据集提供的真实标签 `b_y` 是长度为 `N` 的一维整数张量，每个元素取值 `0` 到 `9`。`nn.CrossEntropyLoss()` 直接接收这两项输入。

对单个样本，设它的真实类别编号为 y，模型算出的 10 个类别得分为 z<sub>0</sub>, z<sub>1</sub>, …, z<sub>9</sub>。交叉熵损失先按第二章 2.1.4 的 Softmax 算出模型分配给**真实类别 y** 的概率 p<sub>y</sub>，再取负自然对数：

<p align="center">
p<sub>y</sub> = e<sup>z<sub>y</sub></sup> / ∑<sub>j=0</sub><sup>9</sup> e<sup>z<sub>j</sub></sup>，　<strong>L = −ln(p<sub>y</sub>) = −z<sub>y</sub> + ln(∑<sub>j=0</sub><sup>9</sup> e<sup>z<sub>j</sub></sup>)</strong>
</p>

默认设置下，`criterion(output, b_y)` 返回当前批次 `N` 个样本损失的算术平均值：

<p align="center">
<strong>J = (1 / N) × ∑<sub>i=1</sub><sup>N</sup> L<sub>i</sub></strong>
</p>

沿用第二章 2.1.4 的三分类得分 `[3, 1, 0]`（对应 Softmax 概率约为 `0.8438`、`0.1142`、`0.0420`，指数和为 `23.8038`）核对不同真实标签下的单样本损失：

| 真实类别编号 y | 模型给真实类别的得分 z<sub>y</sub> | 真实类别的预测概率 p<sub>y</sub> | 单样本交叉熵损失 L = −ln(p<sub>y</sub>) |
| ---: | ---: | ---: | ---: |
| 0 | 3 | 0.8438 | `−ln(0.8438) ≈ 0.1698` |
| 1 | 1 | 0.1142 | `−ln(0.1142) ≈ 2.1698` |
| 2 | 0 | 0.0420 | `−ln(0.0420) ≈ 3.1698` |

对真实类别的预测概率越接近 1，损失 `−ln(p_y)` 越接近 0；预测概率越接近 0，对数负值急剧增大，产生更大的梯度推动参数修正。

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

进入多轮循环前，这几行先准备好保存最优模型和训练历史所需的变量。

**1. 为什么用 `copy.deepcopy(model.state_dict())` 备份参数？**

`model.state_dict()` 返回一个字典，记录当前模型全部 10 个参数张量的名称与数据（`c1`、`c3`、`f5`、`f6`、`f7` 各自的 `weight` 和 `bias`）。字典中的张量与模型当前使用的参数共享底层存储：

- 若直接写 `best_model_wts = model.state_dict()`，后续训练每执行一次参数更新，`best_model_wts` 里的数值也会跟着变成最新一轮的参数，无法保留中途出现过的最优权重；
- `copy.deepcopy(...)` 会把整个字典连同内部所有张量的数值完整复制出一份独立副本。配合初始值 `best_acc = -1.0`，后续每当某一轮的验证集准确率高于 `best_acc` 时，就更新 `best_acc` 并重新深拷贝当时的 `model.state_dict()`，从而防止训练后期可能出现的过拟合覆盖中期的最优参数。

**2. 历史指标列表与起始时间**

| 变量名 | 初始值 | 用途 |
| --- | --- | --- |
| `best_acc` | `-1.0` | 记录截至当前轮次出现过的最高验证集准确率 |
| `train_loss_all` | `[]` | 按轮次顺序保存每一轮的平均训练损失 |
| `train_acc_all` | `[]` | 按轮次保存训练准确率 |
| `val_loss_all` | `[]` | 按轮次顺序保存每一轮的平均验证损失 |
| `val_acc_all` | `[]` | 按轮次顺序保存每一轮的验证集准确率 |
| `since` | `time.time()` | 记录训练开始时刻的秒级时间戳，后续用 `time.time() - since` 计算累计耗时 |

## 3.5 从一个批次到一轮训练

### 3.5.1 入口、轮次和缩进

直接运行 [model_train.py](LeNet/model_train.py) 时，程序从文件末尾的入口调用前面定义的函数。下面的代码均取自练习仓库 `ba73fe3`，分段展示时省略部分注释和打印语句。

```python
if __name__ == "__main__":
    Lenet = LeNet()
    train_dataloader, val_dataloader = train_val_data_process()
    train_process = train_model_process(Lenet, train_dataloader, val_dataloader, epochs=20)
    matplot_acc_loss(train_process)
```

`epochs=20` 把整数 20 传给函数形参 `epochs`。`range(epochs)` 依次产生 0 到 19，`epoch` 每次取其中一个值。因此看到 `Epoch 0/19` 时，正在进行第 1 轮，共 20 轮。

> **补充问题　为什么会出现 `NameError: name 'num_epochs' is not defined`？** 最初函数接收的是 `epochs`，循环却去读取 `num_epochs`。Python 按名称查找变量。循环范围、进度打印和后面生成表格的轮次列都需要使用同一个形参。

下面截取外层循环开头。每轮重新初始化六个统计量，模型、优化器和历史列表则在循环外创建。

```python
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
```

`epoch` 表示完整遍历一次训练集，`step` 是当前加载器里的批次序号。训练集每轮有 375 批，验证集有 94 批。按照本次每个训练批次更新一次的写法，20 轮共执行 20 × 375 = **7,500 次参数更新**。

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

最初缩进时，只有打印语句留在 `for epoch` 里面。即使屏幕上打印了 20 个轮次，后面的训练集仍只会遍历一次。另一个容易错的位置是 `append`。如果放进验证批次循环，每轮就会追加 94 个值，无法与只有 20 个元素的轮次列一一对应。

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

第一章的梯度下降把求导和修改参数写在同一个更新公式里。实际训练时可以分别观察这三步。

| 语句 | 执行后的变化 |
| --- | --- |
| `optimizer.zero_grad()` | 清除上一个批次保留的参数梯度，权重和 Adam 的历史统计量仍保留 |
| `loss.backward()` | 从当前批次的平均损失沿计算图反向求导，把梯度累积到相应参数的 `.grad` 中 |
| `optimizer.step()` | Adam 根据本批梯度、历史统计量和学习率更新参数，下一个批次使用更新后的权重 |

例如某个权重上批留下梯度 0.3，本批求出的梯度为 −0.1。如果没有清空，反向传播后会累积成 0.2，连方向都与本批梯度相反。本例每批更新一次，因此每次求导前先清空梯度。

> **Remark**　代码在 `step()` 后统计正确数，但 `pre_lab` 是在更新之前算出的。更新权重不会自动重算已经得到的预测。这一点也解释了第一轮的训练准确率为什么明显低于验证准确率。

## 3.6 验证、指标汇总与最优模型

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

循环内更新的是内存里的独立副本。全部训练结束后，先用 `load_state_dict` 恢复最佳参数，再写入与脚本同目录的 `best_model.pth`。该文件保存模型状态字典，四条历史曲线和 Adam 的内部状态没有写入其中。再次运行到保存语句时会覆盖同名文件。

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

`import pandas as pd` 将 pandas 模块简写为 `pd`。`pd.DataFrame` 按字典的键建立列，按各列表的相同位置组成行。训练 20 轮后，表中有 20 行、5 列。例如第 1 行记录 `epoch=0` 和第 1 轮的四个指标。`return train_process` 把整张表交回入口，再传给绘图函数。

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

`train_process["epoch"]` 作为横坐标。`'ro-'` 表示红色圆点和实线，`'bs-'` 表示蓝色方块和实线。两次 `plt.figure` 新建了两个独立窗口，两次 `subplot(1, 2, 1)` 都选择各自窗口中一行两列的第一个位置。运行时，损失曲线和准确率曲线分别显示在两个窗口中。

### 3.7.2 FashionMNIST 训练 20 轮的结果

![训练集与验证集的交叉熵损失曲线](picture/lenet-20-loss.png)

*图 3-3（a）　20 轮训练与验证的平均交叉熵损失。*

![训练集与验证集的分类准确率曲线](picture/lenet-20-accuracy.png)

*图 3-3（b）　20 轮训练与验证的分类准确率。*

两图的横轴均为轮次编号 0～19。红色圆点表示训练集，蓝色方块表示验证集。

下表取自本次运行的终端记录。损失保留四位小数，准确率由终端小数换算为百分比。

| 实际轮次（横轴） | 训练损失 | 验证损失 | 训练准确率 | 验证准确率 |
| --- | ---: | ---: | ---: | ---: |
| 第 1 轮（0） | 1.1896 | 0.7416 | 55.63% | 71.94% |
| 第 5 轮（4） | 0.5416 | 0.5280 | 79.74% | 79.84% |
| 第 10 轮（9） | 0.4427 | 0.4527 | 83.99% | 83.50% |
| 第 20 轮（19） | 0.3628 | 0.3634 | 86.82% | 87.05% |

前几轮训练损失下降最快，随后两组损失缓慢下降。后半程蓝线有局部波动，但没有出现训练损失持续下降、验证损失却持续上升的趋势。这 20 轮内没有明显的过拟合迹象，仅凭曲线还不能断定继续训练已无收益。

第 20 轮验证准确率为 87.05%，按 12,000 张图折算，约有 12,000 × 0.8705 = 10,446 张分类正确。验证集参与了最优权重的选择，独立测试集的 10,000 张图片仍需另行评估。

### 3.7.3 为什么第一轮训练准确率只有约 56%，验证准确率却有约 72%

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

```python
def train_val_data_process():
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
```

FashionMNIST 原始灰度图已经是 28 × 28。这里直接读取 `raw.data`，按三个步骤得到与本章输入约定一致的张量。

| 运算 | 形状或数值变化 |
| --- | --- |
| `raw.data` | 60,000 张灰度图，形状为 `[60000, 28, 28]` |
| `unsqueeze(1)` | 在维度 1 插入通道轴，得到 `[60000, 1, 28, 28]` |
| `float().div_(255)` | 转为单精度浮点数并原地除以 255，像素值由 0～255 映射到 0～1 |

浮点图片占用 60,000 × 28 × 28 × 4 = 188,160,000 字节，约 179.4 MiB。这里计算的是图片张量本身。`TensorDataset` 把第 i 张图片和第 i 个标签配对。随机划分只在训练开始前执行一次，后续训练集每轮重新打乱，验证集顺序固定。

这套做法适用于本次固定的预处理。今后如果使用每轮随机裁剪或翻转，提前只生成一次会固定随机结果，需要保留按次执行的增强步骤。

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

本次计时区间内约提速 5 倍。两版都已关闭子进程，所以不能把这 5 倍归因于把 8 个子进程改为 0 个。多项改动同时生效，后运行的一版也可能受预热影响。此次两轮测速与图 3-3 的 20 轮训练是两次独立记录。

## 3.9 训练 20、50 和 100 轮，模型有什么变化？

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

代入 3.6.3 的判断条件，最后一轮比较的是 `0.8856 > 0.8882`。条件不成立，内存中的最优权重仍来自第 49 轮。程序记录了第 50 轮的指标，所以图上保留了最后一个点。保存模型时，程序恢复的是第 49 轮的参数。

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

三次训练都用验证集挑选模型。要比较保存下来的三个模型在新图片上的分类能力，还需要把它们放到同一份独立测试集上评估。表中的 89.80% 是本次最高验证准确率。
