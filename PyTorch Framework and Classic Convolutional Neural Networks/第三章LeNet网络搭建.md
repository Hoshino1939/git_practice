# 第三章 LeNet-5 网络搭建与实战

前两章从数学原理出发，逐层手算了卷积、池化、激活函数、全连接层与 Softmax 的尺寸变化和参数账单。从本章开始进入 **PyTorch 框架实战阶段**，将第二章 2.1 节推导过的 **LeNet-5** 转化为可运行的工程代码，并建立从模型搭建、结构自检到后续训练测试的标准开发流程。

## 3.1 模块化工程组织与 LeNet-5 模型搭建

初学者在刚接触深度学习代码时，容易把数据集加载、网络结构定义、训练循环和预测测试全部堆进同一个几百行的脚本里。一旦需要更换网络或排查维度报错，修改起来非常困难。因此，规范的 PyTorch 视觉工程通常按职责拆分为独立的模块文件。

### 3.1.1 为什么要把代码拆分成独立的模块文件？

一个完整的分类网络实战项目（如目录中的 `LeNet/` 工程）通常划分为以下三个核心脚本：

| 脚本文件 | 核心职责 | 模块化拆分的好处 |
| --- | --- | --- |
| `model.py` | 单独定义神经网络类（如 `LeNet`），并在文件末尾附带输入输出维度与参数量的自检逻辑 | 网络结构与具体数据集解耦；后续迁移到 AlexNet 等新模型时只需替换或新增模型文件 |
| `train.py` | 负责数据集读取与预处理、损失函数与优化器配置、训练与验证轮次循环、最优权重保存 | 训练流程框架高度通用，通过 `from model import LeNet` 即可直接载入模型 |
| `model_test.py` | 负责实例化模型结构、加载训练保存的权重文件，在测试集或单张样本上评估准确率与推理结果 | 推理评估与训练过程彻底隔离，避免测试代码意外触发梯度更新或污染权重 |

本节聚焦第一步：**编写并彻底读懂 `model.py`**，确保在进入耗时的训练循环之前，模型的每一层张量形状和全网 61,706 个可训练参数都与第二章 2.1.3 的手算结果严丝合缝。

### 3.1.2 PyTorch 定义神经网络的底层骨架：`nn.Module`、`__init__` 与 `forward`

在 PyTorch 中，无论是单个卷积层、单个全连接层，还是由许多层拼成的整张 LeNet-5，本质上都是 **`torch.nn.Module`** 的子类。自定义一个网络模型固定包含“继承基类、在 `__init__` 中准备层零件、在 `forward` 中连接前向计算流水线”三步。

![三栏对照图：左栏展示 nn.Module 中 __init__ 备料与 forward 连接前向流水线的分工；中栏展示四维张量 (N, C, H, W) 从 (N, 1, 28, 28) 到 (N, 10) 的逐层形状与参数量；右栏解释为什么 forward 末尾直接返回 Logits 而不写 Softmax。](picture/lenet5-pytorch-tensor-flow.png)

*图 3-1　PyTorch 搭建 LeNet-5 的核心机制。左栏看模型类的结构职责，中栏跟踪四维批次张量的形状与参数变化，右栏理解输出层与交叉熵损失函数的衔接约定。*

对照图 3-1 左栏，理解模型类的三个核心语法要求：

1. **继承 `nn.Module` 并调用父类初始化 `super().__init__()`**
   自定义类写作 `class LeNet(nn.Module):`，且在 `__init__` 方法的第一行必须执行 `super(LeNet, self).__init__()`（在 Python 3 中可简写为 `super().__init__()`）。这行代码会在实例内部创建用于登记可训练参数的字典（`_parameters`）和登记子层的字典（`_modules`）。只有完成这一步，PyTorch 才能：
   - 用 `model.parameters()` 自动收集全网所有权重和偏置交给优化器更新；
   - 用 `model.to(device)` 一键把所有层的参数搬运到显卡（GPU）或处理器（CPU）；
   - 用 `model.train()` 和 `model.eval()` 统一切换全网各层的训练态与测试态（例如控制第二章讲过的 Dropout 开关）。
   若漏写 `super().__init__()`，给 `self.c1` 赋值时会立即抛出 `AttributeError: cannot assign module before Module.__init__() call`。

2. **`__init__(self)`：实例化各个网络层（准备零件）**
   在 `__init__` 中，按照第二章定好的超参数，把卷积层、激活函数、池化层、展平层和全连接层实例化并绑定为 `self` 的属性（如 `self.c1 = nn.Conv2d(...)`）。此时只是创建了层对象并随机初始化了内部的权重与偏置，**还没有规定先算哪一层、后算哪一层**。

3. **`forward(self, x)`：规定前向传播计算路径（连接流水线）**
   对应第一章 1.2 的**前向传播**。方法接收输入张量 `x`，按实际层序依次调用 `__init__` 中准备好的层对象，最后 `return x` 返回输出张量。

> **补充说明（Remark）｜为什么卷积层和全连接层必须分别实例化，而 Sigmoid 激活层可以只实例化一个反复调用？**
>
> 关键在于**该层内部是否保存独立的可训练参数**。
>
> - `nn.Conv2d` 和 `nn.Linear` 内部各自持有独立的权重张量 `weight` 和偏置张量 `bias`。例如第 2 层卷积 `c1` 需要学习 `1 → 6` 的 156 个参数，第 4 层卷积 `c3` 需要学习 `6 → 16` 的 2,416 个参数，因此必须分别定义为 `self.c1` 和 `self.c3` 两个不同实例。
> - `nn.Sigmoid()`、`nn.AvgPool2d(...)` 和 `nn.Flatten()` 属于 **0 参数层**，内部没有需要训练更新的权重。因此在纯数值计算上，只定义一个 `self.sig = nn.Sigmoid()` 并在 `forward` 的四个位置重复调用是完全可行的。不过像池化层 `self.s2` 与 `self.s4` 依然建议按层分开命名，这样阅读代码和打印模型结构表时层次更清晰。

> **补充说明（Remark）｜为什么外部调用模型时写 `output = model(x)`，而不是 `model.forward(x)`？为什么不用手写 `backward`？**
>
> - **不要直接调用 `model.forward(x)`**：父类 `nn.Module` 实现了 Python 的可调用接口 `__call__`。执行 `model(x)` 时，PyTorch 会先触发挂载在模型上的前向与反向钩子（Hooks——后面用于统计各层输出尺寸的 `summary` 工具正是依靠这些钩子工作的），然后再自动调用你编写的 `forward(x)`。直接写 `model.forward(x)` 会绕过钩子机制，导致结构统计或某些框架功能失效。
> - **无需手写反向传播函数 `backward`**：PyTorch 采用**动态计算图与自动求导机制（Autograd）**。当张量 `x` 在 `forward` 中依次流过每个算子时，框架会在后台自动记录每一步运算关系及对应的局部求导公式（如第一章推导的 Sigmoid 导数 `y(1 − y)`、平均池化的 `1 / 4` 梯度均摊等）。训练时只需对标量损失执行一次 `loss.backward()`，系统就会沿计算图反向利用链式法则自动算出全部可训练参数的梯度。

### 3.1.3 从第二章手算公式到 PyTorch 核心层接口的一一映射

在把公式写成代码前，先对齐**张量维度的排列顺序**。

在第一章和第二章手算单张特征图时，我们采用“**高 × 宽 × 通道数（H × W × C）**”的直观记法，例如单张手写数字图为 `28 × 28 × 1`。而在 PyTorch 的二维视觉模块中，网络每次处理的是一小批（Mini-batch）图像，所有特征图统一表示为**四维张量（4D Tensor）**，维度顺序严格固定为：

<p align="center">
<strong>(N, C, H, W)　即　(批次样本数 Batch_size, 通道数 Channels, 高度 Height, 宽度 Width)</strong>
</p>

例如，一次送入 64 张 28 × 28 的单通道灰度图，输入张量 `x` 的形状就是 `(64, 1, 28, 28)`；即便测试时只送入 1 张图，也必须保留第 0 维的批次维，写成 `(1, 1, 28, 28)`，而不能传成三维的 `(1, 28, 28)` 或通道在末尾的 `(28, 28, 1)`。

下面将第二章 2.1.3 的每一层与 `torch.nn` 中的核心类逐一对应。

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

写作 `self.sig = nn.Sigmoid()`。它对输入张量中的每一个元素独立执行第一章 1.1.2 的 `σ(z) = 1 / (1 + e^(−z))`，**输入是什么形状，输出就是什么形状**，可训练参数量为 **0**。（若在后续 AlexNet 等现代网络中使用 ReLU，只需替换为 `nn.ReLU()`。）

**3. 二维平均池化层：`nn.AvgPool2d`**

常用构造参数为 `nn.AvgPool2d(kernel_size, stride=None, padding=0)`。在 LeNet-5 的 `s2` 和 `s4` 中均写作 `nn.AvgPool2d(kernel_size=2, stride=2)`：

- **留意一个与 `nn.Conv2d` 不同的默认行为**：`nn.Conv2d` 的 `stride` 默认值是 `1`；而 `nn.AvgPool2d`（以及 `nn.MaxPool2d`）的 `stride` 默认值是 `None`，当不传 `stride` 时，PyTorch 会**自动将步长设为与 `kernel_size` 相等**（即第一章 1.8.1 所说的不重叠池化）。为了代码直观易读、避免与卷积层混淆，工程上推荐显式写全 `kernel_size=2, stride=2`。
- 经过 `s2` 后，张量从 `(N, 6, 28, 28)` 变为 `(N, 6, 14, 14)`；经过 `s4` 后，张量从 `(N, 16, 10, 10)` 变为 `(N, 16, 5, 5)`。

**4. 展平层：`nn.Flatten`**

经过 `s4` 后得到四维特征图 `(N, 16, 5, 5)`，而后面的全连接层要求每个样本是一条一维特征向量。`self.flatten = nn.Flatten()` 的默认参数为 `start_dim=1, end_dim=-1`：

- **为什么必须从第 `1` 维（`start_dim=1`）开始展平，而不能从第 `0` 维展平？** 第 `0` 维 `N` 是批次中的样本张数！如果把第 `0` 维也一起拍扁，`N` 张不同图像的数据就会混成一条长度为 `400N` 的一维向量，彻底破坏样本边界。`nn.Flatten()` 默认保留第 `0` 维 `N` 不动，只将第 `1, 2, 3` 维 `(16, 5, 5)` 合并相乘为 `16 × 5 × 5 = 400`，输出二维张量 **`(N, 400)`**——每一行恰好对应 1 张图片展平后的 400 个特征值。

**5. 全连接层（线性层）：`nn.Linear`**

构造参数为 `nn.Linear(in_features, out_features, bias=True)`，对二维输入 `(N, in_features)` 执行加权求和并加偏置，输出 `(N, out_features)`。

- `self.f5 = nn.Linear(16 * 5 * 5, 120)`（把 `400` 写成 `16 * 5 * 5` 能清晰标明该数值来自 `16` 个通道的 `5 × 5` 特征图，参数量为 `400 × 120 + 120 = 48,120`）；
- `self.f6 = nn.Linear(120, 84)`（参数量为 `120 × 84 + 84 = 10,164`）；
- `self.f7 = nn.Linear(84, 10)`（输出 10 个类别的原始得分，参数量为 `84 × 10 + 10 = 850`）。

### 3.1.4 为什么第二章原理图末尾有 Softmax，而 PyTorch 的 `forward` 最后不写 Softmax？

这是把第二章理论转化为 PyTorch 代码时**最关键的一处工程差异**。对照图 3-1 右栏：在第二章图 2-1 中，最后一层明确写着“用 Softmax 输出 10 个分类”；但在 PyTorch 编写的 `LeNet.forward` 中，最后两行直接写成：

```python
x = self.f7(x)
return x
```

既没有在 `__init__` 里定义 `nn.Softmax`，也没有在 `return` 前调用它，而是直接返回了激活前的 10 个原始实数得分（Logits，形状为 `(N, 10)`）。这样做有两个严谨的原因：

1. **与训练阶段交叉熵损失函数 `nn.CrossEntropyLoss()` 的内部实现直接配套。**
   在下一节训练多分类模型时，PyTorch 标准的多分类损失函数 `nn.CrossEntropyLoss()` **已经在内部集成了 `LogSoftmax`（先做 Softmax 再取自然对数）与负对数似然损失的合并运算**。之所以合并计算，是因为把 Softmax 的指数 `e^z` 与交叉熵的对数 `ln` 合在一起化简，能够利用第二章 2.1.4 讲过的“平移不变性（减去最大得分）”彻底避免 `e^z` 数值上溢，也能避免先算出极小概率 `0` 再取 `ln(0)` 导致负无穷（`NaN`）数值崩溃。
   **如果我们在 `forward` 末尾自己先加了一层 `Softmax`，再把输出的概率送进 `nn.CrossEntropyLoss()`，就相当于对数据连续做了两次 Softmax！** 原本已被压缩到 `(0, 1)` 之间的概率再次取指数归一化，会把高分与低分的差距严重抹平，导致梯度大幅衰减、训练难以正常收敛。
2. **推理预测阶段直接取最大值下标更高效。**
   由第二章 2.1.4 可知，自然指数函数严格单调递增，10 个原始得分 `z_k` 中最大的哪一类，经过 Softmax 后的概率 `p_k` 也一定最大。因此在测试阶段只需判断“预测为哪一类”时，直接对 `f7` 输出的 `(N, 10)` 原始得分按行取最大值下标（`torch.argmax(output, dim=1)`）即可得到完全相同的分类结果，还省去了 10 次指数运算；只有在界面展示等需要输出具体百分比置信度（如 `84.38%`）的场合，才在模型外部按需调用一次 `torch.softmax(output, dim=1)`。

### 3.1.5 完整的 LeNet-5 模型代码与结构自检（Sanity Check）

将上述组件组合起来，标准的 `LeNet/model.py` 完整结构与自检写法如下：

```python
import torch
from torch import nn
from torchsummary import summary


class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        # 第 2 层：卷积层 C1（输入 1×28×28 -> 输出 6×28×28），参数量 (5×5×1 + 1)×6 = 156
        self.c1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=2)
        # 经典 LeNet-5 统一采用 Sigmoid 激活函数（0 参数层）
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

    # 3. 使用 torchsummary 打印各层输出形状与参数账单（注意只传单样本维度 C, H, W，不含 Batch_size）
    print(summary(model, input_size=(1, 28, 28)))
```

编写完 `model.py` 后，**不要急着去写几百行的 `train.py`**，一定要先单独运行一次 `model.py` 完成**结构健全性自检（Sanity Check）**。阅读末尾自检代码与输出结果时需把握三个要点：

**1. `if __name__ == "__main__":` 的入口保护作用**

- 当我们直接运行 `model.py` 时，Python 内置变量 `__name__` 的值为 `"__main__"`，下方的设备检测和 `summary` 打印会正常执行，方便立刻检查维度是否拼错；
- 当后续在 `train.py` 中写 `from model import LeNet` 导入这个类时，`model.py` 中的 `__name__` 会变成模块名 `"model"`，从而**自动跳过下方的测试代码**，不会在正式训练开头多跑一遍无用的测试打印。

**2. 核对 `summary(model, input_size=(1, 28, 28))` 的输出账单**

`summary` 会自动在 `(1, 28, 28)` 前面补上一个虚拟批次维度，执行一次前向传播，并在终端输出如下结构明细表：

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

对照这张终端输出表，可以验证三件事：

- **形状首位的 `-1` 表示动态批次维 `Batch_size`**：无论后续训练时一批喂入 32 张、64 张还是测试时喂入 1 张图片，该位置都会自动替换为实际的样本张数 `N`。
- **共享的无参数激活层按实际调用顺序编号**：虽然 `__init__` 中只实例化了一个 `self.sig`，但它在 `forward` 中被调用了 4 次，`summary` 的钩子按前向执行次序依次记录为 `Sigmoid-2`、`Sigmoid-5`、`Sigmoid-9` 和 `Sigmoid-11`，参数量均为 `0`。
- **总可训练参数 `61,706` 与手算完全吻合**：`156 + 2,416 + 48,120 + 10,164 + 850 = 61,706`，证明每一层的通道数、核尺寸、填充与展平衔接均准确无误。

**3. 不依赖第三方库 `torchsummary` 的原生 PyTorch 自检写法**

`torchsummary` 是需要额外安装的第三方辅助库（`pip install torchsummary`）。如果当前环境中尚未安装该库，也可以直接用纯 PyTorch 构造一个虚拟随机张量送入模型，同样能在两三行内完成形状与总参数量的双重自检：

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

### 3.1.6 模型搭建阶段的常见报错与排查对照

在亲手敲写 `model.py` 或调整输入图片尺寸时，最常遇到以下五类问题，可根据报错关键词快速定位原因：

| 常见报错或异常现象 | 触发的根本原因 | 排查与修正方法 |
| --- | --- | --- |
| `AttributeError: cannot assign module before Module.__init__() call` | 在 `__init__` 中漏写了 `super().__init__()`，或拼错了 `__init__` 的双下划线 | 确保 `__init__(self)` 首行先调用 `super(LeNet, self).__init__()` |
| `RuntimeError: mat1 and mat2 shapes cannot be multiplied (4x256 and 400x120)` | 卷积/池化算完展平后的真实元素个数与 `f5 = nn.Linear(in_features, 120)` 填写的 `in_features` 不一致（例如 `c1` 漏写了 `padding=2`，导致 `s4` 输出变为 `16×4×4 = 256` 而非 `400`） | 按第一章尺寸公式重新核对 `c1` 的 `padding=2`，或在 `flatten` 后临时打印 `x.shape` 确认实际展平长度 |
| `RuntimeError: Given groups=1, weight of size [6, 1, 5, 5], expected input[4, 3, 28, 28] to have 1 channels, but got 3 channels instead` | 输入张量的通道数与 `c1` 设置的 `in_channels=1` 不匹配（例如送入了 RGB 三通道彩图，或把 `(N, 1, 28, 28)` 误排成了 `(N, 28, 28, 1)`） | 确认灰度图通道为 1、彩色图改为 `in_channels=3`，并严格保持 `(N, C, H, W)` 顺序 |
| `RuntimeError: Input type (torch.FloatTensor) and weight type (torch.cuda.FloatTensor) should be the same` | 模型执行了 `.to("cuda")` 搬到了显卡上，而喂入的测试输入张量 `x` 仍留在 CPU 内存中（或用 `torchsummary` 时未匹配设备） | 确保输入张量同样执行 `x = x.to(device)`，使数据与模型权重位于同一设备 |
| 代码不报错，但后续训练损失下降极慢、准确率卡在低位 | 在 `forward` 末尾多加了一层 `nn.Softmax(dim=1)`，同时训练脚本又使用了 `nn.CrossEntropyLoss()`，造成重复 Softmax 挤压梯度 | 保持 `forward` 末尾直接返回最后一层全连接 `self.f7(x)` 的原始得分（Logits） |

## 3.2 代码实战（二）从定义前向传播到创建模型

上一节在 `__init__` 里写了 `self.c1 = nn.Conv2d(...)`。这一节第一次写出 `self.c1(x)`。两行代码只差一个调用动作，却回答了两个不同的问题：模型里有哪些层？一张图片进来以后，先经过哪一层？

### 3.2.1 接在 `__init__` 后面的代码应该怎样缩进？

下面从截图中的 `forward` 开始，接在 [LeNet/model.py](LeNet/model.py) 的 `self.f7 = nn.Linear(in_features=84, out_features=10)` 后面。这里只整理新增部分，沿用前面已经定义的层。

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

在 C++ 中，花括号能告诉我们某段代码属于哪个函数。读这段 Python 时，先看每行从哪里开始。

| 代码位置 | 缩进 | 所属范围 |
| --- | --- | --- |
| `self.f7 = nn.Linear(...)` | 8 个空格 | `__init__` 的最后一条语句 |
| `def forward(self, x):` | 4 个空格 | 与 `def __init__` 对齐，两个方法都属于 `LeNet` 类 |
| `x = ...` 和 `return x` | 8 个空格 | `forward` 的方法体 |
| `if __name__ == "__main__":` | 顶格 | 已经离开 `LeNet` 类，进入文件级代码 |
| `device = ...` 和 `model = ...` | 4 个空格 | 属于上面的 `if` 语句块 |

如果把 `def forward` 写得和 `self.f7 = ...` 一样深，Python 就会把它定义成 `__init__` 内部的局部函数。即使函数名拼写正确，模型也找不到自己应当执行的前向传播方法。

### 3.2.2 `self` 和 `x` 分别代表谁？

假设模型对象叫 `model`，一批图片叫 `images`。以后调用 `model(images)` 时，PyTorch 会通过 `nn.Module` 的调用机制进入 `forward(self, x)`。这里用这个调用说明参数的来源，截图最后一行还没有送入图片。

- `self` 引用当前的 `model` 对象。类比 C++，`self.c1` 相当于通过 `this->c1` 访问当前对象保存的成员。
- `x` 是这一次传入的数据。刚进入方法时，它引用 `images`。后面每完成一次运算，局部变量 `x` 就指向该步的输出。
- `forward` 是 PyTorch 约定的方法名。`self` 是 Python 实例方法第一个形参的惯用名，`x` 可以换成 `images` 等其他合法名称。

读第一行 `x = self.sig(self.c1(x))` 时，先看最内层的括号。把它拆开，就能看出中间结果去了哪里。

```python
z = self.c1(x)      # 先用 C1 的权重和偏置计算卷积结果
x = self.sig(z)     # 再将每个位置的卷积结果送入 Sigmoid
```

例如某个位置的卷积结果为 0，这个位置经过 Sigmoid 后就是 0.5。接下来的 `self.s2(x)` 收到的是激活后的特征图。

**为什么每行左边都可以写 `x`？** Python 会先计算右侧表达式，再把结果交给左侧的变量名。因此 `x = self.c1(x)` 可以把原先的单通道输入换成六通道特征图。重新给局部变量赋值不会把外面保存的原图改成六通道。若只写 `self.c1(x)` 却不接收结果，下一行的 `x` 仍指向原来的输入。

### 3.2.3 跟踪两张图片经过每一行时的变化

取一批两张 28 × 28 的灰度图，输入形状为 `(2, 1, 28, 28)`。下表按截图的执行顺序记录每次赋值后的 `x`。先沿第一维看样本数量，再看每张图内部的特征如何变化。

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

> **补充说明｜为什么这里的 Sigmoid 只调用两次？**
>
> 截图仅在 `c1`、`c3` 后调用 `self.sig`。3.1.5 的示例还在 `f5`、`f6` 后调用了它。两种写法的输出形状相同，参数量也都是 61,706，但计算过程不同。
>
> 以一个特征为例，第一层算出 `u = 2x + 1`，第二层算出 `v = 3u − 4`，代入后得到 `v = 6x − 1`。中间加入 Sigmoid 后则变成 `v = 3σ(2x + 1) − 4`，一般无法再合成一次仿射变换。截图中连续的三个 `Linear` 层同样可以在数学上合成一次仿射变换。前面两次卷积后的非线性仍然保留。若要复现第二章课件的激活配置，应在 `f5` 和 `f6` 后分别接一次 Sigmoid。

### 3.2.4 为什么 `forward` 写在上面，却没有先运行？

Python 执行到 `def forward(self, x):` 时，会定义这个方法。只有模型收到输入并被调用时，方法体里的卷积、池化等计算才会开始。直接运行这份文件时，先要看类定义结束后的入口判断。

```python
if __name__ == "__main__":
```

这里 `==` 和 C++ 中的相等比较含义相同。`__name__` 是 Python 为当前模块设置的名称，`"__main__"` 是一个字符串。

| 文件如何被使用 | `__name__` 的值 | 是否执行下方两行 |
| --- | --- | --- |
| 直接运行 `python model.py` | `"__main__"` | 是，选择设备并创建模型 |
| 在同目录其他文件中执行 `from model import LeNet` | `"model"` | 否，仍可使用导入的 `LeNet` 类 |

可以把这个判断理解为“只有把当前文件当作主程序运行时，才执行下面的操作”。它是普通条件语句，与 C++ 中必须按照规定声明的 `main()` 函数写法不同。

### 3.2.5 如何读懂设备选择和模型创建？

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LeNet().to(device)
```

第一行最容易看反的是条件表达式。Python 把条件写在中间，格式为 `条件成立时的值 if 条件 else 条件不成立时的值`。用熟悉的 C++ 三目运算符来表示，选择字符串这一步就相当于 `cuda_available ? "cuda" : "cpu"`。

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

**运行到截图最后一行，模型已经创建，图片还没有进入网络。** 因此，若终端没有报错也没有打印内容，符合这段代码的行为。文件开头的 `from torchsummary import summary` 只是导入函数，执行到这里还没有调用它。

## 3.3 代码实战（三）用 plot.py 查看一批 FashionMNIST 图片

上一节用 `summary()` 检查网络时，输入由工具模拟生成。这次运行 [plot.py](LeNet/plot.py)，我们要看真实样本，先弄清楚一个问题：**一张鞋子的图片，怎么和它上方的英文名称对应起来？**

脚本没有调用 `model(x)`。图上的名称来自数据集自带的正确标签，即使模型还没训练，也能显示。

### 3.3.1 谁负责读图片，谁负责分批？

```python
from torchvision.datasets import FashionMNIST
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt
```

`FashionMNIST` 负责按编号取出图片和标签，`transforms` 负责处理图片，`Data.DataLoader` 负责把样本组成一批。最后用 NumPy 处理数组，用 Matplotlib 画图。

这里的 `as` 类似 C++ 给命名空间起别名。读 `Data.DataLoader` 时，把 `Data` 换回原名，就得到 `torch.utils.data.DataLoader`。如果写成 `import torch.utils as Data`，Python 就会去 `torch.utils` 下直接找 `DataLoader`，因此出现之前的 `AttributeError`。**别名可以自己取，但导入路径要写完整，使用时大小写也要一致。**

### 3.3.2 取出一张图片时，Compose 做了什么？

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

可以把 `train_data` 想成一个支持下标访问的容器。假设执行 `image, label = train_data[0]`，取出的就是第 0 张图片和它的数字标签。**取样时**才会按 `Compose` 列表的顺序处理这张图片。

| 操作 | 图片的变化 |
| --- | --- |
| 读取原图 | 得到一张 28 × 28 的灰度图 |
| `Resize(size=224)` | 将短边缩放到 224，保持宽高比。原图是正方形，所以得到 224 × 224 |
| `ToTensor()` | 得到形状为 `[1, 224, 224]` 的张量，灰度值由 0 到 255 缩放到 0 到 1 |

这里的 `1` 表示一个灰度通道。放大图片不会增加通道数，也不会改变标签。注意类名是大写 C 开头的 `Compose`。

> **和 LeNet 输入尺寸的关系**：当前脚本用 224 × 224 做展示。上一节的 LeNet 按 28 × 28 设计，展平后应有 16 × 5 × 5 = 400 个特征。如果直接输入 224 × 224，经过两次卷积和池化后会得到 16 × 54 × 54 个特征，无法接入 `f5`。用这份数据训练当前模型时，可以省去 `Resize`，保留原图尺寸。

### 3.3.3 DataLoader 怎样把 60,000 张图分批？

```python
train_loader = Data.DataLoader(
    dataset=train_data,
    batch_size=64,
    shuffle=True,
    num_workers=0
)
```

`dataset` 指定从哪里取样，`batch_size` 指定每批取多少个样本。一次遍历有 937 个完整批次，最后剩下 32 张。默认保留最后一批，所以 `len(train_loader)` 是 **938**，而 `len(train_data)` 是 **60,000**。

`shuffle=True` 会打乱样本的读取顺序。可以想象成把一组数组下标打乱，再按下标取出整对的图片和标签。因此每次看到的第一张图可能不同，图片和标签仍然一一对应。

`num_workers=0` 表示由当前主进程加载数据，不额外启动加载子进程。这个参数与是否使用独显计算无关。

### 3.3.4 为什么只画第一批？四维张量又是怎样变成二维图片的？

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

注意代码注释中的“移除第 1 维”。**无参数的 `squeeze()` 会移除所有长度为 1 的维度。** 这一批恰好只有下标为 1 的通道维满足条件。如果批次大小也变成 1，批次维就会一起消失。若只想去掉通道维，可以明确写成 `b_x.squeeze(1)`。

### 3.3.5 如何把一张图片和它的类别名称画在一起？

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

`plt.figure` 创建宽 12 英寸、高 5 英寸的画布。`np.arange(len(batch_y))` 在这里生成 0 到 63 的整数，作用类似 C++ 中的 `for (int ii = 0; ii < 64; ++ii)`。

以 `ii = 0` 为例，假设第一张图片的标签是 9。

1. `plt.subplot(4, 16, 1)` 选中 4 行 16 列中的第一个位置。数组下标从 0 开始，子图位置从 1 开始，所以要加 1。
2. `plt.imshow(batch_x[0, :, :], cmap=plt.cm.gray)` 取出第一张图片，用灰度显示。
3. `batch_y[0]` 取出数字 9，再用 `class_label[9]` 查到 `Ankle boot`（短靴）。`plt.title` 把这个名称写在图片上方，字号为 10。
4. `plt.axis("off")` 隐藏坐标轴，`wspace=0.05` 控制子图间的水平间距。循环结束后，`plt.show()` 显示整张图。

这也解释了为什么 `print(class_label)` 只打印 10 个名称，画布上却有 64 张图。**`class_label` 是整个数据集共用的类别名称表，`batch_y` 才是这一批 64 张图各自的类别编号。** 同一个编号可以出现多次。
