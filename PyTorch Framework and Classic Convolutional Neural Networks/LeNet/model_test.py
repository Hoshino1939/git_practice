from pathlib import Path

import torch
import torch.utils.data as Data
from torchvision import transforms
from torchvision.datasets import FashionMNIST

from model import LeNet


# 以脚本所在目录为起点，从不同工作目录启动时也能找到同一份数据和权重。
MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = MODEL_DIR.parent.parent / "data"
WEIGHTS_PATH = MODEL_DIR / "best_model50.pth"


def test_data_process():
    """加载 FashionMNIST 的 10,000 张独立测试图片。"""
    test_data = FashionMNIST(
        root=DATA_DIR,
        train=False,  # 使用独立测试集，训练集和验证集都来自 train=True 的部分。
        # 原图已经是 28×28，ToTensor 增加通道维度并将像素值缩放到 [0, 1]。
        transform=transforms.ToTensor(),
        download=True,
    )

    # 按原始顺序逐张预测，方便根据样本序号查找分类错误的图片。
    return Data.DataLoader(
        dataset=test_data,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )


def test_model_process(model, test_dataloader):
    """统计整个测试集的分类准确率，返回 0 到 1 之间的小数。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()  # 测试期间始终使用评估模式，只需在循环前设置一次。
    # FashionMNIST 的类别编号就是 classes 的下标，例如 0 对应 T-shirt/top，6 对应 Shirt。
    class_names = test_dataloader.dataset.classes

    # 在计算设备上累计正确数，最后统一计算准确率。
    test_correct = torch.zeros((), dtype=torch.long, device=device)
    test_num = 0

    # eval() 控制网络层的行为，no_grad() 关闭梯度记录。测试时无需反向传播。
    with torch.no_grad():
        for test_data_x, test_data_y in test_dataloader:
            # 图片、真实标签和模型需要在同一设备上完成预测和比较。
            test_data_x = test_data_x.to(device)
            test_data_y = test_data_y.to(device)

            # N 张图片得到 [N, 10] 的得分矩阵，沿 dim=1 取每行最高分的列号，得到 [N]。
            output = model(test_data_x)
            pre_lab = torch.argmax(output, dim=1)

            # 用编号查出服装名称用于显示，判断是否正确时仍比较编号。
            for result, label in zip(pre_lab.tolist(), test_data_y.tolist()):
                print(f"预测值：{class_names[result]:<12}  真实值：{class_names[label]:<12}  是否正确：{result == label}")

            # 逐项比较预测和标签，True 计为 1。末批不足一批时也按实际张数统计。
            test_correct += torch.sum(pre_lab == test_data_y)
            test_num += test_data_x.size(0)

    if test_num == 0:
        raise ValueError("测试集为空，无法计算准确率")

    # 正确图片总数除以测试图片总数，.2% 将小数显示为保留两位小数的百分比。
    test_acc = test_correct.item() / test_num
    print(f"测试准确率为 {test_acc:.2%}")
    return test_acc


if __name__ == "__main__":
    # 训练脚本保存的是参数字典，先创建相同的网络结构，再加载参数。
    model = LeNet()
    # 先将权重读到 CPU，随后由 test_model_process 统一选择计算设备。
    weights = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)

    # 只在直接运行脚本时加载一次测试集，导入模块不会触发下载或测试。
    test_dataloader = test_data_process()
    test_model_process(model, test_dataloader)
