"""FashionMNIST 分类测试。换模型时只需调整文件末尾的入口。"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import FashionMNIST


MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = MODEL_DIR.parent.parent / "data"


def test_data_process(image_size, batch_size=32):
    """使用独立测试集，图片尺寸和像素处理方式与训练时保持一致。"""
    test_data = FashionMNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]),
    )
    return DataLoader(test_data, batch_size=batch_size, shuffle=False)


def test_model_process(model, test_dataloader):
    """批量预测，返回整个测试集的准确率。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()  # 关闭 Dropout 等层的训练行为。

    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0
    with torch.no_grad():  # 测试时不需要记录梯度。
        for images, labels in test_dataloader:
            images = images.to(device)
            labels = labels.to(device)

            # 每行是一张图的类别分数，取分数最高的类别编号。
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum()
            total += labels.size(0)  # 最后一批可能不足 batch_size 张。

    if total == 0:
        raise ValueError("测试集为空，无法计算准确率")

    test_acc = correct.item() / total
    print(f"测试准确率为 {test_acc:.2%}")
    return test_acc


def run_test(model_class, weights_path, image_size, batch_size=32):
    """按训练时的结构和参数创建模型，再用完整测试集评估。"""
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"未找到模型权重：{weights_path}，请检查训练脚本的保存位置。")

    model = model_class()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    test_dataloader = test_data_process(image_size, batch_size)
    return test_model_process(model, test_dataloader)


if __name__ == "__main__":
    from model import GoogLeNet, Inception

    # 传入模型类，由 run_test 创建实例。LeNet 使用 28，当前 VGG16 使用 224。
    run_test(
        model_class=lambda: GoogLeNet(Inception),
        weights_path=MODEL_DIR / "best_model.pth",
        image_size=224,
        batch_size=32,
    )
