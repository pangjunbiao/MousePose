import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.quantization import quantize_fx
import time


# ---------------------- 1. 定义简单的CNN模型（FP32基准模型） ----------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1),  # 卷积层
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)  # MNIST图片尺寸28x28，池化两次后7x7
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ---------------------- 2. 准备数据和训练基准模型 ----------------------
# 数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST均值/方差
])
train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

# 训练基准FP32模型（仅训练5轮，快速验证）
device = torch.device("cpu")  # 量化在CPU上更易验证
model_fp32 = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_fp32.parameters(), lr=0.001)


# 训练函数
def train(model, loader, epochs=5):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}, Loss: {total_loss / len(loader):.4f}")


# 测试函数（计算精度+推理速度）
def test(model, loader, name="FP32 Model"):
    model.eval()
    correct = 0
    total = 0
    start_time = time.time()
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    end_time = time.time()
    accuracy = 100 * correct / total
    infer_time = end_time - start_time
    print(f"{name} - Accuracy: {accuracy:.2f}%, Inference Time: {infer_time:.2f}s")
    return accuracy, infer_time


# 训练并测试FP32基准模型
print("=== 训练FP32基准模型 ===")
train(model_fp32, train_loader, epochs=5)
acc_fp32, time_fp32 = test(model_fp32, test_loader, "FP32 Model")

# ---------------------- 3. 实现后训练量化（PTQ） ----------------------
# 步骤1：准备校准数据集（PTQ关键，用少量训练数据计算scale/zero-point）
calibration_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=32, shuffle=True, sampler=torch.utils.data.RandomSampler(train_dataset, num_samples=100)
)

# 步骤2：量化配置（指定量化后端，CPU用fbgemm）
model_fp32.eval()  # PTQ需在eval模式下
qconfig = torch.quantization.get_default_qconfig('fbgemm')
qconfig_dict = {"": qconfig}

# 步骤3：用fx工具量化（PyTorch推荐的量化方式，更稳定）
# 第一步：准备量化（trace模型，记录计算图）
model_to_quantize = quantize_fx.prepare_fx(model_fp32, qconfig_dict,
                                           example_inputs=torch.randn(1, 1, 28, 28).to(device))

# 第二步：校准（用校准数据跑一遍，计算各层的scale/zero-point）
print("\n=== 执行量化校准 ===")
model_to_quantize.eval()
with torch.no_grad():
    for data, _ in calibration_loader:
        data = data.to(device)
        model_to_quantize(data)

# 第三步：完成量化（转换为INT8模型）
model_int8 = quantize_fx.convert_fx(model_to_quantize)

# ---------------------- 4. 测试量化后的INT8模型 ----------------------
print("\n=== 测试INT8量化模型 ===")
acc_int8, time_int8 = test(model_int8, test_loader, "INT8 Quantized Model")

# ---------------------- 5. 对比结果 ----------------------
print("\n=== 量化效果对比 ===")
print(f"FP32 - 精度: {acc_fp32:.2f}%, 推理时间: {time_fp32:.2f}s")
print(f"INT8 - 精度: {acc_int8:.2f}%, 推理时间: {time_int8:.2f}s")
print(f"精度损失: {acc_fp32 - acc_int8:.2f}%, 速度提升: {((time_fp32 - time_int8) / time_fp32) * 100:.2f}%")

# 查看模型体积（INT8模型体积约为FP32的1/4）
import os


def get_model_size(model, name):
    torch.save(model.state_dict(), f"{name}.pth")
    size = os.path.getsize(f"{name}.pth") / 1024  # 转为KB
    os.remove(f"{name}.pth")
    return size


size_fp32 = get_model_size(model_fp32, "fp32_model")
size_int8 = get_model_size(model_int8, "int8_model")
print(
    f"FP32模型体积: {size_fp32:.2f}KB, INT8模型体积: {size_int8:.2f}KB, 体积减小: {((size_fp32 - size_int8) / size_fp32) * 100:.2f}%")
