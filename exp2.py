# SJTU EE208

'''Train CIFAR-10 with PyTorch.'''
import os
import csv
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from models import resnet20


# ============================================================
# 日志记录和绘制图表
# ============================================================

def init_log(log_path='training_log.csv'):
    """初始化 CSV 日志文件"""
    with open(log_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'lr', 'train_loss', 'train_acc', 'test_loss', 'test_acc'])

def append_log(epoch, lr, train_loss, train_acc, test_loss, test_acc, log_path='training_log.csv'):
    """向 CSV 文件追加一行日志"""
    with open(log_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([epoch, lr, train_loss, train_acc, test_loss, test_acc])
        
def plot_training_curve(log_path='training_log.csv', out_dir='plots'):
    """从日志文件绘制准确率曲线, 并保存"""
    data = pd.read_csv(log_path)
    os.makedirs(out_dir, exist_ok=True)
    
    # 绘制 Accuracy 曲线
    plt.figure(figsize=(8, 5))
    plt.plot(data['epoch'], data['train_acc'], label='Train Accuracy', marker='o')
    plt.plot(data['epoch'], data['test_acc'], label='Test Accuracy', marker='s')
    plt.title('Training and Test Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    acc_path = os.path.join(out_dir, 'accuracy_curve.png')
    plt.savefig(acc_path)
    plt.show()
    print(f"准确率曲线已保存到 {acc_path}")
    
    # 绘制 Loss 曲线
    plt.figure(figsize=(8, 5))
    plt.plot(data['epoch'], data['train_loss'], label='Train Loss', marker='o')
    plt.plot(data['epoch'], data['test_loss'], label='Test Loss', marker='s')
    plt.title('Training & Test Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    loss_path = os.path.join(out_dir, 'loss_curve.png')
    plt.savefig(loss_path)
    plt.show()
    print(f"✅ 损失曲线已保存到: {loss_path}")

# ============================================================
# Data Loading
# ============================================================

def get_dataloaders(batch_size=128, num_workers=0):
    """准备 CIFAR-10 数据加载器"""
    print('==> Preparing data..')
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), 
                             (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=False, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=False, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return trainloader, testloader

classes = ("airplane", "automobile", "bird", "cat",
           "deer", "dog", "frog", "horse", "ship", "truck")


# ============================================================
# Model Setup
# ============================================================

def build_model(device):
    """构建模型并转移到指定设备"""
    print('==> Building model..')
    model = resnet20().to(device)
    return model


# ============================================================
# Training / Testing Functions
# ============================================================

def train(model, loader, criterion, optimizer, device, epoch):
    """训练一个 epoch"""
    print('==> Training...')
    model.train()
    
    train_loss = 0
    correct = 0
    total = 0
    
    # 使用tqdm显示进度
    pbar = tqdm(total=len(loader), ncols=100, desc=f"Epoch {epoch}")
    
    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1) # 沿着维度 1 找到最大值, 作为预测类别
        total += targets.size(0) # targets的维度 1 数, 即 batch_size
        correct += predicted.eq(targets).sum().item()
        
        #print('Epoch [%d] Batch [%d/%d] Loss: %.3f | Traininig Acc: %.3f%% (%d/%d)'
        #      % (epoch, batch_idx + 1, len(trainloader), train_loss / (batch_idx + 1),
        #         100. * correct / total, correct, total))

        pbar.update(1)
        pbar.set_postfix({
            'Loss': f'{train_loss / (batch_idx + 1):.3f}',
            'Acc': f'{100. * correct / total:.2f}%'
        })
    pbar.close()
    
    acc = 100. * correct / total
    loss = train_loss / len(loader)

    return acc, loss

def test(model, loader, criterion, device, epoch):
    """评估模型在测试机上的表现"""
    print('==> Testing...')
    model.eval()
    
    test_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(total=len(loader), ncols=100, desc=f"Epoch {epoch}")
    
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            test_loss += loss.item()

            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            pbar.update(1)
            pbar.set_postfix({
                'Loss': f'{test_loss / (batch_idx + 1):.3f}',
                'Acc': f'{100. * correct / total:.2f}%'
            })
    
    pbar.close()
    
    acc = 100. * correct / total
    loss = test_loss / len(loader)
    print(f'Test Loss: {loss:.3f} | Test Acc: {acc:.3f}%')
    return acc, loss


# ============================================================
# 保存模型 checkpoint
# ============================================================

def save_checkpoint(model, acc, epoch, out_dir='checkpoint'):
    """保存模型 checkpoint"""
    print('Saving..')
    
    if not os.path.isdir(out_dir):
        os.mkdir(out_dir)
        
    state = {
        'net': model.state_dict(),
        'acc': acc,
        'epoch': epoch,
    }
    path = os.path.join(out_dir, f'ckpt_{epoch}_acc_{acc:.3f}.pth')
    
    torch.save(state, path)
    print(f'模型 checkpoint 保存至: {path}')


# ============================================================
# 主函数
# ============================================================

def main():
    # 设备设置
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda': cudnn.benchmark = True
    print(f"使用设备: {device}")
    
    # 数据集
    trainloader, testloader = get_dataloaders()
    
    # 模型, criterion, scheduler
    model = build_model(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    
    # 使用 StepLR 在第 15 个 epoch 后将 lr 乘以 0.1
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    
    num_epochs = 20
    log_path = 'training_log.csv'
    init_log(log_path)
    
    for epoch in range(num_epochs):
        lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch} / {num_epochs} | Learning Rate = {lr:.4f}")
        
        train_acc, train_loss = train(model, trainloader, criterion, optimizer, device, epoch)
        test_acc, test_loss = test(model, testloader, criterion, device, epoch)
        save_checkpoint(model, test_acc, epoch)
        
        scheduler.step() # 更新学习率
        append_log(epoch, lr, train_loss, train_acc, test_loss, test_acc, log_path)
    
    plot_training_curve(log_path)
    
if __name__ == '__main__':
    main()