"""
训练应力场预测模型

该模块实现了模型的训练过程：
1. 加载数据
2. 训练模型
3. 评估模型
4. 可视化结果
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datainput import ParticleInput
from UCNNmodel import StressFieldNet
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd  # 新增导入 pandas

def train_model(data1_path, data2_path, model_path, batch_size=32, num_epochs=100, learning_rate=0.0001):
    """
    训练模型

    参数:
        data1_path: 包含粒子位置和半径的Excel文件路径
        data2_path: 包含应力场图像的文件夹路径
        model_path: 模型保存路径
        batch_size: 批次大小
        num_epochs: 训练轮数
        learning_rate: 学习率
    """
    # 检查CUDA是否可用
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 创建保存目录
    os.makedirs('models-E0.1-bian', exist_ok=True)
    os.makedirs('results-E0.1-bian', exist_ok=True)

    # 创建数据集和数据加载器
    dataset = ParticleInput(data1_path, data2_path, data_type='excel')
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=ParticleInput.collate_fn)

    # 创建模型
    model = StressFieldNet().to(device)
    
    # 加载预训练模型权重
    try:
        model.load_state_dict(torch.load(f'E:\pydaima\CS最终\CNN\models-E0.1\stress_field_net_latest.pth', map_location=device))
        print('成功加载预训练模型权重。')
    except FileNotFoundError:
        print('未找到预训练模型权重文件，将从头开始训练。')
    
    # 可选择冻结部分层，例如冻结前两层
    # for param in list(model.parameters())[:2]:
    #     param.requires_grad = False

    # 定义损失函数和优化器
    criterion = nn.L1Loss()  # 使用L1损失函数，对异常值更不敏感
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.001, total_iters=num_epochs)

    # 用于记录损失值
    losses = []

    # 训练循环
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for batch_idx, (particle_images, stress_fields) in enumerate(dataloader):
            # 将数据移到设备
            particle_images = particle_images.to(device)
            stress_fields = stress_fields.to(device)

            # 前向传播
            outputs = model(particle_images)

            # 计算损失
            loss = criterion(outputs, stress_fields)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # 打印进度
            if (batch_idx + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx+1}/{len(dataloader)}], '
                      f'Loss: {loss.item():.4f}')

        # 打印每个epoch的平均损失
        avg_loss = total_loss / len(dataloader)
        print(f'Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}')
        
        # 记录损失值
        losses.append(avg_loss)
        
        # 调整学习率
        scheduler.step(avg_loss)

        # 每5个epoch保存一次模型、可视化结果、更新损失曲线和记录损失值
        if (epoch + 1) % 5 == 0:
            # 保存模型
            torch.save(model.state_dict(), f'{model_path}_epoch{epoch+1}.pth')
            
            # 可视化结果
            model.eval()
            with torch.no_grad():
                # 获取一个批次的数据
                particle_images, stress_fields = next(iter(dataloader))
                particle_images = particle_images.to(device)
                
                # 预测
                pred_stress = model(particle_images)
                
                # 确定应力场的上下限
                vmin = torch.min(stress_fields).cpu().numpy()
                vmax = torch.max(stress_fields).cpu().numpy()
                
                # 保存可视化结果
                for i in range(min(4, batch_size)):  # 最多保存4个样本
                    plt.figure(figsize=(12, 4))
                    
                    # 输入粒子图像
                    plt.subplot(1, 3, 1)
                    plt.imshow(particle_images[i, 0].cpu().numpy(), cmap='viridis')
                    plt.colorbar()
                    plt.title('Input Particles')
                    
                    # 真实应力场
                    plt.subplot(1, 3, 2)
                    plt.imshow(stress_fields[i, 0].cpu().numpy(), cmap='jet', vmin=vmin, vmax=vmax)
                    plt.colorbar()
                    plt.title('True Stress Field')
                    
                    # 预测应力场
                    plt.subplot(1, 3, 3)
                    plt.imshow(pred_stress[i, 0].cpu().numpy(), cmap='jet', vmin=vmin, vmax=vmax)
                    plt.colorbar()
                    plt.title('Predicted Stress Field')
                    
                    plt.savefig(f'results-E0.1-bian/epoch_{epoch+1}_sample_{i}.png')
                    plt.close()
            
            # 绘制损失曲线
            plt.figure(figsize=(10, 5))
            plt.plot(range(1, epoch + 2), losses, label='Training Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training Loss Curve')
            plt.legend()
            plt.savefig('results-E0.1-bian/loss_curve.png')
            plt.close()

            # 保存损失值到 xlsx 表格
            loss_df = pd.DataFrame({'Epoch': range(1, epoch + 2), 'Loss': losses})
            loss_df.to_excel('results-E0.1-bian/losses.xlsx', index=False)
    
    # 保存最终模型
    torch.save(model.state_dict(), f'{model_path}_final.pth')
    print('Training completed!')


if __name__ == '__main__':
    # 设置参数
    data1_path = "E:\\pydaima\\细观模型生成\\D1.5\\train\\train1"  # 包含粒子位置和半径的Excel文件路径
    data2_path = "E:\\pydaima\\细观模型生成\\D1.5\\train\\train2"  # 包含应力场图像的文件夹路径
    model_path = 'models-E0.1-bian/stress_field_net'  # 模型保存路径
    batch_size = 16
    num_epochs = 1000
    learning_rate = 0.0001  # 增加学习率

    # 训练模型
    train_model(data1_path, data2_path, model_path, batch_size, num_epochs, learning_rate)