"""
应力场预测模块

该模块使用训练好的模型预测粒子系统的应力场分布，
并与原始应力场进行可视化对比。
"""
import torch
import numpy as np
from UCNNmodel import StressFieldNet
from datainput import ParticleInput
import matplotlib.pyplot as plt
import os
import scipy.stats as stats
import matplotlib.gridspec as gridspec
import pandas as pd

# 存储R²值的列表
r2_values = []

def predict_stress_field(model, particle_image, device):
    """
    使用训练好的模型预测应力场
    
    参数:
        model: 训练好的应力场预测模型
        particle_image: 粒子图像 [1, 256, 256]
        device: 计算设备 (CPU/GPU)
    
    返回:
        predicted_stress: 预测的应力场 numpy数组
    """
    model.eval()
    with torch.no_grad():
        # 将数据移到设备上
        particle_image = particle_image.to(device)
        
        # 预测
        predicted_stress = model(particle_image)
        
        # 将预测结果转换为numpy数组
        predicted_stress = predicted_stress.cpu().numpy()


    return predicted_stress

def visualize_results(particle_image, original_stress, predicted_stress, save_path):
    """
    可视化原始应力场和预测应力场的对比
    
    参数:
        particle_image: 粒子图像
        original_stress: 原始应力场
        predicted_stress: 预测的应力场
        save_path: 图像保存路径
    """
    # 确定应力场的上下限
    vmin = 0
    vmax = 1

    plt.figure(figsize=(20, 5))

    # 展平数组
    original_flat = original_stress.flatten()
    predicted_flat = predicted_stress.flatten()
    particle_flat = particle_image.squeeze().flatten()

    # 区分颗粒和基体
    particle_indices = particle_flat > 0
    matrix_indices = ~particle_indices

    # 计算 R^2 (使用标准定义: 1 - (SS_res / SS_tot))
    ss_res = np.sum((predicted_flat - original_flat) ** 2)
    ss_tot = np.sum((original_flat - np.mean(original_flat)) ** 2)
    # 避免除以零
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    # 确保R²在合理范围内
    r_squared = max(0, min(1, r_squared))
    r2_values.append(r_squared)
    gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 1])

    # 显示原始应力场，颜色风格改为 jet
    plt.subplot(141)
    plt.imshow( original_stress.squeeze(), cmap='jet', vmin=0, vmax=1)
    plt.xticks([])
    plt.yticks([])
    plt.colorbar(shrink=0.7)


    # 显示预测应力场
    plt.subplot(142)
    plt.imshow(predicted_stress.squeeze(), cmap='jet', vmin=0, vmax=1)
    plt.xticks([])
    plt.yticks([])
    plt.colorbar(shrink=0.7)

    
    # 计算并显示误差场图
    error_field = np.abs(original_stress - predicted_stress.squeeze())
    # 确保 error_field 是二维数组
    error_field = error_field.squeeze()
    error_vmin = np.min(error_field)
    error_vmax = np.max(error_field)
    plt.subplot(143)
    plt.imshow(error_field, cmap='jet', vmin=0, vmax=0.2)
    plt.colorbar(shrink=0.7)
    plt.xticks([])
    plt.yticks([])


    # 绘制相关性散点图
    ax1 = plt.subplot(gs[3])
    # 设置坐标轴范围为0到1
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    # 确保坐标轴长度相同，图形为正方形
    ax1.set_aspect('equal', adjustable='box')
    # 只显示坐标轴刻度，不显示数值标签
    ax1.set_xticks([])
    ax1.set_yticks([])
    # 绘制数据点
    plt.scatter(original_flat[particle_indices], predicted_flat[particle_indices], color='red', label='Particles', s=1)
    plt.scatter(original_flat[matrix_indices], predicted_flat[matrix_indices], color='blue', label='Matrix', s=1)
    # 绘制y=x参考线，确保是45度对角线
    plt.plot([0, 1], [0, 1], 'k--')
    # 添加R²和MAE文本
    mae = np.mean(np.abs(original_flat - predicted_flat))
    plt.text(0.05, 0.95, f'R² = {r_squared:.4f}', transform=ax1.transAxes, verticalalignment='top', fontsize=10)
    plt.text(0.05, 0.85, f'MAE = {mae:.4f}', transform=ax1.transAxes, verticalalignment='top', fontsize=10)
    

    
    # 保存图像
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    

def main():
    """
    主函数 - 执行应力场预测流程
    
    流程:
    1. 初始化设备和模型
    2. 加载训练好的模型参数
    3. 对测试集每个样本进行预测
    4. 可视化并保存对比结果
    5. 计算并输出预测误差
    """
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # 加载数据集
    dataset = ParticleInput("E:\pydaima\\3D最终\CNN预训练\图像1","E:\pydaima\\3D最终\CNN预训练\图像2")
    
    # 初始化模型
    model = StressFieldNet().to(device)
    
    # 修改此处，显式设置 weights_only=True
    model.load_state_dict(torch.load('E:\pydaima\\3D最终\CNN预训练\models-E0.1-bian\stress_field_net_epoch60.pth', map_location=device, weights_only=True))

    output_dir = 'predictions-0.1'
    os.makedirs(output_dir, exist_ok=True)
    
    # 对测试集中的每个样本进行预测
    for idx in range(len(dataset)):
        # 获取数据
        particle_image, stress_field = dataset[idx]
        
        # 确保 stress_field 是 numpy.ndarray 类型
        if isinstance(stress_field, torch.Tensor):
            stress_field = stress_field.numpy()
        
        # 预测应力场
        predicted_stress = predict_stress_field(model, particle_image.unsqueeze(0), device)
    
        # 可视化并保存结果
        save_path = os.path.join(output_dir, f'comparison_{idx+1}.png')
        visualize_results(particle_image, stress_field, predicted_stress, save_path)
        
        # 打印进度
        print(f'Processed sample {idx+1}/{len(dataset)}')
        
        # 计算误差
        # 确保形状匹配
        predicted_stress_squeezed = predicted_stress.squeeze()
        
        # 计算MSE和MAE
        mse = np.mean((stress_field - predicted_stress_squeezed)**2)
        mae = np.mean(np.abs(stress_field - predicted_stress_squeezed))
        
        # 计算R²（与visualize_results函数中保持一致的计算方法）
        ss_res = np.sum((predicted_stress_squeezed - stress_field) ** 2)
        ss_tot = np.sum((stress_field - np.mean(stress_field)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        r_squared = max(0, min(1, r_squared))
        
        # 确保r2_values列表长度与样本数一致
        if len(r2_values) <= idx:
            r2_values.extend([0] * (idx - len(r2_values) + 1))
        r2_values[idx] = r_squared
        
        print(f'Sample {idx+1}:')
        print(f'  Mean Squared Error: {mse:.6f}')
        print(f'  Mean Absolute Error: {mae:.6f}')
        print(f'  R² Score: {r_squared:.6f}')

    # 计算整体平均指标
    if len(r2_values) > 0:
        avg_r2 = np.mean(r2_values)
        print(f'\nOverall average R²: {avg_r2:.6f}')
    
    # 将R2值、MAE值、真实场平均值和预测场平均值保存到Excel
    mae_values = []
    true_avg_values = []
    pred_avg_values = []
    # 在第一次预测时已经生成了r2_values，这里只需计算MAE和平均值
    for i in range(len(dataset)):
        _, stress_field = dataset[i]
        # 确保stress_field是numpy数组
        if isinstance(stress_field, torch.Tensor):
            stress_field = stress_field.cpu().numpy()
        # 使用已经计算好的预测结果，避免重复计算
        predicted_stress = predict_stress_field(model, dataset[i][0].unsqueeze(0), device).squeeze()
        mae_values.append(np.mean(np.abs(stress_field - predicted_stress)))
        true_avg_values.append(np.mean(stress_field))
        pred_avg_values.append(np.mean(predicted_stress))
    
    # 确保r2_values列表长度与样本数一致
    if len(r2_values) < len(dataset):
        r2_values.extend([0] * (len(dataset) - len(r2_values)))
    
    df = pd.DataFrame({'Sample Index': range(1, len(dataset) + 1), 
                      'R2 Value': r2_values,
                      'MAE': mae_values,
                      'True Field Average': true_avg_values,
                      'Predicted Field Average': pred_avg_values})
    df.to_excel('prediction_metrics.xlsx', index=False)
    print('\nMetrics saved to prediction_metrics.xlsx')

if __name__ == '__main__':
    main()