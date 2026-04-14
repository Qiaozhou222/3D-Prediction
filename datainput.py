"""
数据输入模块

该模块实现了粒子数据的加载和处理：
1. 从Excel文件读取粒子位置和半径
2. 将粒子映射到256x256的图像
3. 加载对应的应力场图像
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from PIL import Image
import matplotlib.pyplot as plt


class ParticleInput(Dataset):
    def __init__(self, data1_path, data2_path, data_type='image', augment=False):
        """
        粒子数据输入类
        
        参数:
            data1_path: 数据文件路径（Excel文件或粒子图像文件夹）
            data2_path: 包含应力场图像的文件夹路径
            data_type: 数据类型，'excel'表示从Excel读取粒子数据，'image'表示直接读取粒子图像
            augment: 是否启用数据增强，默认为True
        """
        self.data1_path = data1_path
        self.data2_path = data2_path
        self.data_type = data_type  # 'excel' 或 'image'
        self.augment = augment
        
        # 获取应力场图像文件
        self.image_files = sorted(
            [f for f in os.listdir(data2_path) if f.endswith('.png')],
            key=lambda x: int(x.split('.')[0])
        )
        
        # 根据数据类型获取相应的数据文件
        if data_type == 'excel':
            # 从Excel文件读取粒子数据
            self.data_files = sorted(
                [f for f in os.listdir(data1_path) if f.endswith('.xlsx')],
                key=lambda x: int(x.split('.')[0])
            )
            # 验证文件对应关系
            for data_file, image_file in zip(self.data_files, self.image_files):
                data_num = int(data_file.split('.')[0])
                image_num = int(image_file.split('.')[0])
                if data_num != image_num:
                    raise ValueError(f"File number mismatch: {data_file} and {image_file}")
        else:  # data_type == 'image'
            # 直接读取粒子图像
            self.particle_image_files = sorted(
                [f for f in os.listdir(data1_path) if f.endswith('.png')],
                key=lambda x: int(x.split('.')[0])
            )
            # 验证文件对应关系
            for particle_file, image_file in zip(self.particle_image_files, self.image_files):
                particle_num = int(particle_file.split('.')[0])
                image_num = int(image_file.split('.')[0])
                if particle_num != image_num:
                    raise ValueError(f"File number mismatch: {particle_file} and {image_file}")
        
        # 图像大小
        self.image_size =256
        
    def __len__(self):
        if self.data_type == 'excel':
            return len(self.data_files) * 4 if self.augment else len(self.data_files)
        else:  # self.data_type == 'image'
            return len(self.particle_image_files) * 4 if self.augment else len(self.particle_image_files)
    
    def create_particle_image(self, particle_data):
        """
        将粒子数据转换为256x256的图像
        
        参数:
            particle_data: 粒子数据 [num_particles, 3] (x, y, radius)
            
        返回:
            particle_image: 粒子图像 [1, 256, 256]
        """
        # 创建空白图像，初始值为1.0（白色背景表示基体）
        image = np.full((self.image_size, self.image_size), 0.3, dtype=np.float32)
        w=1.5
        # 将粒子映射到图像
        for x, y, radius in particle_data:
            # 将坐标缩放到[0, 255]，并上下翻转y坐标
            x = int(x * (self.image_size/w))
            y = int((w - y) * (self.image_size/w))  # 翻转y坐标
            radius = int(radius * (self.image_size/w))
            
            # 确保坐标在有效范围内
            x = max(0, min(x, self.image_size-1))
            y = max(0, min(y, self.image_size-1))
            
            # 在图像上绘制粒子
            for i in range(max(0, x-radius), min(self.image_size, x+radius+1)):
                for j in range(max(0, y-radius), min(self.image_size, y+radius+1)):
                    # 计算到粒子中心的距离
                    distance = np.sqrt((i-x)**2 + (j-y)**2)
                    if distance <= radius:
                        # 粒子内部设为0.0（黑色表示颗粒）
                        image[j, i] = 0.0
        
        return torch.from_numpy(image).unsqueeze(0)  # [1, 256, 256]
    
    def load_particle_image(self, image_path):
        """
        加载粒子图像（颗粒为黑色0，基体为白色0.3）
        
        参数:
            image_path: 粒子图像文件路径
            
        返回:
            particle_image: 粒子图像 [1, 256, 256]
        """
        # 打开图像并转换为灰度图
        image = Image.open(image_path).convert('L')
        # 调整大小为256x256
        image = image.resize((self.image_size, self.image_size))
        # 转换为numpy数组
        image_array = np.array(image, dtype=np.float32)
        # 将白色(255)映射为0.3，黑色(0)保持不变
        # 使用线性映射: 0(黑色) -> 0, 255(白色) -> 0.3
        image_array = (image_array / 255.0) * 0.3
        return torch.from_numpy(image_array).unsqueeze(0)  # [1, 256, 256]
    
    def __getitem__(self, idx):
        """
        获取单个样本数据
        
        参数:
            idx: 样本索引
            
        返回:
            particle_image: 粒子图像 [1, 256, 256]
            stress_field: 应力场图像 [1, 256, 256]
        """
        if self.augment:
            original_idx = idx // 4
            transform_type = idx % 4
        else:
            original_idx = idx
            transform_type = 0
    
        # 根据数据类型加载粒子数据
        if self.data_type == 'excel':
            # 读取Excel文件中的粒子数据
            particle_data = pd.read_excel(
                os.path.join(self.data1_path, self.data_files[original_idx]),
                sheet_name=0,
                header=None
            ).values
            
            # 创建粒子图像
            particle_image = self.create_particle_image(particle_data)
        else:  # self.data_type == 'image'
            # 直接加载粒子图像
            particle_image_path = os.path.join(self.data1_path, self.particle_image_files[original_idx])
            particle_image = self.load_particle_image(particle_image_path)
        
        # 读取对应的应力场图像
        img_path = os.path.join(self.data2_path, self.image_files[original_idx])
        stress_field = Image.open(img_path).convert('L')
        stress_field = stress_field.resize((self.image_size, self.image_size))
        stress_field = np.array(stress_field, dtype=np.float32) / 255.0
        stress_field = torch.from_numpy(stress_field).unsqueeze(0)  # [1, 256, 256]
        
        # 应用数据增强
        if self.augment and transform_type == 1:
            # 左右翻转
            particle_image = torch.flip(particle_image, dims=[2])
            stress_field = torch.flip(stress_field, dims=[2])
        elif self.augment and transform_type == 2:
            # 上下翻转
            particle_image = torch.flip(particle_image, dims=[1])
            stress_field = torch.flip(stress_field, dims=[1])
        elif self.augment and transform_type == 3:
            # 旋转180度
            particle_image = torch.rot90(particle_image, k=2, dims=[1, 2])
            stress_field = torch.rot90(stress_field, k=2, dims=[1, 2])
    
        return particle_image, stress_field
    
    @staticmethod
    def collate_fn(batch):
        """
        批处理函数
        
        参数:
            batch: 批数据列表
            
        返回:
            particle_images: 粒子图像 [batch_size, 1, 256, 256]
            stress_fields: 应力场图像 [batch_size, 1, 256, 256]
        """
        particle_images = []
        stress_fields = []
        
        for particle_image, stress_field in batch:
            particle_images.append(particle_image)
            stress_fields.append(stress_field)
        
        return torch.stack(particle_images), torch.stack(stress_fields)