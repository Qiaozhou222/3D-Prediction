"""
复合材料二维细观模型应力场预测模型

该模块实现了基于卷积神经网络的应力场预测模型，主要包含以下组件：
1. 编码器：处理输入图像，提取特征
2. 解码器：生成应力场预测
3. 边缘注意力机制：增强颗粒边缘特征提取
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class EdgeAttention(nn.Module):
    """
    边缘注意力模块：增强颗粒边缘特征的提取
    使用卷积操作检测边缘，并生成注意力权重
    """
    def __init__(self, in_channels):
        super(EdgeAttention, self).__init__()
        # 边缘检测卷积核，使用3x3卷积模拟边缘检测算子
        self.edge_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        # 通道注意力，用于调整不同通道的重要性
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        # 初始化边缘检测卷积权重为Sobel算子
        self._init_edge_weights()

    def _init_edge_weights(self):
        # 使用Sobel算子初始化边缘检测卷积核
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        # 组合x和y方向的边缘检测
        sobel = (sobel_x + sobel_y) / 2

        # 为每个通道初始化相同的边缘检测权重
        with torch.no_grad():
            for i in range(self.edge_conv.weight.size(0)):
                self.edge_conv.weight[i, 0] = sobel

    def forward(self, x):
        # 检测边缘
        edge_features = self.edge_conv(x)
        # 计算边缘特征的激活
        edge_attention = torch.sigmoid(edge_features)
        # 生成通道注意力权重
        channel_weights = self.channel_att(x)
        # 结合空间和通道注意力
        out = x * edge_attention * channel_weights
        # 残差连接，保留原始特征
        out = out + x
        return out

class Encoder(nn.Module):
    """
    编码器：处理输入图像，提取特征
    输入: 256×256×in_channels
    输出: 6个特征图用于跳跃连接，特征通道从64到2048
    """
    def __init__(self, in_channels=1):
        super(Encoder, self).__init__()

        # 黄色模块(卷积 + Leaky ReLU) - 无BatchNorm
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        # 添加边缘注意力模块 - 用于低层次特征的边缘增强
        self.edge_att1 = EdgeAttention(64)

        # 蓝色模块(卷积 + 批量归一化 + Leaky ReLU)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.edge_att2 = EdgeAttention(128)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.edge_att3 = EdgeAttention(256)

        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(512)
        self.edge_att4 = EdgeAttention(512)

        self.conv5 = nn.Conv2d(512, 1024, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(1024)

        # 新增蓝色模块扩展至2048通道
        self.conv6 = nn.Conv2d(1024, 2048, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(2048)

        # 下采样
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        # 第一层: 黄色模块 - 256×256×in_channels → 256×256×64
        x1 = F.leaky_relu(self.conv1(x))
        # 应用边缘注意力增强颗粒边缘特征
        x1 = self.edge_att1(x1)

        # 第二层: 蓝色模块 + 下采样 - 256×256×64 → 128×128×128
        x = self.pool(x1)
        x2 = F.leaky_relu(self.bn2(self.conv2(x)))
        # 应用边缘注意力
        x2 = self.edge_att2(x2)

        # 第三层: 蓝色模块 + 下采样 - 128×128×128 → 64×64×256
        x = self.pool(x2)
        x3 = F.leaky_relu(self.bn3(self.conv3(x)))
        # 应用边缘注意力
        x3 = self.edge_att3(x3)

        # 第四层: 蓝色模块 + 下采样 - 64×64×256 → 32×32×512
        x = self.pool(x3)
        x4 = F.leaky_relu(self.bn4(self.conv4(x)))
        # 应用边缘注意力
        x4 = self.edge_att4(x4)

        # 第五层: 蓝色模块 + 下采样 - 32×32×512 → 16×16×1024
        x = self.pool(x4)
        x5 = F.leaky_relu(self.bn5(self.conv5(x)))

        # 第六层: 蓝色模块 + 下采样 - 16×16×1024 → 8×8×2048
        x = self.pool(x5)
        x6 = F.leaky_relu(self.bn6(self.conv6(x)))

        return x1, x2, x3, x4, x5, x6

class Decoder(nn.Module):
    """
    解码器：生成应力场预测
    输入: 编码器输出的6个特征图
    输出: 256×256×1的应力场预测
    """
    def __init__(self):
        super(Decoder, self).__init__()

        # 通道转换卷积层，用于处理最高层特征
        self.conv2048to1024 = nn.Conv2d(2048, 1024, kernel_size=1)
        self.conv1024to512 = nn.Conv2d(1024, 512, kernel_size=1)
        self.conv512to256 = nn.Conv2d(512, 256, kernel_size=1)
        self.conv256to128 = nn.Conv2d(256, 128, kernel_size=1)
        self.conv128to64 = nn.Conv2d(128, 64, kernel_size=1)
        self.conv64to32 = nn.Conv2d(64, 32, kernel_size=1)
        self.bn2048to1024 = nn.BatchNorm2d(1024)
        self.bn1024to512 = nn.BatchNorm2d(512)
        self.bn512to256 = nn.BatchNorm2d(256)
        self.bn256to128 = nn.BatchNorm2d(128)
        self.bn128to64 = nn.BatchNorm2d(64)
        self.bn64to32 = nn.BatchNorm2d(32)

        # 上采样模块 - 紫色模块(转置卷积)
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up5 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        # 修改最后一个上采样层，使用kernel_size=1保持尺寸不变
        self.up6 = nn.Conv2d(32, 1, kernel_size=1)

        # 卷积模块 - 紫色模块(卷积 + 批量归一化 + ReLU)
        self.conv1 = nn.Conv2d(1024, 512, kernel_size=3, padding=1)  # 512 + 512 = 1024
        self.bn1 = nn.BatchNorm2d(512)
        self.conv2 = nn.Conv2d(512, 256, kernel_size=3, padding=1)    # 256 + 256 = 512
        self.bn2 = nn.BatchNorm2d(256)
        self.conv3 = nn.Conv2d(256, 128, kernel_size=3, padding=1)    # 128 + 128 = 256
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 64, kernel_size=3, padding=1)      # 64 + 64 = 128
        self.bn4 = nn.BatchNorm2d(64)
        self.conv5 = nn.Conv2d(64, 32, kernel_size=3, padding=1)      # 32 + 32 = 64
        self.bn5 = nn.BatchNorm2d(32)

        # Dropout层
        self.dropout = nn.Dropout(0.5)

        # 添加边缘注意力模块到解码器，进一步增强边缘特征
        self.edge_att_low = EdgeAttention(64)  # 用于低层特征

    def forward(self, x1, x2, x3, x4, x5, x6):
        # 处理最高层特征：2048→1024（不跳跃连接）
        x = F.relu(self.bn2048to1024(self.conv2048to1024(x6)))
        x = self.dropout(x)

        # 第一层转置卷积: 8×8×1024 → 16×16×512
        x = self.up1(x)
        # 通道转换：1024→512，然后跳跃连接
        x5_converted = F.relu(self.bn1024to512(self.conv1024to512(x5)))
        x = torch.cat([x, x5_converted], dim=1)
        x = F.relu(self.bn1(self.conv1(x)))

        # 第二层转置卷积: 16×16×512 → 32×32×256
        x = self.up2(x)
        # 通道转换：512→256，然后跳跃连接
        x4_converted = F.relu(self.bn512to256(self.conv512to256(x4)))
        x = torch.cat([x, x4_converted], dim=1)
        x = F.relu(self.bn2(self.conv2(x)))

        # 第三层转置卷积: 32×32×256 → 64×64×128
        x = self.up3(x)
        # 通道转换：256→128，然后跳跃连接
        x3_converted = F.relu(self.bn256to128(self.conv256to128(x3)))
        x = torch.cat([x, x3_converted], dim=1)
        x = F.relu(self.bn3(self.conv3(x)))

        # 第四层转置卷积: 64×64×128 → 128×128×64
        x = self.up4(x)
        # 通道转换：128→64，然后跳跃连接
        x2_converted = F.relu(self.bn128to64(self.conv128to64(x2)))
        x = torch.cat([x, x2_converted], dim=1)
        x = F.relu(self.bn4(self.conv4(x)))
        # 在解码器中应用边缘注意力，进一步增强边缘特征
        x = self.edge_att_low(x)

        # 第五层转置卷积: 128×128×64 → 256×256×32
        x = self.up5(x)
        # 通道转换：64→32，然后跳跃连接
        x1_converted = F.relu(self.bn64to32(self.conv64to32(x1)))
        x = torch.cat([x, x1_converted], dim=1)
        x = F.relu(self.bn5(self.conv5(x)))

        # 输出层: 256×256×32 → 256×256×1
        x = self.up6(x)

        return x

class StressFieldNet(nn.Module):
    """
    完整的应力场预测网络（带边缘注意力机制）
    输入: 256×256×in_channels的复合材料细观结构图像
    输出: 256×256×1的应力场预测

    特点：
    - 引入边缘注意力机制，增强颗粒边缘特征提取
    - 保留U-Net的跳跃连接结构，同时专注于边缘区域的应力分布
    """
    def __init__(self, in_channels=1):
        super(StressFieldNet, self).__init__()
        self.encoder = Encoder(in_channels)
        self.decoder = Decoder()

    def forward(self, x):
        # 编码路径
        x1, x2, x3, x4, x5, x6 = self.encoder(x)

        # 解码路径
        x = self.decoder(x1, x2, x3, x4, x5, x6)

        return x