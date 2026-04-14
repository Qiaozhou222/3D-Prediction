import torch
import argparse

from datainput import ParticleInput
from UCNNmodel import StressFieldNet
from train import train, evaluation

"""
主程序入口 - 应力场预测模型训练

功能:
1. 解析命令行参数
2. 初始化数据集和模型
3. 执行训练和验证循环
4. 保存最佳模型
"""
parser = argparse.ArgumentParser(description='input parameters for training')
'''
训练相关参数
'''
parser.add_argument('--use_GPU', default=True, type=bool,
                    help='是否使用GPU进行训练')
parser.add_argument('--inputs_num', default=3, type=int,
                    help='the number of input features (x, y, radius)')
parser.add_argument('--bs', default=32, type=int,
                    help='batch size')
parser.add_argument('--EPOCH', default=200, type=int,
                    help='total epoch set for training')
parser.add_argument('--lr', default=3e-3, type=float,
                    help='learning rate')
parser.add_argument('--save_path', default='./best_model/', type=str,
                    help='save path of best model')
'''
数据相关参数
'''
parser.add_argument('--train_file_path', default='./data/train/',
                     type=str, help='path of train file')
parser.add_argument('--train_filelist', default=[0,1,2,3],
                     type=list, help='num of train file')
parser.add_argument('--test_file_path', default='./data/val/',
                     type=str, help='path of test file')
parser.add_argument('--test_filelist', default=[0,1],
                     type=list, help='num of test file')
args = parser.parse_args()

# 初始化训练数据集
# 参数:
#   path_read: 训练数据路径
#   path_list: 训练文件列表
#   bs: 批处理大小
train_dataset = ParticleInput(path_read = args.train_file_path,
                          path_list = args.train_filelist,
                          bs = args.bs)
test_dataset = ParticleInput(path_read = args.test_file_path,
                         path_list = args.test_filelist,
                         bs = args.bs,
                         inputs_datamax = train_dataset.inputs_datamax,
                         inputs_datamin = train_dataset.inputs_datamin,
                         targets_datamax = train_dataset.targets_datamax,
                         targets_datamin = train_dataset.targets_datamin)

# 初始化模型
model = StressFieldNet(args.inputs_num)
if args.use_GPU:
    model.cuda()

# 定义损失函数和优化器
criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, verbose=True, patience=20, cooldown=8, min_lr=1e-5)

# 训练循环
# 流程:
# 1. 设置当前epoch
# 2. 执行训练并计算训练损失
# 3. 执行验证并计算验证损失
# 4. 调整学习率
# 5. 保存最佳模型
test_loss_minimum = float('inf')
for epoch in range(args.EPOCH):
    train_dataset.set_epoch(epoch)
    train_loss = train(model, train_dataset, optimizer, criterion, args)
    test_loss = evaluation(model, test_dataset, criterion, args)
    print(f'epoch:{epoch} train_loss:{train_loss} test_loss:{test_loss}')
    scheduler.step(test_loss)
    if test_loss < test_loss_minimum:
        test_loss_minimum = test_loss
        state = {'net':model.state_dict(),
                 'optimizer':optimizer.state_dict(),
                 'epoch':epoch}
        torch.save(state, args.save_path+'best_model.pth')
        print('best model saved!')