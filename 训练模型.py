import math
import torch
import time
import os
import torch.nn as nn
from LSTM import LSTM
from 数据集 import WeatherDataset
from torch.utils.data import random_split, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCH = 100
SAVE_EPOCH = 10 # 每隔多少个epoch保存一次模型
LR = 1e-3
MIN_LR = 1e-7 # 最小学习率
BATCH_SIZE = 32
weiht = 1e-5 # 权重衰减
val_rate = 0.2 # 验证集比例
test_rate = 0.1 # 测试集比例
w1, w2, w3, w4 = 1, 1, 1, 1
t = time.perf_counter()
last_epoch = -1 # 模型参数加载从哪里加载
ckpt_path = './weights/LSTM.pth' # 模型加载路径

ds = WeatherDataset()

total_ds_len = len(ds)

train_ds_len = int((1 - (val_rate + test_rate)) * total_ds_len)
val_ds_len = int(total_ds_len * val_rate)
test_ds_len = int(total_ds_len * test_rate)

train_ds, val_ds, test_ds = random_split(ds, [train_ds_len,val_ds_len,test_ds_len])

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

train_batch_len = math.ceil(len(train_ds) / BATCH_SIZE)
val_batch_len = math.ceil(len(val_ds) / BATCH_SIZE)
test_batch_len = math.ceil(len(test_ds) / BATCH_SIZE)

print(f"数据集大小：{total_ds_len}")
print(f"训练集大小{len(train_ds)}")
print(f"验证集大小{len(val_ds)}")
print(f"测试集大小{len(test_ds)}")
print(f"训练批次:{train_batch_len}")
print(f"验证批次:{val_batch_len}")
print(f"测试批次:{test_batch_len}")

model =LSTM()

try:
    # model.load_state_dict(torch.load('./weights/LSTM.pth', map_location=device, weights_only=True))
    # 加载检查点
    checkpoint = torch.load(ckpt_path)
    # 加载模型参数
    model.load_state_dict(checkpoint['model_params'])
    # 加载优化器参数
    optimizer.load_state_dict(checkpoint['optimizer'])
    # 加载学习率调度器的 last_epoch
    last_epoch = checkpoint['last_epoch']
    print("模型加载成功")
except:
    print("未找到模型")

model.to(device)

smooth_l1_loss = nn.SmoothL1Loss()
cross_entropy_loss = nn.CrossEntropyLoss()
bec_loss = nn.BCEWithLogitsLoss()

def loss_fn(y, label):
    # y: 模型的预测值 (N, L, 41)
    # 前 5 个是回归任务，所以前五个输出 5 个特征，代表预测的 最高最低温度，平均温度温差 湿度
    # 接下来的 9 + 9 = 18 个特征代表预测的 多分类 天气
    # 接下来的 8 + 8 = 16 个特征代表预测的 多分类 风向
    # 接下来的 1 + 1 = 2 个特征代表 二分类任务的 风速
    # 模型的每条数据应该预测 5 + 18 + 16 + 2 = 41 个特征
    # label: 真实值 (N, L, 11)
    # 回归任务的损失
    loss1 = smooth_l1_loss(y[..., :5], label[..., :5])

    # 天气的多分类损失
    tmp1 = y[..., 5:23]
    tmp2 = label[..., 5:7]
    # 分类数据变形，拆分出两组9分类的形状
    # 之所以进行变形，这里是需要保证数据的顺序和索引的顺序能够对上
    tmp1 = tmp1.reshape(tmp1.shape[0],tmp1.shape[1], 2, 9)
    weather_y = tmp1.reshape(-1, 9)

    # 将标签展平成一个列表
    weather_label = tmp2.reshape(-1)

    loss2 = cross_entropy_loss(weather_y, weather_label.long())

    # 风向的多分类损失
    tmp1 = y[..., 23:39]
    tmp2 = label[..., 7:9]
    tmp1 = tmp1.reshape(tmp1.shape[0], tmp1.shape[1], 2, 8)
    wind_direction_y = tmp1.reshape(-1, 8)
    wind_direction_label = tmp2.reshape(-1)
    loss3 = cross_entropy_loss(wind_direction_y, wind_direction_label.long())

    # 风速的二分类损失
    loss4 = bec_loss(y[..., 39:], label[..., 9:])
    return w1 * loss1 + w2 * loss2 + w3 * loss3 + w4 * loss4


optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=weiht)

# 余弦退火
lr_scheduler = CosineAnnealingLR(
    optimizer=optimizer,
    T_max=EPOCH,
    eta_min=MIN_LR,
    last_epoch=last_epoch
)


def train():
    print("开始训练")
    train_loss = 0
    count = 0
    model.train()
    for i, (inpt, label) in enumerate(train_dl):
        inpt, label = inpt.to(device), label.to(device)
        optimizer.zero_grad()
        y, h, c = model(inpt)
        loss = loss_fn(y, label)
        train_loss += loss.item()
        count += 1
        loss.backward()
        optimizer.step()
        # if (i + 1) % 5 == 0:
        #     # print(f"当前梯度：{optimizer}")
        #     print(f"训练批次:[{i + 1}/{train_batch_len}] loss: {train_loss / count}")
    print(f"结束训练,loss:{train_loss / count}")
    return train_loss / count


def valid():
    print("开始验证")
    model.eval()
    val_loss = 0
    count = 0
    with torch.no_grad():
        for inpt, label in val_dl:
            inpt, label = inpt.to(device), label.to(device)
            y, h, c = model(inpt)
            loss = loss_fn(y, label)
            val_loss += loss.item()
            count += 1
    print(f"结束验证 loss:{val_loss / count}")
    return val_loss / count


# for epoch in range(last_epoch + 1, EPOCH):
#     print(f"当前lr:{lr_scheduler.get_last_lr()}")
#     train_loss = train()
#     val_loss = valid()
#     if (epoch + 1) % SAVE_EPOCH == 0:
#         checkpoint = {
#             'model_params': model.state_dict(),
#             'optimizer': optimizer.state_dict(),
#             'last_epoch': lr_scheduler.last_epoch
#         }
#         #  保存检查点
#         torch.save(checkpoint,os.path.join('weights', f'model_{lr_scheduler.last_epoch + 1}.ckpt'))
#     print(f"EPOCH:{epoch + 1}/{EPOCH},Train loss:{train_loss},Validation loss:{val_loss}")
#     lr_scheduler.step()
#
# torch.save(model.state_dict(), './weights/LSTM.pth')
# print("模型保存成功！")
# total_seconds = time.perf_counter() - t
# minutes = int(total_seconds // 60)
# seconds = total_seconds % 60
# print(f"整个模型训练共花费{minutes}分{seconds:.2f}秒")

print("模型评价")
print("--" * 30)
threshold = 0.5 # 温度误差在0.5℃以内算正确
try:
    model.load_state_dict(torch.load('./weights/LSTM.pth', map_location=device, weights_only=True))
    print("模型加载成功")
except:
    print("未找到模型")
    exit()

model.eval()
model.to(device)
with torch.no_grad():
    correct = 0
    count = 0

    for inpt, label in test_dl:
        y,h,c = model(inpt)
        N, L = y.shape[0], y.shape[1]
        count += N*L

        # y(N,5,41),label(N,5,11)
        y1 = y[...,:5]
        lab1 = label[...,:5]


        y2 = y[..., 5:23]
        tem2 = y2.reshape(y2.shape[0],y2.shape[1], 2, 9)
        tem2 = torch.argmax(tem2, -1)
        lab2 = label[..., 5:7]

        y3 = y[..., 23:39]
        tem3 = y3.reshape(y3.shape[0],y3.shape[1], 2, 8)
        tem3 = torch.argmax(tem3, -1)
        lab3 = label[..., 7:9]

        y4 = y[..., 39:]
        tem4 = torch.sigmoid(y4 > 0.5)
        lab4 = label[..., 9:]

        y1_mask = torch.abs(y1 - lab1) < threshold
        correct1 = torch.count_nonzero(y1_mask).item()

        y2_mask = tem2 == lab2
        correct2 = torch.count_nonzero(y2_mask).item()

        y3_mask = tem3 == lab3
        correct3 = torch.count_nonzero(y3_mask).item()

        y4_mask = y4 == lab4
        correct4 = torch.count_nonzero(y4_mask).item()

        correct += (correct1 + correct2 + correct3 + correct4)


    P = correct/count*11
    print(f"准确率：{P:.2f}%")











