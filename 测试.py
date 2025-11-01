import torch
from LSTM import LSTM
import torch.nn as nn
from 数据集 import WeatherDataset
from torch.utils.data import random_split, DataLoader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

test_rate = 0.1

ds = WeatherDataset()

total_ds_len = len(ds)

test_ds_len = int(total_ds_len * test_rate)
train_ds_len = (total_ds_len - test_ds_len)

train_ds, test_ds = random_split(ds, [train_ds_len, test_ds_len])

model = LSTM()

try:
    model.load_state_dict(torch.load('./weights/LSTM.pth', map_location=device, weights_only=True))
    print("模型加载成功")
except:
    print("未找到模型")
    exit()

model.eval()
model.to(device)
# print(test_ds[0])
# with torch.no_grad():
#     # for inpt, label in test_ds[0]:
#         inpt, label = test_ds[0][0], test_ds[0][1]
#         inpt, label = inpt.to(device), label.to(device)
#         inpt = inpt.unsqueeze(0)
#         y, h, c = model(inpt)
#
#         print(y.shape)
#         y = y[:,-1,:]
x = torch.tensor([0.32,0.24,0.08,0.28,0.74,0,0,5,0,0,0])
x = x.reshape(1,1,11)
with torch.no_grad():
    inpt = x
    inpt= inpt.to(device)
    # inpt = inpt.unsqueeze(0)
    y, h, c = model(inpt)


def temp_norm2(temp, current_min, current_max, target_min, target_max):
    _current_max = current_max - current_min
    _temp = temp - current_min
    rate = _temp / _current_max
    _target_max = target_max - target_min
    x = rate * _target_max
    x = x + target_min
    return x

# 解码预测结果
def predict_net_day(y):
    weathers = ['晴', '多云', '阴', '阵雨', '雷阵雨', '小雨', '中雨', '大雨', '暴雨']
    wind_directions = ['东风', '西风', '南风', '北风', '东北风', '东南风', '西北风', '西南风']
    wind_speeds = ['<3级', '3-4级']

    # 温度相关特征（反归一化）
    y = y.reshape(-1)
    temp_features = y[:5].cpu().numpy()
    high_temp = temp_norm2(temp_features[0], -1, 1, -100, 100)  # 最高温度
    low_temp = temp_norm2(temp_features[1], -1, 1, -100, 100)  # 最低温度
    temp_span = temp_norm2(temp_features[2], -1, 1, -100, 100)  # 温差
    mean_temp = temp_norm2(temp_features[3], -1, 1, -100, 100)  # 平均温度
    humidity = temp_features[4] * 100  # 湿度百分比
    # 天气类型
    weather_logits = y[5:23].reshape(2,9)
    weather_from = torch.argmax(weather_logits[0]).item()
    weather_to = torch.argmax(weather_logits[1]).item()

    # 风向
    wind_direction_logits = y[23:39].reshape(2,8)
    wind_direction_from = torch.argmax(wind_direction_logits[0]).item()
    wind_direction_to = torch.argmax(wind_direction_logits[1]).item()

    # 风速（二分类）
    wind_speed_logits = torch.sigmoid(y[39:])
    wind_speed_from = 1 if wind_speed_logits[0] > 0.5 else 0
    wind_speed_to = 1 if wind_speed_logits[1] > 0.5 else 0
    return {
        '最高温度': high_temp.item(),
        '最低温度': low_temp.item(),
        '温差':temp_span.item(),
        '平均温度': mean_temp.item(),
        '天气':  f'{weathers[weather_from]}转{weathers[weather_to]}' if weather_from != weather_to else weathers[weather_from],
        '风向': f'{wind_directions[wind_direction_from]}转{wind_directions[wind_direction_to]}' if wind_direction_from != wind_direction_to else wind_directions[wind_direction_from],
        '风速': f'{wind_speeds[wind_speed_from]}转{wind_speeds[wind_speed_to]}' if wind_speed_from != wind_speed_to else wind_speeds[wind_speed_from]
    }

yc = predict_net_day(y)
print(yc)




