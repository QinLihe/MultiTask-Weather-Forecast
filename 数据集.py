import json
import os

import torch
from torch.utils.data import Dataset

class WeatherDataset(Dataset):
    def __init__(self, C=5):
        super().__init__()

        self.inputs = []
        self.labels = []

        for entry in os.scandir('处理后数据'):
            if entry.name == '重庆天气1.json':
                with open(entry.path, 'r', encoding='utf-8') as f:
                    city_data = json.load(f)
                    # 计算滑动窗口滑动的次数
                    iter_count = len(city_data) - C
                    for i in range(iter_count):
                        inp = city_data[i:i + C]
                        lab = city_data[i+1: i + C + 1]
                        self.inputs.append(torch.tensor([list(item.values()) for item in inp]))
                        self.labels.append(torch.tensor([list(item.values()) for item in lab]))


    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        inp = self.inputs[idx]
        lab = self.labels[idx]
        return inp, lab

if __name__ == '__main__':
    ds = WeatherDataset()
    print(len(ds))
    inp,lab = ds[0]
    print(inp.shape)
    print(lab.shape)
