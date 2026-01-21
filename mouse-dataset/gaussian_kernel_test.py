import numpy as np
import scipy.io as sio
import glob
import os
import torch
import torch.utils.data
import torchvision.transforms.functional
import cv2
import json

def gaussian_kernel(size_w, size_h, center_x, center_y, sigma):
    grid_y, grid_x = np.mgrid[0:size_h, 0:size_w]
    D2 = (grid_x - center_x) ** 2 + (grid_y - center_y) ** 2
    return np.exp(-D2 / 2.0 / sigma / sigma)
def down_sampoolong(size_w, size_h, center_x, center_y,sigma):
    grid_y, grid_x = np.mgrid[0:size_h, 0:size_w]
    D2 = (grid_x - center_x) ** 2 + (grid_y - center_y) ** 2
    tem_heatmap=np.zeros((int(size_w/2),int(size_h/2)) ,dtype=np.float32)
    for i in range (int(size_w/2)):
        for j in range (int (size_h/2)):
            tem_heatmap[i][j]=np.mean(D2[i*2:(i+1)*2,j*2:(j+1)*2])
    return np.exp(-tem_heatmap/ 2.0 / sigma / sigma)



heatmap_8=gaussian_kernel(8,8,1,1,1)
heatmap_4= down_sampoolong(8,8,1,1,1)
print(0)