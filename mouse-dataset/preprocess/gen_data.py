# -*- coding: utf-8 -*-
import numpy as np
import scipy.io as sio
import glob
import os
import torch
import torch.utils.data
import torchvision.transforms.functional
import cv2
import json


def read_dataset(path):
    image_list = glob.glob(os.path.join(path, '*.png'))
    return image_list


def read_json(img_path, json_path):
    key_point_list = []
    id_list = []
    scale_list = []
    img_path = img_path
    key_point_num = 9
    images = os.listdir(json_path)

    for i in range(len(images)):
        name = os.path.splitext(images[i])
        path_json = json_path + images[i]
        if os.path.isfile(path_json):
            data_list = [None] * 9
            data = json.load(open(path_json, 'rb'))
            for j in range(key_point_num):
                data_list[j] = data[str(j)]
            if None in data_list:
                print("image:", images[i], "don't have enough points")
            else:
                id_list.append(data['name'])
                key_point_list.append(data_list)
        image = cv2.imread(img_path + name[0] + ".png")
        h = image.shape[0]
        w = image.shape[1]
        scale = [256 / w, 256 / h]
        scale_list.append(scale)
    return key_point_list, scale_list, id_list


def gaussian_kernel(size_w, size_h, center_x, center_y, sigma):
    grid_y, grid_x = np.mgrid[0:size_h, 0:size_w]
    D2 = (grid_x - center_x) ** 2 + (grid_y - center_y) ** 2
    return np.exp(-D2 / 2.0 / sigma / sigma)




def gaussian_weight(size_w, size_h, center_x, center_y, sigma):
    heatmap_weight_one = np.ones((size_w, size_h))
    grid_y, grid_x = np.mgrid[0:size_h, 0:size_w]
    kernel = gaussian_kernel(size_h=size_h, size_w=size_w, center_x=center_x, center_y=center_y, sigma=1)
    kernel[kernel > 1] = 1
    kernel[kernel < 0.01] = 0
    heatmap_weight = (kernel**10+heatmap_weight_one)**12
    return heatmap_weight

def down_sampoolong(size_w, size_h, center_x, center_y,sigma):
    grid_y, grid_x = np.mgrid[0:size_h, 0:size_w]
    D2 = (grid_x - center_x) ** 2 + (grid_y - center_y) ** 2
    tem_heatmap=np.zeros((int(size_w/2),int(size_h/2)) ,dtype=np.float32)
    for i in range (int(size_w/2)):
        for j in range (int (size_h/2)):
            tem_heatmap[i][j]=np.mean(D2[i*2:(i+1)*2,j*2:(j+1)*2])
    return np.exp(-tem_heatmap/ 2.0 / sigma / sigma)

class LSP_DATA(torch.utils.data.Dataset):
    def __init__(self, img_path, json_path, stride, off, transformer=None):
        self.key_point_list, self.scale_list, self.id_list = read_json(img_path, json_path)
        self.stride = stride
        self.transformer = transformer
        self.imgs_path = img_path
        self.image_list = read_dataset(img_path)
        self.off = off

    def __getitem__(self, item):
        image_path = self.imgs_path + self.id_list[item] + '.png'
        image = np.array(cv2.imread(image_path), dtype=np.float32)
        key_points = self.key_point_list[item]
        scale = self.scale_list[item]
        # Expand dataset
        image, key_points = self.transformer(image, key_points, scale)
        h, w, _ = image.shape
        # Generate heatmap
        # stride 就是缩放比例
        size_h = int(h / self.stride)
        size_w = int(w / self.stride)
        heatmap = np.zeros((size_h, size_w, len(key_points)), dtype=np.float32)
        heatmap_weight = np.zeros((size_h, size_w, len(key_points)), dtype=np.float32)

        for i in range(len(key_points)):
            x = ((key_points[i][0]) * 1.0 / self.stride)
            y = ((key_points[i][1]) * 1.0 / self.stride)
            kernel = gaussian_weight(size_h=size_h, size_w=size_w, center_x=x, center_y=y, sigma=self.off)
            heatmap_weight[:, :, i] = kernel

        for i in range(len(key_points)):
            x = int((key_points[i][0]) * 1.0 / self.stride)
            y = int((key_points[i][1]) * 1.0 / self.stride)
            kernel = gaussian_kernel(size_h=size_h, size_w=size_w, center_x=x, center_y=y, sigma=self.off)
            kernel[kernel > 1] = 1
            kernel[kernel < 0.01] = 0
            heatmap[:, :, i] = kernel



        image -= image.mean()
        image = torchvision.transforms.functional.to_tensor(image)
        heatmap_weight = torch.from_numpy(np.transpose(heatmap_weight, (2, 0, 1)))
        heatmap = torch.from_numpy(np.transpose(heatmap, (2, 0, 1)))

        return image.float(), heatmap.float(),heatmap_weight.float()

    def __len__(self):
        return len(self.image_list)
