import cv2
import random
import numpy as np
import os
import torch
import torch.utils.data
import torchvision.transforms.functional
import cv2
import json
import imutils

def rotate_90(image, key_points, angle):
    # image - -(256, 256, 3)
    # bbox - -(4,)
    # x - -[126 129 124 117 107 99 128 107 108 105 137 155 122 99]
    # y - -[209 176 136 123 178 225 65 47 46 24 44 64 49 54]
    # angle - --8.165648811999333
    # center of image [128,128]
    if random.random() < 0.5:
        image = imutils.rotate(image, angle).astype(int)
        o_x, o_y = (np.array(image.shape[:2][::-1]) - 1) / 2.
        width, height = image.shape[0], image.shape[1]
        for i in range(9):
            x = key_points[i][0]
            y = key_points[i][1]
            x1 = x
            y1 = height - y
            o_x = o_x
            o_y = height - o_y
            r_x, r_y = o_x, o_y
            angle_rad = (np.pi * angle) / 180.0
            x = r_x + np.cos(angle_rad) * (x1 - o_x) - np.sin(angle_rad) * (y1 - o_y)
            y = r_y + np.sin(angle_rad) * (x1 - o_x) + np.cos(angle_rad) * (y1 - o_y)
            x = x
            y = height - y
            if x>255:
                x=255
            if y>255:
                y=255
            key_points[i][0] = x
            key_points[i][1] = y
        image = np.array(image, dtype=np.float32)

    return image,key_points
def rotate(image, key_points, angle):

    if random.random() < 0.1:
        image = imutils.rotate(image, angle).astype(int)
        o_x, o_y = (np.array(image.shape[:2][::-1]) - 1) / 2.
        width, height = image.shape[0], image.shape[1]
        for i in range(9):
            x = key_points[i][0]
            y = key_points[i][1]
            x1 = x
            y1 = height - y
            o_x = o_x
            o_y = height - o_y
            r_x, r_y = o_x, o_y
            angle_rad = (np.pi * angle) / 180.0
            x = r_x + np.cos(angle_rad) * (x1 - o_x) - np.sin(angle_rad) * (y1 - o_y)
            y = r_y + np.sin(angle_rad) * (x1 - o_x) + np.cos(angle_rad) * (y1 - o_y)
            x = x
            y = height - y
            if x>255:
                x=255
            if y>255:
                y=255
            key_points[i][0] = x
            key_points[i][1] = y
        image = np.array(image, dtype=np.float32)

    return image,key_points


def random_contrast(im, lower=0.5, upper=1.5):
    if random.random() < 0.5:
        alpha = random.uniform(lower, upper)
        im *= alpha
        im = im.clip(min=0, max=255)
    return im


def random_bright(im, delta=32):
    if random.random() < 0.5:
        delta = random.uniform(-delta, delta)
        im += delta
        im = im.clip(min=0, max=255)
    return im

def move_img(img, key_points, x_d, y_d):
    if random.random() < 0.5:
        M = np.float32([[1, 0, x_d], [0, 1, y_d]])
        h, w, n = img.shape
        # 第一个参数为原图像，第二个参数为移动矩阵，可以自定义，第三个参数为输出图像大小
        img = cv2.warpAffine(img, M, (h, w))
        for i in range(len(key_points)):
            key_points[i][0] = key_points[i][0] + x_d
            key_points[i][1] = key_points[i][1] + y_d
            if key_points[i][0]>255:
                key_points[i][0]=255
            if key_points[i][1]>255:
                key_points[i][1]=255
    return img, key_points

def resize_image_points(image, key_points, scale):
    num = len(key_points)
    for i in range(num):
        key_points[i][0] *= scale[0]
        key_points[i][1] *= scale[1]

    # image = random_contrast(im=image)
    # image = random_bright(im=image)
    # image, key_points = rotate(image, key_points, angle=5)
    # image,key_points=rotate_90(image, key_points, angle=90)
    # image, key_points = move_img(img=image, key_points=key_points, x_d=5, y_d=5)
    return cv2.resize(image, (0, 0), fx=scale[0], fy=scale[1]), np.array(key_points, int)
class Mouse_resized(object):
    def __init__(self, scale_min=0.3, scale_max=1.1):
        self.scale_min = scale_min
        self.scale_max = scale_max

    def __call__(self, image, key_points, scale):
        return resize_image_points(image, key_points, scale)

