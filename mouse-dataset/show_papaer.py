import numpy as np
import cv2
import torch
import torchvision.transforms.functional as F
import os
import json
import torch.nn as nn
from preprocess.gen_data import gaussian_kernel
import random
import time

torch.manual_seed(666)
random.seed(666)
np.random.seed(666)
if torch.cuda.is_available():
    torch.cuda.manual_seed(666)
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = False


def get_key_points(heatmap, height, width):
    # Get final heatmap
    heatmap = np.asarray(heatmap.cpu().data)
    key_points = []
    for i in heatmap:
        y, x = np.unravel_index(np.argmax(i), i.shape)
        x = int(x * 4)
        y = int(y * 4)
        key_points.append([x, y])
    return key_points




def draw_image(image, key_points):
    for key_point in key_points:
        x = key_point[0]
        y = key_point[1]
        cv2.circle(image, (x, y), radius=1, thickness=-1, color=(0, 0, 255))
    return image


def key_point_true(img_path, path_json):
    img_path = img_path
    key_point_num = 9
    data_list = [None] * 9
    data = json.load(open(path_json, 'rb'))
    for j in range(key_point_num):
        data_list[j] = data[str(j)]
    if None in data_list:
        print("image:", img_path, "don't have enough points")
    image = cv2.imread(img_path)
    h = image.shape[0]
    w = image.shape[1]
    scale = [256 / w, 256 / h]
    return data_list,scale


def pck(key_points, json_path, img_path, flag,name):
    key_point_list_true,scale = key_point_true(img_path, json_path)
    error_point = 0
    right=[0]*len(key_point_list_true)
    num=[0]*len(key_point_list_true)
    if flag == 1:
        print("图片：", name, '***************************')
    for j in range(len(key_point_list_true)):
        key_point_list_true[j][0] = int(key_point_list_true[j][0] * scale[0])
        key_point_list_true[j][1] = int(key_point_list_true[j][1] * scale[1])
        error_ = np.linalg.norm(np.array(key_point_list_true[j]) - key_points[j])
        if error_<4:
            right[j]=right[j]+1
        num[j]=num[j]+1
        error_point = np.linalg.norm(np.array(key_point_list_true[j]) - key_points[j])+error_point
        if flag==1:
            print("关节", j)
            print("真实坐标：", int(key_point_list_true[j][0]), int(int(key_point_list_true[j][1])))
            print("预测坐标：", key_points[j])
    sum=error_point / 9
    if flag == 1:
        print("平均误差：",sum)
    return sum,right,num

def error_show(flag):
    json_path1 = 'F:/Learn/mouse_code/box/label_test_box/'
    img_path = 'F:/Learn/mouse_code/box/img_test_box/'
    image_path = os.listdir(img_path)
    model = torch.load('F:/Learn/mouse_code/box/mouse_box_no_gaussion_wsh/models/all_gaussion_1.pth').cuda()
    error = 0
    right_list=[0]*9
    num_list=[0]*9
    acc=[0]*9
    for i in range(len(image_path)):
        name = os.path.splitext(image_path[i])
        image = cv2.imread(img_path + image_path[i])
        json_path = json_path1 + str(name[0]) + '.json'
        height, width, _ = image.shape
        image = np.asarray(image, dtype=np.float32)
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_CUBIC)
        image -= image.mean()
        image = F.to_tensor(image)
        image = torch.unsqueeze(image, 0).cuda()
        model.eval()
        input_var = torch.autograd.Variable(image)
        with torch.no_grad():
            result,result_32,result_16,result_8,result_4= model(input_var)
            pre_img = result[0, 3, :, :, :]
            key_points = get_key_points(pre_img,height=height, width=width)
            error_point,right,num=pck(key_points, json_path, img_path + image_path[i], flag, name=name[0])
            error=error+error_point
        for j in range(len(right)):
            right_list[j]=right[j]+right_list[j]
            num_list[j]=num_list[j]+num[j]
    print('test error:',error/len(image_path))
    for z in range(len(acc)):
        acc[z] = right_list[z] / num_list[z]
    return error/len(image_path),acc


# if __name__ == "__main__":
#     json_path1 = 'F:/Learn/mouse_code/box/label_test_box/'
#     img_path = 'F:/Learn/mouse_code/box/img_test_box/'
#     image_path = os.listdir(img_path)
#     for i in range(len(image_path)):
#         name = os.path.splitext(image_path[i])
#
#         json_path = json_path1 + str(name[0]) + '.json'
#         key_point_num = 9
#         data_list = [None] * 9
#         data = json.load(open(json_path, 'rb'))
#         for j in range(key_point_num):
#             data_list[j] = data[str(j)]
#         image = cv2.imread(img_path + image_path[i])
#         key_point=data_list[0]
#         x = key_point[0]
#         y = key_point[1]
#         cv2.circle(image, (int(x), int(y)), radius=2, thickness=-1, color=(0, 0, 255))
#         cv2.imshow("test",image)
#         cv2.waitKey(0)
#         cv2.imwrite("show"+name[0]+'.png',image)


def gaussian_weight(size_w, size_h, center_x, center_y, sigma):
    heatmap_weight_one = np.ones((size_w, size_h))
    grid_y, grid_x = np.mgrid[0:size_h, 0:size_w]
    kernel = gaussian_kernel(size_h=size_h, size_w=size_w, center_x=center_x, center_y=center_y, sigma=sigma)
    kernel[kernel > 1] = 1
    kernel[kernel < 0.01] = 0
    heatmap_weight = (kernel**3+heatmap_weight_one)**3
    return heatmap_weight
import numpy as np
import matplotlib.pyplot as plt
import math
import mpl_toolkits.mplot3d
plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus'] = False
y, x = np.mgrid[0:32, 0:32]
size_w=32
size_h=32
center_x=15
center_y=15
sigma=3
z=gaussian_weight(size_w, size_h, center_x, center_y, sigma)
ax = plt.subplot(111, projection='3d')
ax.plot_surface(x, y, z, rstride=1, cstride=1, cmap='rainbow', alpha=0.9)#绘面
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
ax.set_xlabel('图像坐标轴-X',size=15)
ax.set_ylabel('图像坐标轴-Y',size=15)
ax.set_zlabel('像素点权重',size=15)
plt.show()
