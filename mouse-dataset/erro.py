import numpy as np
import cv2
import torch
import torchvision.transforms.functional as F
import os
import json
import random
import matplotlib.pyplot as plt
import torch.nn as nn
from preprocess.gen_data import gaussian_kernel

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
    # Get k key points from heatmap6
    for i in heatmap:
        # Get the coordinate of key point in the heatmap (64, 64)
        y, x = np.unravel_index(np.argmax(i), i.shape)
        x = int(x * 4)
        y = int(y * 4)
        key_points.append([x, y])

    return key_points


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
    return data_list, scale


def pck(pred_points, json_path, img_path, name):
    key_point_list_true, scale = key_point_true(img_path, json_path)
    error_point_list = 0
    right = [0] * len(key_point_list_true)
    num = [0] * len(key_point_list_true)
    print("图片：", name, '***************************')
    for j in range(len(key_point_list_true)):
        key_point_list_true[j][0] = int(key_point_list_true[j][0] * scale[0])
        key_point_list_true[j][1] = int(key_point_list_true[j][1] * scale[1])
        error_point = np.linalg.norm(np.array(key_point_list_true[j]) - pred_points[j])
        error_point_list = error_point_list + error_point
        if error_point < 4:
            right[j] = right[j] + 1
        num[j] = num[j] + 1
    print("平均误差：", error_point_list / len(key_point_list_true))
    return error_point_list / len(key_point_list_true), right, num


def error_show(flag):
    json_path1 = 'F:/Learn/mouse_code/box/label_test_box/'
    img_path = 'F:/Learn/mouse_code/box/img_test_box/'
    image_path = os.listdir(img_path)
    model = torch.load(
        'F:/Learn/mouse_code/box/mouse_box_no_gaussion_wsh/models/best_all_gaussion_1.pth').cuda()
    error = 0
    right_list = [0] * 9
    num_list = [0] * 9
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
            result, result_32, result_16, result_8, result_4 = model(input_var)

            pre_img = result[0, 3, :, :, :]
            #
            # x = np.arange(0, 64, 1)
            # y = np.arange(0, 64, 1)
            # # 效果1
            # xx, yy = np.meshgrid(x, y)
            # for j in range(0,9):
            #     plt.pcolor(xx, yy, np.asarray(result[0, 3, j, :, :].cpu().data), cmap='jet')
            #     plt.savefig("kernel_5_"+str(j)+".png")
            key_points = get_key_points(pre_img, height=height, width=width)
            error_point, right, num = pck(key_points, json_path, img_path + image_path[i], name=name[0])
            error = error + error_point
        for j in range(len(right)):
            right_list[j] = right[j] + right_list[j]
            num_list[j] = num_list[j] + num[j]

    print('test error:', error / len(image_path))
    print("鼻尖准确率：", right_list[0] / num_list[0])
    print("左眼准确率：", right_list[1] / num_list[1])
    print("右眼准确率：", right_list[2] / num_list[2])
    print("左耳准确率：", right_list[3] / num_list[3])
    print("右耳准确率：", right_list[4] / num_list[4])
    print("头部中心点准确率：", right_list[5] / num_list[5])
    print("尾根准确率：", right_list[6] / num_list[6])
    print("尾中准确率：", right_list[7] / num_list[7])
    print("尾尖准确率：", right_list[8] / num_list[8])
    avg_acc=0
    for av in range(len(right_list)):
        avg_acc=avg_acc+right_list[av] / num_list[av]
    print("平均准确率：",avg_acc/9)



if __name__ == "__main__":
    error_show(flag=1)
