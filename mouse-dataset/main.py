from preprocess.gen_data import *
from preprocess.Transformers import Mouse_resized
import torch.utils.data.dataloader
from train.utils import AverageMeter
from models.posenet_wsh import PoseNet
import torch.nn as nn
import time
from pre_hourglass import error_show
import random

torch.manual_seed(666)
random.seed(666)
np.random.seed(666)
if torch.cuda.is_available():
    torch.cuda.manual_seed(666)
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = False
if __name__ == '__main__':
    label_path = 'F:/Learn/mouse_code/box/label_train_box/'
    img_path = 'F:/Learn/mouse_code/box/img_train_box/'
    label_path_val = 'F:/Learn/mouse_code/box/label_val_box/'
    img_path_val = 'F:/Learn/mouse_code/box/img_val_box/'
    model_path = 'F:/Learn/code/flocal_loss/mouse_dataset/models/'
    best_model_path = 'F:/Learn/code/flocal_loss/mouse_dataset/models/'
    epoch =0
    criterion = nn.MSELoss(reduce=False).cuda()
    nstack = 4
    inp_dim = 256
    oup_dim = 9
    bn = False
    increase = 0
    model = PoseNet(nstack=nstack, inp_dim=inp_dim, oup_dim=oup_dim, bn=False, increase=0).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    model_name='weight_model'
    train_losses = AverageMeter()
    val_losses = AverageMeter()
    min_losses = 999.0
    epoch_list=[]
    test_erro_list=[]
    acc_list=[[] for i in range(9)]
    while epoch <100:
        t1 = time.time()
        print('epoch ', epoch)
        off=3
        """--------Train--------"""
        data_train = LSP_DATA(img_path, label_path, 4,off,Mouse_resized())
        data_val = LSP_DATA(img_path_val, label_path_val, 4, off,Mouse_resized())
        val_loader = torch.utils.data.dataloader.DataLoader(data_val, batch_size=8, drop_last=True)
        train_loader = torch.utils.data.dataloader.DataLoader(data_train, batch_size=8, drop_last=True)
        for j, data in enumerate(train_loader):
            inputs, heatmap,weight = data
            inputs = inputs.cuda()
            heatmap = heatmap.cuda()
            input_var = torch.autograd.Variable(inputs)
            heatmap_var = torch.autograd.Variable(heatmap)
            weight = weight.cuda()
            weight_var = torch.autograd.Variable(weight)

            result,result_32,result_16,result_8,result_4 = model(input_var)
            loss = 0
            for i in range(nstack):
                loss1 = criterion(result[:, i, :, :, :], heatmap_var)
                loss1=loss1*weight_var
                loss1=torch.sum(loss1,dim=2)
                loss1=torch.sum(loss1,dim=2)
                loss1=torch.mean(loss1)
                loss = loss + loss1
            loss = loss / nstack
            train_losses.update(loss.item(), inputs.size(0))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        t2 = time.time()
        print('training time: ', t2 - t1)
        print('Train Loss: ', train_losses.avg)
        isExists = os.path.exists(model_path + model_name)
        if not isExists:
            os.makedirs(model_path + model_name)
        model_save_path = model_path + model_name + "/" + str(epoch) + ".pth"
        torch.save(model, model_save_path)
        t3 = time.time()
        for j, data in enumerate(val_loader):
            inputs, heatmap,weight = data

            inputs = inputs.cuda()
            heatmap = heatmap.cuda()
            input_var = torch.autograd.Variable(inputs)
            heatmap_var = torch.autograd.Variable(heatmap)

            weight = weight.cuda()
            weight_var = torch.autograd.Variable(weight)

            model.eval()
            with torch.no_grad():
                result,result_32,result_16,result_8,result_4 = model(input_var)
                loss = 0
                for i in range(nstack):
                    loss1 = criterion(result[:, i, :, :, :], heatmap_var)
                    loss1 = loss1 * weight_var
                    loss1 = torch.sum(loss1, dim=2)
                    loss1 = torch.sum(loss1, dim=2)
                    loss1 = torch.mean(loss1)
                    loss = loss + loss1
                loss = loss / nstack
                val_losses.update(loss.item(), inputs.size(0))
        t4 = time.time()
        model.train()
        print('val time: ', t4 - t3)
        print('Val Loss: ', val_losses.avg)
        test_error,acc_list,acc=error_show(flag=0,model_path=model_save_path)
        print("avg_acc:",acc)
        if test_error < min_losses:
            best_model_save_path=best_model_path+"best_"+model_name+'.pth'
            torch.save(model, best_model_save_path)
            min_losses = test_error
            print("保存模型，此时minloss:",min_losses)
        model.train()
        epoch_list.append(epoch)
        test_erro_list.append(test_error)
        epoch += 1


