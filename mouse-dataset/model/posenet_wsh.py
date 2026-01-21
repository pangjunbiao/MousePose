import torch
from torch import nn
from models.layers_wsh import Conv, Hourglass_wsh, Pool, Residual
from task.loss import HeatmapLoss


class UnFlatten(nn.Module):
    def forward(self, input):
        return input.view(-1, 256, 4, 4)


class Merge(nn.Module):
    def __init__(self, x_dim, y_dim):
        super(Merge, self).__init__()
        self.conv = Conv(x_dim, y_dim, 1, relu=False, bn=False)

    def forward(self, x):
        return self.conv(x)


class PoseNet(nn.Module):
    def __init__(self, nstack, inp_dim, oup_dim, bn=False, increase=0, **kwargs):
        super(PoseNet, self).__init__()

        self.nstack = nstack
        self.pre = nn.Sequential(
            Conv(3, 64, 7, 2, bn=True, relu=True),
            Residual(64, 128),
            Pool(2, 2),
            Residual(128, 128),
            Residual(128, inp_dim)

        )  # 预处理部分

        self.hgs = nn.ModuleList([  # 每一个都叠四层
            nn.Sequential(
                Hourglass_wsh(inp_dim, 4, bn, increase),
            ) for i in range(nstack)])

        self.features = nn.ModuleList([  # 残差块和单核卷积叠加，不改变通道数
            nn.Sequential(
                Residual(inp_dim, inp_dim),
                Conv(inp_dim, inp_dim, 1, bn=True, relu=True)
            ) for i in range(nstack)])
        self.features_32 = nn.ModuleList([  # 残差块和单核卷积叠加，不改变通道数
            nn.Sequential(
                Residual(inp_dim, inp_dim),
                Conv(inp_dim, inp_dim, 1, bn=True, relu=True)
            ) for i in range(nstack)])
        self.features_16 = nn.ModuleList([  # 残差块和单核卷积叠加，不改变通道数
            nn.Sequential(
                Residual(inp_dim, inp_dim),
                Conv(inp_dim, inp_dim, 1, bn=True, relu=True)
            ) for i in range(nstack)])
        self.features_8 = nn.ModuleList([  # 残差块和单核卷积叠加，不改变通道数
            nn.Sequential(
                Residual(inp_dim, inp_dim),
                Conv(inp_dim, inp_dim, 1, bn=True, relu=True)
            ) for i in range(nstack)])
        self.features_4 = nn.ModuleList([  # 残差块和单核卷积叠加，不改变通道数
            nn.Sequential(
                Residual(inp_dim, inp_dim),
                Conv(inp_dim, inp_dim, 1, bn=True, relu=True)
            ) for i in range(nstack)])
        self.outs = nn.ModuleList([Conv(inp_dim, oup_dim, 1, relu=False, bn=False) for i in range(nstack)])
        self.outs_32 = nn.ModuleList([Conv(inp_dim, oup_dim, 1, relu=False, bn=False) for i in range(nstack)])
        self.outs_16 = nn.ModuleList([Conv(inp_dim, oup_dim, 1, relu=False, bn=False) for i in range(nstack)])
        self.outs_8 = nn.ModuleList([Conv(inp_dim, oup_dim, 1, relu=False, bn=False) for i in range(nstack)])
        self.outs_4 = nn.ModuleList([Conv(inp_dim, oup_dim, 1, relu=False, bn=False) for i in range(nstack)])
        self.merge_features = nn.ModuleList([Merge(inp_dim, inp_dim) for i in range(nstack - 1)])
        self.merge_preds = nn.ModuleList([Merge(oup_dim, inp_dim) for i in range(nstack - 1)])
        self.nstack = nstack
        self.heatmapLoss = HeatmapLoss()

    def forward(self, imgs):
        x = self.pre(imgs)  # 先经过预处理
        # x=self.up(x)
        combined_hm_preds = []
        combined_hm_preds_32 = []
        combined_hm_preds_16 = []
        combined_hm_preds_8 = []
        combined_hm_preds_4 = []
        combined_f_64 = []
        combined_f_32 = []
        combined_f_16 = []
        combined_f_8 = []
        combined_f_4 = []
        for i in range(self.nstack):
            hg, up1, up2, up3, up4 = self.hgs[i](x)
            feature = self.features[i](hg)
            feature_32 = self.features_32[i](up1)
            feature_16 = self.features_16[i](up2)
            feature_8 = self.features_8[i](up3)
            feature_4 = self.features_4[i](up4)

            preds = self.outs[i](feature)
            preds_32 = self.outs_32[i](feature_32)
            preds_16 = self.outs_16[i](feature_16)
            preds_8 = self.outs_8[i](feature_8)
            preds_4 = self.outs_4[i](feature_4)

            f_64 = feature
            f_32 = feature_32
            f_16 = feature_16
            f_8 = feature_8
            f_4 = feature_4

            combined_hm_preds.append(preds)
            combined_hm_preds_32.append(preds_32)
            combined_hm_preds_16.append(preds_16)
            combined_hm_preds_8.append(preds_8)
            combined_hm_preds_4.append(preds_4)

            combined_f_64.append(f_64)
            combined_f_32.append(f_32)
            combined_f_16.append(f_16)
            combined_f_8.append(f_8)
            combined_f_4.append(f_4)

            if i < self.nstack - 1:
                x = x + self.merge_preds[i](preds) + self.merge_features[i](feature)
        return torch.stack(combined_hm_preds, 1), torch.stack(combined_hm_preds_32, 1), torch.stack(
            combined_hm_preds_16,
            1), torch.stack(
            combined_hm_preds_8, 1), torch.stack(combined_hm_preds_4, 1)
