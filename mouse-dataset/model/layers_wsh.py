import torch
from torch import nn

Pool = nn.MaxPool2d


def batchnorm(x):
    return nn.BatchNorm2d(x.size()[1])(x)


class Conv(nn.Module):
    """
    2d卷积
    先batchnorm再ReLU，默认有ReLU但是没有BN
    默认小核
    """

    def __init__(self, inp_dim, out_dim, kernel_size=3, stride=1, bn=False, relu=True):
        super(Conv, self).__init__()
        self.inp_dim = inp_dim
        self.conv = nn.Conv2d(inp_dim, out_dim, kernel_size, stride, padding=(kernel_size - 1) // 2, bias=True)
        self.relu = None
        self.bn = None
        if relu:
            self.relu = nn.ReLU()
        if bn:
            self.bn = nn.BatchNorm2d(out_dim)

    def forward(self, x):
        assert x.size()[1] == self.inp_dim, "{} {}".format(x.size()[1], self.inp_dim)
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class Residual(nn.Module):
    """

    BatchNorm1
    ReLU
    Conv1 通道数减半 单核卷积
    BatchNorm2
    ReLU
    Conv3 通道数不变 3*3
    BatchNorm3
    Conv3 通道数增倍 单核卷积
    残差合并

    如果输入维度和输出维度相同则没有skip layer即单核卷积调整通道数，否则残差直接为x
    """

    def __init__(self, inp_dim, out_dim):
        super(Residual, self).__init__()
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm2d(inp_dim)
        self.conv1 = Conv(inp_dim, int(out_dim / 2), 1, relu=False)
        self.bn2 = nn.BatchNorm2d(int(out_dim / 2))
        self.conv2 = Conv(int(out_dim / 2), int(out_dim / 2), 3, relu=False)
        self.bn3 = nn.BatchNorm2d(int(out_dim / 2))
        self.conv3 = Conv(int(out_dim / 2), out_dim, 1, relu=False)
        self.skip_layer = Conv(inp_dim, out_dim, 1, relu=False)
        if inp_dim == out_dim:
            self.need_skip = False
        else:
            self.need_skip = True

    def forward(self, x):
        if self.need_skip:
            residual = self.skip_layer(x)
        else:
            residual = x
        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        out = self.relu(out)
        out = self.conv3(out)
        out += residual
        return out


class Hourglass_wsh(nn.Module):
    """
    模型的建立用了一个非常巧妙的递归结构，能够极大的减少代码量，并且能够建立任意层数的结构。
    具体的模型图可以餐参照原论文，大致分为pool将为降维和上采样升维两部分。
    每个部分具体为：
        先过通道不变残差块
        二倍减小Pool
        通道增加残差块
        递归建立下层低维部分
        通道减少残差块
        二倍增大上采样

        最终上采样输出和输入残差相加
    """

    def __init__(self, f, n, bn=None, increase=0):
        super(Hourglass_wsh, self).__init__()
        self.n = n
        nf = f + increase

        self.pool_1 = Pool(2, 2)
        self.up1_1 = Residual(f, f)
        self.low1_1 = Residual(f, nf)
        self.low3_1 = Residual(nf, f)
        self.up_1 = nn.Upsample(scale_factor=2, mode='nearest')

        self.pool_2 = Pool(2, 2)
        self.up1_2 = Residual(f, f)
        self.low1_2 = Residual(f, nf)
        self.low3_2 = Residual(nf, f)
        self.up_2 = nn.Upsample(scale_factor=2, mode='nearest')

        self.pool_3 = Pool(2, 2)
        self.up1_3 = Residual(f, f)
        self.low1_3 = Residual(f, nf)
        self.low3_3 = Residual(nf, f)
        self.up_3 = nn.Upsample(scale_factor=2, mode='nearest')

        self.pool_4 = Pool(2, 2)
        self.up1_4 = Residual(f, f)
        self.low1_4 = Residual(f, nf)
        self.low2_4 = Residual(nf, nf)
        self.low3_4 = Residual(nf, f)
        self.up_4 = nn.Upsample(scale_factor=2, mode='nearest')



    def forward(self, x):
        x_add = self.up1_1(x)
        # 第一次下采样
        pool1 = self.pool_1(x)
        low1 = self.low1_1(pool1)
        low1_res = self.up1_2(low1)

        # 第二次下采样
        pool2 = self.pool_2(low1_res)
        low2 = self.low1_2(pool2)
        low2_res = self.up1_3(low2)

        # 第三次下采样
        pool3 = self.pool_3(low2_res)
        low3 = self.low1_3(pool3)
        low3_res = self.up1_4(low3)

        # 第四次下采样
        # 分辨率为4*4
        pool4 = self.pool_4(low3_res)
        low4 = self.low1_4(pool4)
        low4_res = self.low2_4(low4)
        up4 = self.low3_4(low4_res)

        up3 = self.up_4(up4) + low3_res
        # 分辨率为8*8
        up3_res = self.low3_3(up3)
        # 分辨率为16*16
        up2 = self.up_3(up3_res) + low2_res
        up2_res = self.low3_2(up2)
        # 分辨率为32*32
        up1 = self.up_2(up2_res) + low1_res
        up1_res = self.low3_1(up1)
        # 分辨率为64*64
        outs = self.up_1(up1_res) + x_add

        return outs,up1,up2,up3,up4