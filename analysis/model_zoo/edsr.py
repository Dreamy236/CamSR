import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def init_weights(modules):
    pass


class MeanShift(nn.Module):
    def __init__(self, mean_rgb, sub):
        super(MeanShift, self).__init__()

        sign = -1 if sub else 1
        r = mean_rgb[0] * sign
        g = mean_rgb[1] * sign
        b = mean_rgb[2] * sign

        self.shifter = nn.Conv2d(3, 3, 1, 1, 0)
        self.shifter.weight.data = torch.eye(3).view(3, 3, 1, 1)
        self.shifter.bias.data = torch.Tensor([r, g, b])

        for params in self.shifter.parameters():
            params.requires_grad = False

    def forward(self, x):
        x = self.shifter(x)
        return x


class BasicBlock(nn.Module):
    def __init__(self,
                 in_channels, out_channels,
                 ksize=3, stride=1, pad=1):
        super(BasicBlock, self).__init__()

        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, ksize, stride, pad),
            nn.ReLU(inplace=True)
        )

        init_weights(self.modules)

    def forward(self, x):
        out = self.body(x)
        return out


class ResidualBlock(nn.Module):
    def __init__(self,
                 in_channels, out_channels,
                 res_scale=1.0):
        super(ResidualBlock, self).__init__()

        self.res_scale = res_scale

        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1),
        )

        init_weights(self.modules)

    def forward(self, x):
        out = self.body(x)
        out = out * self.res_scale
        out = out + x
        return out


class UpsampleBlock(nn.Module):
    def __init__(self,
                 n_channels, scale,
                 group=1):
        super(UpsampleBlock, self).__init__()

        modules = []
        if scale == 2 or scale == 4 or scale == 8:
            for _ in range(int(math.log(scale, 2))):
                modules += [nn.Conv2d(n_channels, 4 * n_channels, 3, 1, 1, groups=group), nn.ReLU(inplace=True)]
                modules += [nn.PixelShuffle(2)]
        elif scale == 3:
            modules += [nn.Conv2d(n_channels, 9 * n_channels, 3, 1, 1, groups=group), nn.ReLU(inplace=True)]
            modules += [nn.PixelShuffle(3)]

        self.body = nn.Sequential(*modules)
        init_weights(self.modules)

    def forward(self, x):
        out = self.body(x)
        return out


class EDSR(nn.Module):
    def __init__(self, scale=4, num_feat=64, num_block=16,
                 res_scale=1.0, img_range=255.0, **kwargs):
        super(EDSR, self).__init__()

        self.scale = scale
        self.img_range = img_range
        group = kwargs.get("group", 1)

        self.sub_mean = MeanShift((0.4488, 0.4371, 0.4040), sub=True)
        self.add_mean = MeanShift((0.4488, 0.4371, 0.4040), sub=False)

        self.entry = nn.Conv2d(3, num_feat, 3, 1, 1)

        body = []
        for _ in range(num_block):
            body.append(ResidualBlock(num_feat, num_feat, res_scale=res_scale))
        self.body = nn.Sequential(*body)

        self.conv_after_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        self.upsample = UpsampleBlock(num_feat, scale=scale, group=group)

        self.exit = nn.Conv2d(num_feat, 3, 3, 1, 1)

    def forward(self, x):
        x = self.sub_mean(x)
        x = self.entry(x)

        res = self.body(x)
        res = self.conv_after_body(res)
        res = res + x

        out = self.upsample(res)
        out = self.exit(out)
        out = self.add_mean(out)

        return out


def buildEDSR(upscale=4, num_feat=64, num_block=16, res_scale=1.0):
    return EDSR(scale=upscale, num_feat=num_feat, num_block=num_block, res_scale=res_scale)