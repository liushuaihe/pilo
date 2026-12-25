import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url
from ..tools.custom_modules import SequentialWithArgs, FakeReLU
# from .PISSA import LConv2d
from .LoRA import LConv2d

__all__ = ['ResNet', 'resnet18', 'resnet34', 'resnet50', 'resnet101',
           'resnet152', 'resnext50_32x4d', 'resnext101_32x8d',
           'wide_resnet50_2', 'wide_resnet101_2',
           'wide_resnet50_3', 'wide_resnet50_4', 'wide_resnet50_5', 
           'wide_resnet50_6', ]


model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
    'resnext50_32x4d': 'https://download.pytorch.org/models/resnext50_32x4d-7cdf4587.pth',
    'resnext101_32x8d': 'https://download.pytorch.org/models/resnext101_32x8d-8ba56ff5.pth',
    'wide_resnet50_2': 'https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth',
    'wide_resnet101_2': 'https://download.pytorch.org/models/wide_resnet101_2-32ee1156.pth',
}
# def conv7x7(in_planes, out_planes, stride=2, groups=1, dilation=1, r_nat=4):
#     return Conv2d(in_planes, out_planes, kernel_size=7, stride=2, padding=3,groups=groups,
#                                bias=False,dilation=dilation,  r_nat=r_nat)
#
# def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1, r_nat=4,r_adv=8,flag_svd=True):
#     """3x3 convolution with padding"""
#     return LConv2d(in_planes, out_planes, kernel_size=3, stride=stride,
#                      padding=dilation, groups=groups, bias=False, dilation=dilation,  r_nat=r_nat,r_adv=r_adv,flag_svd=flag_svd)
#
#
# def conv1x1(in_planes, out_planes, stride=1, r_nat=4,r_adv=8,flag_svd=True):
#     """1x1 convolution"""
#     return LConv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False,  r_nat=r_nat,r_adv=r_adv,flag_svd=flag_svd)



def Lconv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1, r_nat=4,r_adv=8,flag_svd=True):
    """3x3 convolution with padding"""
    return LConv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation,  r_nat=r_nat,r_adv=r_adv,flag_svd=flag_svd)


def Lconv1x1(in_planes, out_planes, stride=1, r_nat=4,r_adv=8,flag_svd=True):
    """1x1 convolution"""
    return LConv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False,  r_nat=r_nat,r_adv=r_adv,flag_svd=flag_svd)


def pissaLinear(in_features,out_features,r_nat=4):
    return  Pissalinear(in_features, out_features,r_nat=r_nat)


class BasicBlock(nn.Module):
    expansion = 1
    __constants__ = ['downsample']

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None,  r_nat=4,r_adv=8,flag_svd=True):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x, fake_relu=False, no_relu=False, thread='adv'):
        identity = x

        out = self.conv1(x, thread=thread)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out, thread=thread)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity

        if fake_relu:
            return FakeReLU.apply(out)
        if no_relu:
            return out
        return self.relu(out)





class BasicBlock1(nn.Module):
    expansion = 1
    __constants__ = ['downsample']

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None,  r_nat=4,r_adv=8,flag_svd=True):
        super(BasicBlock1, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1

        self.conv1 = Lconv3x3(inplanes, planes, stride, r_nat=r_nat,r_adv=r_adv,flag_svd=flag_svd)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = Lconv3x3(planes, planes, r_nat=r_nat,r_adv=r_adv,flag_svd=flag_svd)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x, fake_relu=False, no_relu=False, thread='adv'):
        identity = x

        out = self.conv1(x, thread=thread)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out, thread=thread)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity

        if fake_relu:
            return FakeReLU.apply(out)
        if no_relu:
            return out
        return self.relu(out)


class BasicBlockUnified(nn.Module):
    expansion = 1
    __constants__ = ['downsample']

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None, r_nat=4, use_LConv=False):
        super(BasicBlockUnified, self).__init__()

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlockUnified only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlockUnified")

        # 根据 use_LConv 决定使用哪种卷积层
        if use_LConv:
            self.conv1 = Lconv3x3(inplanes, planes, stride, r_nat=r_nat)
            self.conv2 = Lconv3x3(planes, planes, r_nat=r_nat)
        else:
            self.conv1 = conv3x3(inplanes, planes, stride, r_nat=r_nat)
            self.conv2 = conv3x3(planes, planes, r_nat=r_nat)

        # BatchNorm
        self.bn1 = norm_layer(planes)
        self.bn2 = norm_layer(planes)

        # 激活函数
        self.relu = nn.ReLU(inplace=True)

        # 下采样层（如果有的话）
        self.downsample = downsample
        self.stride = stride
    def forward(self, x, fake_relu=False, no_relu=False, thread='adv'):
        identity = x

        out = self.conv1(x, thread=thread)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out, thread=thread)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity

        if fake_relu:
            return FakeReLU.apply(out)
        if no_relu:
            return out
        return self.relu(out)

# class BasicBlock1(nn.Module):
#         # ResNet-18 中的基本残差块
#     def __init__(self, in_channels, out_channels, stride=1):
#         super(BasicBlock1, self).__init__()
#         self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
#         self.bn1 = nn.BatchNorm2d(out_channels)
#         self.relu = nn.ReLU(inplace=True)
#         self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
#         self.bn2 = nn.BatchNorm2d(out_channels)
#
#             # 残差连接
#         self.shortcut = nn.Sequential()
#         if stride != 1 or in_channels != out_channels:
#             self.shortcut = nn.Sequential(
#                 nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
#                 nn.BatchNorm2d(out_channels)
#                 )
#
#     def forward(self, x):
#         out = self.relu(self.bn1(self.conv1(x)))
#         out = self.bn2(self.conv2(out))
#         out += self.shortcut(x)  # 残差连接
#         out = self.relu(out)
#         return out


class Bottleneck(nn.Module):
    expansion = 4
    __constants__ = ['downsample']

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None, r_nat=4):
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width,  r_nat=r_nat)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation,  r_nat=r_nat)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion, r_nat=r_nat)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x, fake_relu=False, no_relu=False, thread='adv'):
        identity = x

        out = self.conv1(x, thread=thread)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out, thread=thread)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out, thread=thread)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity

        if fake_relu:
            return FakeReLU.apply(out)
        if no_relu:
            return out
        return self.relu(out)


import torch.utils.checkpoint as checkpoint

class BottleneckUnified(nn.Module):
    expansion = 4
    __constants__ = ['downsample']

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None, r_nat=4, use_LConv=False):
        super(BottleneckUnified, self).__init__()

        # 默认使用BatchNorm2d作为归一化层
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        # 根据groups和base_width计算宽度
        width = int(planes * (base_width / 64.)) * groups

        # 根据use_LConv参数选择使用LConv还是标准卷积
        self.use_LConv = use_LConv

        if self.use_LConv:
            # 如果使用LConv
            self.conv1 = Lconv1x1(inplanes, width, r_nat=r_nat)
            self.conv2 = Lconv3x3(width, width, stride, groups, dilation, r_nat=r_nat)
            self.conv3 = Lconv1x1(width, planes * self.expansion, r_nat=r_nat)
        else:
            # 如果使用标准卷积
            self.conv1 = conv1x1(inplanes, width, r_nat=r_nat)
            self.conv2 = conv3x3(width, width, stride, groups, dilation, r_nat=r_nat)
            self.conv3 = conv1x1(width, planes * self.expansion, r_nat=r_nat)

        self.bn1 = norm_layer(width)
        self.bn2 = norm_layer(width)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride


    def forward(self, x, fake_relu=False, no_relu=False, thread='adv'):
        identity = x

        out = self.conv1(x, thread=thread)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out, thread=thread)
            # =checkpoint.checkpoint(self.conv2, out, thread)
            # = self.conv2(out, thread=thread)
        out = self.bn2(out)
        out = self.relu(out)

        out  = self.conv3(out, thread=thread)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity

        if fake_relu:
            return FakeReLU.apply(out)
        if no_relu:
            return out
        return self.relu(out)




class Bottleneck1(nn.Module):
    expansion = 4
    __constants__ = ['downsample']

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None, r_nat=4,r_adv=8,flag_svd=True):
        super(Bottleneck1, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = Lconv1x1(inplanes, width,  r_nat=r_nat,r_adv=r_adv, flag_svd=flag_svd)
        self.bn1 = norm_layer(width)
        self.conv2 = Lconv3x3(width, width, stride, groups, dilation,  r_nat=r_nat,r_adv=r_adv,flag_svd=flag_svd)
        self.bn2 = norm_layer(width)
        self.conv3 = Lconv1x1(width, planes * self.expansion, r_nat=r_nat,r_adv=r_adv,flag_svd=flag_svd)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x, fake_relu=False, no_relu=False, thread='adv'):
        identity = x

        out = self.conv1(x, thread=thread)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out, thread=thread)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out, thread=thread)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity

        if fake_relu:
            return FakeReLU.apply(out)
        if no_relu:
            return out
        return self.relu(out)




class ResNet(nn.Module):

    def __init__(self,  block1,layers, num_classes=1000, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None,
                 norm_layer=None,  r_nat=4,r_adv=8,r_adv2=8,r_adv3=8,r_adv4=4,flag_svd=False):
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        self.r_adv = r_adv
        self.r_adv2 = r_adv2
        self.r_adv3 = r_adv3
        self.r_adv4 = r_adv4
        self.flag_svd = flag_svd

        self.r_nat = r_nat
        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        # self.conv1 = conv7x7(3, self.inplanes,  stride=2, r_nat=r_nat)

        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block1, 64, layers[0],flag=False,flag_1=True,flag_svd=True)
        # self.layer1 = self._make_layer1(block1, 64,64, layers[0], stride=1)
        self.layer2 = self._make_layer(block1, 128, layers[1], stride=2,flag=False,flag_2=True,flag_svd=True,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block1, 256, layers[2], stride=2,flag=True,flag_3=True,flag_svd=True,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block1, 512, layers[3], stride=2,flag=True,flag_4=True,flag_svd=True,
                                       dilate=replace_stride_with_dilation[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # self.fc_downstream=pissaLinear(512 * block.expansion, num_classes, r_nat=r_nat)
        # self.fc =pissaLinear(512 * block.expansion, num_classes, r_nat=r_nat)


        #改的全连接层
        self.fc_downstream = nn.Linear(512 * block1.expansion, num_classes)
        self.fc = nn.Linear(512 * block1.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)




    def _make_layer(self, block, planes, blocks, stride=1,r_adv=8,flag=False, flag_1=False,flag_2=False,flag_3=False,flag_4=False,dilate=False,flag_svd=True):
        #
        if flag_1:

            if flag:
                r_adv = self.r_adv*4
            else:
                r_adv = self.r_adv
        if flag_2:
            if flag:
                r_adv = self.r_adv2*4
            else:
                r_adv = self.r_adv2
        if flag_3:
            if flag:
                r_adv = self.r_adv3*4
            else:
                r_adv = self.r_adv3
        if flag_4:
            if flag:
                r_adv = self.r_adv4*4
            else:
                r_adv = self.r_adv4

        # if flag_1:
        #     r_adv = self.r_adv
        # if flag_2:
        #     r_adv = self.r_adv2 * 2
        # if flag_3:
        #     r_adv = self.r_adv3 * 4
        # if flag_4:
        #     r_adv = self.r_adv4 *8

        # if flag:
        #     r_adv = self.r_adv*4
        #
        # else:
        #     r_adv = self.r_adv
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(

                Lconv1x1(self.inplanes, planes * block.expansion, stride,  r_nat=self.r_nat,r_adv=r_adv,flag_svd=flag_svd),
                # conv1x1(self.inplanes, planes * block.expansion, stride,  r_nat=self.r_nat),#pissa or lora
                norm_layer(planes * block.expansion)
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer,  r_nat=self.r_nat,r_adv=r_adv, flag_svd=flag_svd))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer, r_nat=self.r_nat,r_adv=r_adv,flag_svd=flag_svd))

        return SequentialWithArgs(*layers)
        # return nn.Sequential(*layers)




    # def _make_layer1(self, block, in_channels,out_channels, num_blocks, stride):
    #     layers = []
    #
    #     # First block might change the input shape (e.g., due to stride > 1)
    #     layers.append(block(in_channels, out_channels, stride))
    #     # self.in_channels = out_channels  # Update in_channels for the next block
    #
    #     # Add remaining blocks with stride = 1
    #     for _ in range(1, num_blocks):
    #         layers.append(block(in_channels, out_channels, stride=1))
    #
    #     return nn.Sequential(*layers)

    def forward(self, x, with_latent=False, fake_relu=False, no_relu=False, thread='adv'):
        if isinstance(x, list):
            with_latent = x[1]
            thread = x[2]
            x = x[0]
            # print('s', with_latent, thread)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        # x = self.layer1(x, thread=thread)
        x = self.layer2(x, thread=thread)
        x = self.layer3(x, thread=thread)
        x = self.layer4(x, fake_relu=fake_relu, no_relu=no_relu, thread=thread)

        x = self.avgpool(x)
        pre_out = torch.flatten(x, 1)
        final = self.fc_downstream(pre_out)
        if with_latent:
            return final, pre_out
        return final


    def forward_IN(self, x, with_latent=False, fake_relu=False, no_relu=False):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x, fake_relu=fake_relu, no_relu=no_relu)

        x = self.avgpool(x)
        pre_out = torch.flatten(x, 1)
        final = self.fc(pre_out)
        if with_latent:
            return final, pre_out
        return final
    # Allow for accessing forward method in a inherited class
    # forward = _forward


def _resnet(arch, block1, layers, pretrained, progress, **kwargs):
    model = ResNet(block1,layers, **kwargs)
    if pretrained:
        state_dict = load_state_dict_from_url(model_urls[arch],
                                              progress=progress)
        msg = model.load_state_dict(state_dict, strict=False)
        print(msg)
    return model


def resnet18(pretrained=False, progress=True, **kwargs):
    r"""ResNet-18 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet18',BasicBlock1 , [2, 2, 2, 2], pretrained, progress,
                   **kwargs)



def resnet34(pretrained=False, progress=True, **kwargs):
    r"""ResNet-34 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet34', BasicBlockUnified, [3, 4, 6, 3], pretrained, progress,
                   **kwargs)



def resnet50(pretrained=False, progress=True, **kwargs):
    r"""ResNet-50 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet50',Bottleneck1,[3, 4, 6, 3], pretrained, progress,
                   **kwargs)



def resnet101(pretrained=False, progress=True, **kwargs):
    r"""ResNet-101 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet101', BottleneckUnified, [3, 4, 23, 3], pretrained, progress,
                   **kwargs)



def resnet152(pretrained=False, progress=True, **kwargs):
    r"""ResNet-152 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet152', Bottleneck, Bottleneck1,[3, 8, 36, 3], pretrained, progress,
                   **kwargs)



def resnext50_32x4d(pretrained=False, progress=True, **kwargs):
    r"""ResNeXt-50 32x4d model from
    `"Aggregated Residual Transformation for Deep Neural Networks" <https://arxiv.org/pdf/1611.05431.pdf>`_

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    kwargs['groups'] = 32
    kwargs['width_per_group'] = 4
    return _resnet('resnext50_32x4d', Bottleneck, Bottleneck1,[3, 4, 6, 3],
                   pretrained, progress, **kwargs)



def resnext101_32x8d(pretrained=False, progress=True, **kwargs):
    r"""ResNeXt-101 32x8d model from
    `"Aggregated Residual Transformation for Deep Neural Networks" <https://arxiv.org/pdf/1611.05431.pdf>`_

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    kwargs['groups'] = 32
    kwargs['width_per_group'] = 8
    return _resnet('resnext101_32x8d', Bottleneck, [3, 4, 23, 3],
                   pretrained, progress, **kwargs)



def wide_resnet50_2(pretrained=False, progress=True, **kwargs):
    r"""Wide ResNet-50-2 model from
    `"Wide Residual Networks" <https://arxiv.org/pdf/1605.07146.pdf>`_

    The model is the same as ResNet except for the bottleneck number of channels
    which is twice larger in every block. The number of channels in outer 1x1
    convolutions is the same, e.g. last block in ResNet-50 has 2048-512-2048
    channels, and in Wide ResNet-50-2 has 2048-1024-2048.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    kwargs['width_per_group'] = 64 * 2
    return _resnet('wide_resnet50_2', Bottleneck, [3, 4, 6, 3],
                   pretrained, progress, **kwargs)


def wide_resnet50_3(pretrained=False, progress=True, **kwargs):
    r"""Wide ResNet-50-3 model
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    kwargs['width_per_group'] = 64 * 3
    return _resnet('wide_resnet50_3', Bottleneck, [3, 4, 6, 3],
                   pretrained, progress, **kwargs)


def wide_resnet50_4(pretrained=False, progress=True, **kwargs):
    r"""Wide ResNet-50-4 model 
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    kwargs['width_per_group'] = 64 * 4
    return _resnet('wide_resnet50_4', Bottleneck, [3, 4, 6, 3],
                   pretrained, progress, **kwargs)


def wide_resnet50_5(pretrained=False, progress=True, **kwargs):
    r"""Wide ResNet-50-5 model
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    kwargs['width_per_group'] = 64 * 5
    return _resnet('wide_resnet50_5', Bottleneck, [3, 4, 6, 3],
                   pretrained, progress, **kwargs)


def wide_resnet50_6(pretrained=False, progress=True, **kwargs):
    r"""Wide ResNet-50-6 model
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    kwargs['width_per_group'] = 64 * 6
    return _resnet('wide_resnet50_6', Bottleneck, [3, 4, 6, 3],
                   pretrained, progress, **kwargs)


def wide_resnet101_2(pretrained=False, progress=True, **kwargs):
    r"""Wide ResNet-101-2 model from
    `"Wide Residual Networks" <https://arxiv.org/pdf/1605.07146.pdf>`_

    The model is the same as ResNet except for the bottleneck number of channels
    which is twice larger in every block. The number of channels in outer 1x1
    convolutions is the same, e.g. last block in ResNet-50 has 2048-512-2048
    channels, and in Wide ResNet-50-2 has 2048-1024-2048.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    kwargs['width_per_group'] = 64 * 2
    return _resnet('wide_resnet101_2', Bottleneck, [3, 4, 23, 3],
                   pretrained, progress, **kwargs)
