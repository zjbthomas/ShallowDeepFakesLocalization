# ref: https://github.com/CSAILVision/unifiedparsing/blob/master/models/models.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.cuda.amp import custom_fwd

from timm.models.layers import DropPath
from timm.layers import LayerNorm2d

from .VSSD import build_model
from .gcn_lib import Grapher, act_layer

def conv3x3(in_planes, out_planes, stride=1, has_bias=False):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=has_bias)

def conv3x3_bn_relu(in_planes, out_planes, stride=1):
    return nn.Sequential(
            conv3x3(in_planes, out_planes, stride),
            nn.SyncBatchNorm(out_planes),
            nn.ReLU(inplace=False),
            )

def rgb2gray(rgb):
    # changed from bgr to rgb
    r, g, b = rgb[:, 0, :, :], rgb[:, 1, :, :], rgb[:, 2, :, :]
    gray = 0.2989*r + 0.5870*g + 0.1140*b
    gray = torch.unsqueeze(gray, 1)
    return gray

class BayarConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.minus1 = (torch.ones(self.in_channels, self.out_channels, 1) * -1.000)

        super(BayarConv2d, self).__init__()
        # only (kernel_size ** 2 - 1) trainable params as the center element is always -1
        self.kernel = nn.Parameter(torch.rand(self.in_channels, self.out_channels, kernel_size ** 2 - 1),
                                   requires_grad=True)


    def bayarConstraint(self):
        self.kernel.data = self.kernel.permute(2, 0, 1)
        self.kernel.data = torch.div(self.kernel.data, self.kernel.data.sum(0))
        self.kernel.data = self.kernel.permute(1, 2, 0)
        ctr = self.kernel_size ** 2 // 2
        real_kernel = torch.cat((self.kernel[:, :, :ctr], self.minus1.to(self.kernel.device), self.kernel[:, :, ctr:]), dim=2)
        real_kernel = real_kernel.reshape((self.out_channels, self.in_channels, self.kernel_size, self.kernel_size))
        return real_kernel

    def forward(self, x):
        x = F.conv2d(x, self.bayarConstraint(), stride=self.stride, padding=self.padding)
        return x

class EncoderDecoder(nn.Module):
    def __init__(self, n_classes, img_size, bayar, model_size, config, ckpt):
        super(EncoderDecoder, self).__init__()

        self.bayar = bayar

        if (model_size == 'micro'):
            fpn_inplanes = (48, 96, 192, 384) # Micro
        elif (model_size == 'small' or model_size == 'tiny'):
            fpn_inplanes = (64, 128, 256, 512) # Small, Tiny
        elif (model_size == 'base'):
            fpn_inplanes = (192, 384, 768, 768) # Base
        else:
            print("Unrecognized model size %s" % model_size)

        self.encoder = build_model(config)

        try:
            _ckpt = torch.load(open(ckpt, "rb"), map_location=torch.device("cpu"))
            print(f"Successfully load ckpt {ckpt}")
            incompatibleKeys = self.encoder.load_state_dict(_ckpt["model"], strict=False)
            print(incompatibleKeys)        
        except Exception as e:
            print(f"Failed loading checkpoint form {ckpt}: {e}")        

        self.decoder = UPerNet(n_classes=n_classes,
                img_size=img_size,
                fc_dim=fpn_inplanes[-1],
                use_softmax=False,
                fpn_dim=256,
                fpn_inplanes=fpn_inplanes)

        if (self.bayar):
            self.bayar_conv = BayarConv2d(in_channels=1, out_channels=3, padding=2)
            self.noise_encoder = build_model(config)

            try:
                _ckpt = torch.load(open(ckpt, "rb"), map_location=torch.device("cpu"))
                print(f"Successfully load ckpt {ckpt}")
                incompatibleKeys = self.noise_encoder.load_state_dict(_ckpt["model"], strict=False)
                print(incompatibleKeys)        
            except Exception as e:
                print(f"Failed loading checkpoint form {ckpt}: {e}")   

            self.convs = []
            for fpn in fpn_inplanes:
                fpn_in = 2 * fpn if self.bayar else fpn
                self.convs.append(nn.Conv2d(fpn_in, fpn, kernel_size=3, padding=1))
            self.convs = nn.ModuleList(self.convs)

    @custom_fwd(cast_inputs=torch.float32)
    def forward(self, img, gt=None):
        fea_img = self.encoder(img)

        if (self.bayar):
            noise = self.bayar_conv(rgb2gray(img))
            fea_noise = self.noise_encoder(noise)

            x = []
            for i, conv in enumerate(self.convs):
                x.append(conv(torch.cat([fea_img[i], fea_noise[i]], dim = 1)))
        else:
            x = fea_img

        out_cls, out_seg, loss = self.decoder(x, gt)
        return out_cls, out_seg, loss

class FFN(nn.Module):
    def __init__(self, is_shortcut, in_features, hidden_features=None, out_features=None, act='relu', drop_path=0.0):
        super().__init__()

        self.is_shortcut = is_shortcut

        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Sequential(
            nn.Conv2d(in_features, hidden_features, 1, stride=1, padding=0),
            nn.BatchNorm2d(hidden_features),
        )
        self.act = act_layer(act)
        self.fc2 = nn.Sequential(
            nn.Conv2d(hidden_features, out_features, 1, stride=1, padding=0),
            nn.BatchNorm2d(out_features),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)

        if self.is_shortcut:
            x = self.drop_path(x) + shortcut
        else:
            x = self.drop_path(x)
        return x

class UPerNet(nn.Module):
    def __init__(self, n_classes, img_size, fc_dim=4096,
                 use_softmax=False, pool_scales=(1, 2, 3, 6),
                 fpn_inplanes=(256,512,1024,2048), fpn_dim=256):
        super(UPerNet, self).__init__()
        self.img_size = (img_size, img_size)

        self.use_softmax = use_softmax

        # PPM Module
        self.ppm_pooling = []
        self.ppm_conv = []

        for scale in pool_scales:
            # we use the feature map size instead of input image size, so down_scale = 1.0
            self.ppm_pooling.append(nn.AdaptiveAvgPool2d(scale)) # https://github.com/open-mmlab/mmsegmentation/blob/master/mmseg/models/decode_heads/psp_head.py
            self.ppm_conv.append(nn.Sequential(
                nn.Conv2d(fc_dim, 512, kernel_size=1, bias=False),
                nn.SyncBatchNorm(512),
                nn.ReLU(inplace=False)
            ))
        self.ppm_pooling = nn.ModuleList(self.ppm_pooling)
        self.ppm_conv = nn.ModuleList(self.ppm_conv)
        self.ppm_last_conv = conv3x3_bn_relu(fc_dim + len(pool_scales)*512, fpn_dim, 1)

        # FPN Module
        self.fpn_in = []
        for fpn_inplane in fpn_inplanes[:-1]: # skip the top layer
            self.fpn_in.append(nn.Sequential(
                nn.Conv2d(fpn_inplane, fpn_dim, kernel_size=1, bias=False),
                nn.SyncBatchNorm(fpn_dim),
                nn.ReLU(inplace=False)
            ))
        self.fpn_in = nn.ModuleList(self.fpn_in)

        self.upsample = []
        for i in range(len(fpn_inplanes) - 1): # skip the last layer
            self.upsample.append(nn.Sequential(
                nn.Conv2d(fpn_dim, 4 * fpn_dim, 3, 1, 1),
                nn.PixelShuffle(2),
            ))
        self.upsample = nn.ModuleList(self.upsample)

        # grapher
        reduce_ratios = [4,2,1,1]
        HW = (img_size // 4) * (img_size // 4)

        self.fpn_grapher_pre = []
        self.fpn_grapher = []
        self.fpn_grapher_post = []
        for ratio in reduce_ratios[:-1]: # skip the top layer
            self.fpn_grapher_pre.append(nn.Sequential(
                nn.Conv2d(fpn_dim, fpn_dim, 1, stride=1, padding=0),
                LayerNorm2d(fpn_dim)
            ))

            self.fpn_grapher.append(
                Grapher(fpn_dim, 9, 1, 'mr', 'gelu', 'batch',
                                    True, False, 0.2, ratio, n=HW, drop_path=0.2, relative_pos=True)
            )

            self.fpn_grapher_post.append(
                FFN(True, fpn_dim, fpn_dim * 4, act='gelu', drop_path=0.2)
            )

            HW = HW // 4

        self.fpn_grapher_pre = nn.ModuleList(self.fpn_grapher_pre)
        self.fpn_grapher = nn.ModuleList(self.fpn_grapher)
        self.fpn_grapher_post = nn.ModuleList(self.fpn_grapher_post)

        # output
        self.fpn_out = []
        for i in range(len(fpn_inplanes) - 1): # skip the top layer
            self.fpn_out.append(nn.Sequential(
                conv3x3_bn_relu(fpn_dim, fpn_dim, 1),
            ))
        self.fpn_out = nn.ModuleList(self.fpn_out)

        self.n_classes = n_classes

        # input: PPM out, input_dim: fpn_dim
        self.cls_head = nn.Sequential(
            conv3x3_bn_relu(fpn_dim, fpn_dim, 1),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(fpn_dim, self.n_classes, kernel_size=1, bias=True)
        )

        # input: FPN_2 (P2), input_dim: fpn_dim
        num_feat = 64
        self.seg_head = nn.Sequential(
            # conv_before_upsample
            nn.Conv2d(fpn_dim, num_feat, 3, 1, 1),
            nn.LeakyReLU(inplace=True),
            # upsample with upscale 4
            nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1),
            nn.PixelShuffle(2),
            nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1),
            nn.PixelShuffle(2),
            # conv_last
            nn.Conv2d(num_feat, self.n_classes, 3, 1, 1)
        )

    @custom_fwd(cast_inputs=torch.float32)
    def forward(self, conv_out, gt=None):

        conv5 = conv_out[-1]
        input_size = conv5.size()
        # ppm_out = [conv5]
        # roi = [] # fake rois, just used for pooling
        # for i in range(input_size[0]): # batch size
        #     roi.append(torch.Tensor([i, 0, 0, input_size[3], input_size[2]]).view(1, -1)) # b, x0, y0, x1, y1
        # roi = torch.cat(roi, dim=0).type_as(conv5)
        ppm_out = [conv5]
        for pool_scale, pool_conv in zip(self.ppm_pooling, self.ppm_conv):
            ppm_out.append(pool_conv(F.interpolate(
                pool_scale(conv5),
                (input_size[2], input_size[3]),
                mode='bilinear', align_corners=False)))
        ppm_out = torch.cat(ppm_out, 1)
        f = self.ppm_last_conv(ppm_out)

        out_cls = self.cls_head(f).squeeze(3).squeeze(2)

        fpn_feature_list = [f]
        loss = 0.0
        for i in reversed(range(len(conv_out) - 1)):
            # lateral branch
            conv_x = conv_out[i]
            conv_x = self.fpn_in[i](conv_x) 

            # top-down branch
            f = self.upsample[i](f) 
            f = conv_x + f

            f = self.fpn_grapher_pre[i](f) 
            f, l = self.fpn_grapher[i](f, gt)
            f = self.fpn_grapher_post[i](f)

            fpn_feature_list.append(self.fpn_out[i](f))
            loss += l
        fpn_feature_list.reverse() # [P2 - P5]

        out_seg = self.seg_head(fpn_feature_list[0])

        return out_cls, out_seg, loss