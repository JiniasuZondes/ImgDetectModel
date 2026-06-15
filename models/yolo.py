import torch
import torch.nn as nn
import math

def autopad(k, p=None, d=1):
    if d > 1: k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None: p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p

class Conv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()
    def forward(self, x): return self.act(self.bn(self.conv(x)))

class Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
    def forward(self, x): return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

# áp dụng c2f và sppf của yoloV8 để tăng trích xuất feature
class C2f(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n))
    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class SPPF(nn.Module):
    def __init__(self, c1, c2, k=5):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat([x, y1, y2, self.m(y2)], 1))

class YOLOXHead(nn.Module):
    def __init__(self, in_channels, num_classes=5):
        super().__init__()
        # chia ra 2 nhánh để học riêng
        self.cls_convs = nn.Sequential(Conv(in_channels, in_channels, 3), Conv(in_channels, in_channels, 3))
        self.reg_convs = nn.Sequential(Conv(in_channels, in_channels, 3), Conv(in_channels, in_channels, 3))
        
        self.cls_preds = nn.Conv2d(in_channels, num_classes, 1)
        self.reg_preds = nn.Conv2d(in_channels, 4, 1)
        self.obj_preds = nn.Conv2d(in_channels, 1, 1)

        # khởi tạo bias đặc biệt để ổn định lúc mới train
        b_cls = self.cls_preds.bias.view(1, -1)
        b_cls.data.fill_(-math.log((1 - 0.01) / 0.01))
        b_obj = self.obj_preds.bias.view(1, -1)
        b_obj.data.fill_(-math.log((1 - 0.01) / 0.01))

    def forward(self, x):
        cls_feat = self.cls_convs(x)
        reg_feat = self.reg_convs(x)
        
        cls_out = self.cls_preds(cls_feat)
        reg_out = self.reg_preds(reg_feat)
        obj_out = self.obj_preds(reg_feat)
        
        out = torch.cat([reg_out, obj_out, cls_out], dim=1)
        return out

class YOLOMultiScale(nn.Module):
    def __init__(self, num_classes=5): 
        super().__init__()
        ch = [32, 64, 128, 256, 512]
        self.num_classes = num_classes
        
        self.stem = nn.Sequential(Conv(3, ch[0], 3, 2), Conv(ch[0], 64, 3, 2))
        self.layer1 = nn.Sequential(C2f(64, 64, 1, True))
        self.layer2 = nn.Sequential(Conv(64, ch[2], 3, 2), C2f(ch[2], ch[2], 2, True))   
        self.layer3 = nn.Sequential(Conv(ch[2], ch[3], 3, 2), C2f(ch[3], ch[3], 2, True))   
        self.layer4 = nn.Sequential(Conv(ch[3], ch[4], 3, 2), C2f(ch[4], ch[4], 1, True), SPPF(ch[4], ch[4], 5))

        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.n1 = C2f(ch[4] + ch[3], ch[3], 1, False)
        self.n2 = C2f(ch[3] + ch[2], ch[2], 1, False) 
        self.down1 = Conv(ch[2], ch[2], 3, 2)
        self.n3 = C2f(ch[2] + ch[3], ch[3], 1, False) 
        self.down2 = Conv(ch[3], ch[3], 3, 2)
        self.n4 = C2f(ch[3] + ch[4], ch[4], 1, False) 

        self.head_s = YOLOXHead(ch[2], num_classes)
        self.head_m = YOLOXHead(ch[3], num_classes)
        self.head_l = YOLOXHead(ch[4], num_classes)
        self.strides = [8, 16, 32]

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        feat_s = self.layer2(x) # stride 8
        feat_m = self.layer3(feat_s) # stride 16
        feat_l = self.layer4(feat_m) # stride 32

        up_m = self.up(feat_l)
        concat_m = torch.cat([up_m, feat_m], dim=1)
        neck_m = self.n1(concat_m)

        up_s = self.up(neck_m)
        concat_s = torch.cat([up_s, feat_s], dim=1)
        neck_s = self.n2(concat_s)

        down_m = self.down1(neck_s)
        concat_m_down = torch.cat([down_m, neck_m], dim=1)
        neck_m_out = self.n3(concat_m_down)

        down_l = self.down2(neck_m_out)
        concat_l_down = torch.cat([down_l, feat_l], dim=1)
        neck_l_out = self.n4(concat_l_down)

        out_s = self.head_s(neck_s)
        out_m = self.head_m(neck_m_out)
        out_l = self.head_l(neck_l_out)
        
        outputs = []
        for out in [out_s, out_m, out_l]:
            b, c, h, w = out.shape
            out = out.view(b, c, h * w).permute(0, 2, 1)
            outputs.append(out)
            
        return torch.cat(outputs, dim=1)