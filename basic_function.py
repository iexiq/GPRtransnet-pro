import os
import numpy as np
import scipy.stats as st
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import torchvision.utils as vutils
except Exception:
    vutils = None
import scipy.io as sio
from skimage import feature

# from IPython.core import debugger
# debug = debugger.Pdb().set_trace
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

def save_visual_comparison(observe, prior, target, predict, save_path, index):
    """
    绘制对比图：仅修正视觉遮挡和B-scan方向，不改动数据尺寸逻辑。
    """
    # 1. 数据转换
    # observe 加 .T 修正 B-scan 方向
    obs_img = observe.squeeze().cpu().detach().numpy().T
    prior_img = prior.squeeze().cpu().detach().numpy()
    gt_img = target.squeeze().cpu().detach().numpy()
    pred_img = predict.squeeze().cpu().detach().numpy()
    
    # 2. 计算残差
    residual = np.abs(gt_img - pred_img)
    
    # 3. 创建画布
    # figsize 设宽一点，给每个像素足够的显示空间
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    # 绘图参数：
    # nearest: 保证边缘锐利，不模糊
    # auto: 自动拉伸填满
    plot_args = {'aspect': 'auto', 'interpolation': 'nearest'}
    
    # 数据和标题列表
    images = [obs_img, prior_img, gt_img, pred_img, residual]
    titles = ['Observation', 'Sparse Prior', 'Ground Truth', 'Prediction', 'Residual']
    cmaps = ['seismic', 'jet', 'jet', 'jet', 'inferno']
    
    for i, ax in enumerate(axes):
        # 画图
        im = ax.imshow(images[i], cmap=cmaps[i], **plot_args)
        
        # 设置标题
        ax.set_title(titles[i], fontsize=10)
        
        # 【核心修改点】：彻底关闭坐标轴和边框
        # 这能防止黑色的坐标轴线压住第0列和第99列的像素，解决“看起来窄”的问题
        ax.set_axis_off()
        
        # 统一数值显示范围，保证颜色准确
        if i in [1, 2, 3]: # Prior, GT, Pred 固定 0-1
            im.set_clim(0, 1)
        elif i == 4: # Residual 固定范围
            im.set_clim(0, 0.2)
            # 色标条
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 4. 保存
    dir_path = os.path.join(os.path.dirname(save_path), 'visual_comparison')
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
        
    filename = os.path.basename(save_path).replace('.mat', f'_{index}.png')
    full_path = os.path.join(dir_path, filename)
    
    # 【核心修改点】：pad_inches=0 移除白边，让像素撑满图片
    plt.savefig(full_path, dpi=150, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    
def normalize(data):
    batch = data.size(0)
    for i in range(batch):
        data[i] =  (data[i] - data[i].min()) / (data[i].max() - data[i].min())
    return data


def colortojet(img):
    cmap=plt.get_cmap('jet')
    img = img.numpy()
    img_jet = cmap(img)[:,:,:,0:3]
    img_out = torch.from_numpy(img_jet).transpose(0,3).squeeze(-1).float()
    return img_out


def AGC_mats(data, dt=1.0*1.0e-5, parameters=0.05, options=1):
    num = data.shape[0]
    out = data.copy()
    for i in range(num):
        out[i,0] = AGC_mat(data[i,0], dt, parameters, options)
        print("num: "+str(i+1))
    return out


def AGC_mat(data, dt=1.0*1.0e-5, parameters=0.05, options=1):
    import matlab.engine
    eng = matlab.engine.start_matlab()
    mat_data = matlab.double(data.tolist())
    agc_data = eng.AGCgain(mat_data, dt, parameters, options)
    agc_data = np.array(agc_data)
    return agc_data


def get_learning_rate(optimizer):
    lr=[]
    for param_group in optimizer.param_groups:
        lr +=[ param_group['lr'] ]
    return lr


def save_checkpoint(state, filename='checkpoint.pth.tar'):
    torch.save(state, filename)


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.minimum = 1000000
        self.maximum = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        self.minimum = val if self.minimum > val else self.minimum
        self.maximum = val if self.maximum < val else self.maximum
        

def to_tensorboard(lock, writer, img, iter_num, tag='Obs&Pre', nrow=8, norm=False):
    lock.acquire()
    show_img = vutils.make_grid(img, nrow=nrow, padding=2, normalize=norm, scale_each=norm, pad_value=0)
    writer.add_image(tag, show_img, iter_num)           
    lock.release()

    
# def visualize_img(input, target, prob):
#     img = torch.zeros_like(input, device='cpu', requires_grad=False)
#     img.copy_(input)
#     img = img.repeat(1,3,1,1)
#     img = F.interpolate(img, size=200)
#     batchsize = input.size(0)
#     for i in range(batchsize):
#         img_pil = transforms.functional.to_pil_image(norm(img[i]))
#         img_draw = ImageDraw.Draw(img_pil)
#         font = ImageFont.truetype('Arial.ttf', 20)
#         img_draw.text((0, 0),str(target[i].item())+'/'+str("%.4f" % prob[i].item()),(255,0,0),font=font)
#         img[i] = transforms.functional.to_tensor(img_pil)
#     return img    
    

# def save_img(lock, img, path, nrow=8, norm=False):
#     lock.acquire()
#     batch = img.size(0)
#     for i in range(batch):
#         tpath = path[i].replace('valid','valid_predict').replace('test','test_predict').replace('train','train_predict').replace('mat','png')
#         File_Path = tpath[0:tpath.rfind('/')]
#         if not os.path.exists(File_Path):
#             os.makedirs(File_Path)
#         vutils.save_image(img[i], tpath, nrow=nrow, padding=0, normalize=norm, scale_each=norm)
#     lock.release()


def save_mat(data, path, postfix):
    tpath = path[0].replace('valid','valid_predict_mat').replace('test','test_predict_mat').replace('train','train_predict_mat')
    File_Path = tpath[0:tpath.rfind('/')]
    if not os.path.exists(File_Path):
        os.makedirs(File_Path)
    filename = tpath[0:tpath.rfind('.')] + '_' + postfix + '.mat'
    sio.savemat(filename, {postfix: data})


def save_feature(lock, img, feature, path):
    lock.acquire()
    batch = img.size(0)
    for i in range(batch):
        img_path = path[i].replace('valid','valid_predict').replace('test','test_predict').replace('train','train_predict').replace('mat','png')
        feat_path = path[i].replace('valid','valid_predict').replace('test','test_predict').replace('train','train_predict').replace('.mat','_feat.png')
        File_Path = img_path[0:img_path.rfind('/')]
        if not os.path.exists(File_Path):
            os.makedirs(File_Path)
        vutils.save_image(img[i], img_path, nrow=1, padding=0, normalize=False, scale_each=False)
        vutils.save_image(feature[i].unsqueeze(1), feat_path, nrow=20, padding=0, normalize=True, scale_each=True)
    lock.release()


def edge_detect(x):   
    batch_size = x.size()[0]
    h_x = x.size()[2]
    w_x = x.size()[3]
    h_tv = torch.pow((x[:,:,1:,:-1]-x[:,:,:h_x-1,:-1]),2).sum(1, True)
    w_tv = torch.pow((x[:,:,:-1,1:]-x[:,:,:-1,:w_x-1]),2).sum(1, True)
    return F.pad(h_tv + w_tv, (0, 1, 0, 1), 'replicate')    
 

def canny(im):
    edge = feature.canny(im.squeeze().cpu().numpy()).astype(np.float16)
    return torch.from_numpy(edge).unsqueeze(0).unsqueeze(0).cuda()

    
class TVLoss(nn.Module):
    def __init__(self,TVLoss_weight=1):
        super(TVLoss,self).__init__()
        self.TVLoss_weight = TVLoss_weight

    def forward(self,x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = self._tensor_size(x[:,:,1:,:])
        count_w = self._tensor_size(x[:,:,:,1:])
        h_tv = torch.pow((x[:,:,1:,:]-x[:,:,:h_x-1,:]),2).sum()
        w_tv = torch.pow((x[:,:,:,1:]-x[:,:,:,:w_x-1]),2).sum()
        return self.TVLoss_weight*2*(h_tv/count_h+w_tv/count_w)/batch_size

    def _tensor_size(self,t):
        return t.size()[1]*t.size()[2]*t.size()[3]
    

class SegLoss(nn.Module):
    def __init__(self, ignore_label=-100):
        super(SegLoss, self).__init__()
        self.obj = torch.nn.CrossEntropyLoss(ignore_index=ignore_label)
    def forward(self, pred, label):        
        loss = self.obj(pred, label)
        return loss    
    

class EdgeLoss(nn.Module):
    def __init__(self, mode='normal'):
        super(EdgeLoss, self).__init__()
        self.mode = mode
    def forward(self, pred, target):
        #pred_edge = torch.tanh(edge_detect(pred)) 
        #target = nn.functional.interpolate(target, pred_edge.size()[2:3])
        beta = 1 - torch.mean(target)
        weights = 1 - beta + (2 * beta - 1) * target
        if self.mode == 'normal':
            loss = F.binary_cross_entropy(pred, target, weights)
        else:
            loss = F.binary_cross_entropy_with_logits(pred, target, weights)
        #loss = nn.functional.mse_loss(pred_edge, target)
        return loss


class EdgeLossVanila(nn.Module):
    def __init__(self, mode='normal'):
        super(EdgeLossVanila, self).__init__()
        self.mode = mode
    def forward(self, pred, target):
        if self.mode == 'normal':
            loss = F.binary_cross_entropy(pred, target)
        else:
            loss = F.binary_cross_entropy_with_logits(pred, target)
        return loss


class SoftEdgeLoss(nn.Module):
    def __init__(self, mode='normal'):
        super(SoftEdgeLoss, self).__init__()
        self.mode = mode
    def forward(self, pred, target):
        kernel = torch.from_numpy(gkern(kernlen=5)).float().unsqueeze(0).unsqueeze(0).cuda()
        pred = nn.functional.pad(pred, (2,2,2,2), 'replicate')
        pred = F.conv2d(pred, kernel)
        # target = (target-target.min())/(target.max()-target.min())
        beta = 1 - torch.mean(target)
        weights = 1 - beta + (2 * beta - 1) * target
        if self.mode == 'normal':
            loss = F.binary_cross_entropy(pred, target, weights)
        else:
            loss = F.binary_cross_entropy_with_logits(pred, target, weights)
        return loss


class SoftIOU(nn.Module):
    def __init__(self):
        super(SoftIOU, self).__init__()
    def forward(self, pred, target):
        kernel = torch.from_numpy(gkern(kernlen=7)).float().unsqueeze(0).unsqueeze(0).cuda()
        pred_soft = nn.functional.pad(pred, (3,3,3,3), 'replicate')
        pred_soft = F.conv2d(pred_soft, kernel)
        pred_soft = (pred_soft - pred_soft.min()) / (pred_soft.max() - pred_soft.min())
        if torch.sum(pred) <= 0:
            #torch.sum(torch.isnan(TP))>0:
            #debug()
            Fmeasure = torch.zeros(1)  
        else:
            TP = torch.sum(pred_soft[target == 1])
            Precise = TP / torch.sum(pred)
            Recall = TP / torch.sum(target)
            Fmeasure = 2 * (Precise * Recall) / (Precise + Recall)      
        return Fmeasure #, Precise, Recall


def gkern(kernlen=21, nsig=3):
    """Returns a 2D Gaussian kernel array."""
    interval = (2*nsig+1.)/(kernlen)
    x = np.linspace(-nsig-interval/2., nsig+interval/2., kernlen+1)
    kern1d = np.diff(st.norm.cdf(x))
    kernel_raw = np.sqrt(np.outer(kern1d, kern1d))
    kernel = kernel_raw/kernel_raw.sum()
    return kernel


def TransformedDomainRecursiveFilter(Img, D, sigma):
    sqr2 = 1.4142135623730951
    a = torch.exp(torch.Tensor([-sqr2/sigma])).cuda()
    V = torch.pow(a,D)
    b,c,h,w = Img.shape
    for i in range(1,w,1):
        Img[:,:,:,i] = Img[:,:,:,i] + V[:,:,:,i] * (Img[:,:,:,i-1] - Img[:,:,:,i])
    for i in range(w-2,-1,-1):
        Img[:,:,:,i] = Img[:,:,:,i] + V[:,:,:,i+1] * (Img[:,:,:,i+1] - Img[:,:,:,i])
    return Img


class Domain_Transform(nn.Module):
    def __init__(self, sigma_s = 60, sigma_r = 0.4, iter_num=2):
        super(Domain_Transform, self).__init__()
        self.sigma_s = sigma_s
        self.sigma_r = sigma_r
        #self.sigma_s = nn.Parameter(torch.Tensor(1))
        #self.sigma_r = nn.Parameter(torch.Tensor(1))
        #self.sigma_s.data.fill_(sigma_s)
        #self.sigma_r.data.fill_(sigma_r)
        self.iter_num = iter_num
    def forward(self, img, edge):      ###########forward?
        dHdx = (1 + self.sigma_s/self.sigma_r * edge)
        dVdy = dHdx.transpose(2,3)
        sqr3 = 1.7320508075688772
        for i in range(self.iter_num):
            sigma_i = self.sigma_s*sqr3*torch.pow(torch.Tensor([2]),self.iter_num-(i+1))/torch.sqrt(torch.pow(torch.Tensor([4]),self.iter_num)-1);
            img = TransformedDomainRecursiveFilter(img, dHdx, sigma_i);
            img = img.transpose(2,3)
            img = TransformedDomainRecursiveFilter(img, dVdy, sigma_i);
            img = img.transpose(2,3)
        return img


def gaussian(window_size, sigma):
    gauss = torch.exp(torch.Tensor([-(x - window_size//2)**2/float(2*sigma**2) for x in range(window_size)]))
    return gauss/gauss.sum()


def create_window(window_size, channel=1):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def ssim(img1, img2, window_size=11, window=None, size_average=True, full=False, val_range=None):
    # Value range can be different from 255. Other common ranges are 1 (sigmoid) and 2 (tanh).
    if val_range is None:
        if torch.max(img1) > 128:
            max_val = 255
        else:
            max_val = 1

        if torch.min(img1) < -0.5:
            min_val = -1
        else:
            min_val = 0
        L = max_val - min_val
    else:
        L = val_range

    padd = 0
    (_, channel, height, width) = img1.size()
    if window is None:
        real_size = min(window_size, height, width)
        window = create_window(real_size, channel=channel).to(img1.device)

    mu1 = F.conv2d(img1, window, padding=padd, groups=channel)
    mu2 = F.conv2d(img2, window, padding=padd, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=padd, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padd, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padd, groups=channel) - mu1_mu2

    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2
    EPSILON = 1e-12
    v1 = 2.0 * sigma12 + C2
    v2 = sigma1_sq + sigma2_sq + C2 + EPSILON
    # v2 = sigma1_sq + sigma2_sq + C2
    cs = torch.mean(v1 / v2)  # contrast sensitivity

    ssim_map = ((2 * mu1_mu2 + C1) * v1) / ((mu1_sq + mu2_sq + C1) * v2)

    if size_average:
        ret = ssim_map.mean()
    else:
        ret = ssim_map.mean(1).mean(1).mean(1)

    if full:
        return ret, cs
    return ret


def msssim(img1, img2, window_size=11, size_average=True, val_range=None, normalize=False):
    EPSILON_PROD = 1e-8
    device = img1.device
    weights = torch.FloatTensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333]).to(device)
    levels = weights.size()[0]
    mssim = []
    mcs = []
    for _ in range(levels):
        sim, cs = ssim(img1, img2, window_size=window_size, size_average=size_average, full=True, val_range=val_range)
        mssim.append(sim)
        mcs.append(cs)

        img1 = F.avg_pool2d(img1, (2, 2))
        img2 = F.avg_pool2d(img2, (2, 2))

    mssim = torch.stack(mssim)
    mcs = torch.stack(mcs)

    # Normalize (to avoid NaNs during training unstable models, not compliant with original definition)
    # if normalize:
    mssim = (mssim + 1) / 2
    mcs = (mcs + 1) / 2

    pow1 = mcs ** weights
    pow2 = mssim ** weights
    pow1 = pow1 + EPSILON_PROD
    pow2 = pow2 + EPSILON_PROD
    # From Matlab implementation https://ece.uwaterloo.ca/~z70wang/research/iwssim/
    output = torch.prod(pow1[:-1] * pow2[-1])
    return output


# Classes to re-use window
class SSIM(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True, val_range=None):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.val_range = val_range

        # Assume 1 channel for SSIM
        self.channel = 1
        self.window = create_window(window_size)

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()

        if channel == self.channel and self.window.dtype == img1.dtype:
            window = self.window
        else:
            window = create_window(self.window_size, channel).to(img1.device).type(img1.dtype)
            self.window = window
            self.channel = channel

        return ssim(img1, img2, window=window.to(img1.device), window_size=self.window_size, size_average=self.size_average)


class MSSSIM(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True, channel=1):
        super(MSSSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = channel

    def forward(self, img1, img2):
        # TODO: store window between calls if possible
        return msssim(img1, img2, window_size=self.window_size, size_average=self.size_average)
def correlation_loss(f_feat, s_map, target_size=(16, 16), eps=1e-6):
    """
    让 feature 的相似性矩阵与预测图(介电常数)的相似性矩阵一致
    f_feat: [B, C, H1, W1]
    s_map : [B, 1, H2, W2]  (通常是 sigmoid 输出, in [0,1])
    """
    B, C, _, _ = f_feat.shape
    Ht, Wt = target_size
    N = Ht * Wt

    # 1) 下采样（强烈建议 16x16 或 20x20，32x32 也行但更费）
    f_small = F.adaptive_avg_pool2d(f_feat, target_size)     # [B,C,Ht,Wt]
    s_small = F.adaptive_avg_pool2d(s_map,  target_size)     # [B,1,Ht,Wt]

    # 2) reshape
    f = f_small.flatten(2).transpose(1, 2)  # [B,N,C]
    s = s_small.flatten(2).transpose(1, 2)  # [B,N,1]

    # 3) 对 N 维做中心化（很重要）
    f = f - f.mean(dim=1, keepdim=True)     # [B,N,C]
    s = s - s.mean(dim=1, keepdim=True)     # [B,N,1]

    # 4) 归一化
    # f：对特征维C做normalize，得到余弦相似
    f = F.normalize(f, dim=-1, eps=eps)     # [B,N,C]
    # s：对 N 维做标准化（不要对 dim=-1！）
    s = s / (s.std(dim=1, keepdim=True) + eps)  # [B,N,1]

    # 5) 相似性矩阵
    F_corr = torch.bmm(f, f.transpose(1, 2))           # [B,N,N]  (cosine-like)
    S_corr = torch.bmm(s, s.transpose(1, 2)) / (N - 1) # [B,N,N]  (correlation-like)

    # 6) 让两者接近：SmoothL1 比 MSE 更稳
    loss = F.smooth_l1_loss(F_corr, S_corr)
    return loss

# ---------------------------
# 物理公式：由 epsilon -> compactness
# epsilon 输入是归一化后的 [0,1]，需要反归一化到真实介电常数范围
# ---------------------------

MIN_EPS = 0.0
MAX_EPS = 17.0

def calculate_compactness_with_K(epsilon_eff_norm: torch.Tensor, K_eff: torch.Tensor):
    """
    epsilon_eff_norm: [B,1,H,W]  归一化介电常数(0~1)
    K_eff: [B,1] 或 [B] 或 [B,1,1,1]  网络输出的混合参数(标量/样本)
    return: compactness_norm [B,1,H,W] (0~1), 即 C/100
    """
    # 1) 反归一化
    eps = epsilon_eff_norm * (MAX_EPS - MIN_EPS) + MIN_EPS

    # 2) K reshape 成可广播
    if K_eff.dim() == 1:
        K_eff = K_eff.view(-1, 1)
    if K_eff.dim() == 2:
        K_eff = K_eff.view(-1, 1, 1, 1)

    # 3) 物理关系：C = (sqrt(eps) - 1) * K
    sqrt_eps = torch.sqrt(torch.clamp(eps, min=1e-6))
    C = (sqrt_eps - 1.0) * K_eff

    # 4) 输出归一化到 0~1
    return torch.clamp(C / 100.0, min=0.0, max=1.0)


def compactness_from_epsilon_truth(epsilon_truth_norm: torch.Tensor, K0: float = None):
    """
    用固定 K0 从 epsilon_truth 生成伪标签 C_pseudo，只用于训练早期稳定。
    epsilon_truth_norm: [B,1,H,W] 归一化介电常数
    """
    if K0 is None:
        # 33.32
        K0 = 2650.0 / (4.416 * 1800.0) * 100.0

    eps = epsilon_truth_norm * (MAX_EPS - MIN_EPS) + MIN_EPS
    sqrt_eps = torch.sqrt(torch.clamp(eps, min=1e-6))
    C = (sqrt_eps - 1.0) * K0
    return torch.clamp(C / 100.0, min=0.0, max=1.0)
