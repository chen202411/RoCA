import torch
import numpy as np
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_recall_curve,f1_score
from sklearn.metrics import auc
from skimage import measure
import pandas as pd
from numpy import ndarray
from statistics import mean
from scipy.ndimage import gaussian_filter
import math
import torch
import torch.nn.functional as F



def UAR(a, b, beta, lambda_1 = 0.5):
    EPS = 1e-6
    cos_loss = torch.nn.CosineSimilarity()
    loss_c, loss_uar = 0, 0
    for item in range(len(a)):
        loss_c += torch.mean(1 - cos_loss(a[item].view(a[item].shape[0], -1).detach() ,
                                        b[item].view(b[item].shape[0], -1)))
        # 计算老师模型的预测概率和熵
        p_a = F.softmax(a[item].detach() , dim=1)  # (B, C, H, W, D)
        p_a_log = torch.log(p_a + EPS)
        H_a = -torch.sum(p_a * p_a_log, dim=1, keepdim=True)  # (B, 1, H, W, D)
        # 学生模型的预测概率和熵
        p_b = F.softmax(b[item], dim=1)  # (B, C, H, W, D)
        p_b_log = torch.log(p_b + EPS)
        H_b = -torch.sum(p_b * p_b_log, dim=1, keepdim=True)  # (B, 1, H, W, D)
        # 用 beta 缩放熵并取指数.放大了不确定性的程度
        exp_H_a = torch.exp(beta * H_a)
        exp_H_b = torch.exp(beta * H_b)

        denominator = exp_H_a + exp_H_b
        # denominator = torch.clamp(denominator, max=50.0) 
        # 计算加权后的均方差损失.其中 L(p^sS, p^t) 被实现为 (p_s - p_t)**2
        # weighted_error = (p_a - p_b)**2 / denominator
        # weighted_error = torch.mean(weighted_error.sum(dim=1) + beta * (H_a + H_b))
        # # 加上熵正则项并求平均
        # loss_uar += weighted_error
        # "先加后除"
        mse_per_pixel = torch.sum((p_a - p_b)**2, dim=1, keepdim=True)  # (B, 1, H, W)
        weighted_mse = mse_per_pixel / (exp_H_a + exp_H_b)
        loss_uar += torch.mean(weighted_mse + beta * (H_a + H_b))

    loss = (loss_c + loss_uar*lambda_1)/len(a)
    # loss = (loss_c)/len(a)
    return loss

def adaptive_beta(current_iter, total_iters, max_beta=5.0, min_beta=0.5):
    ratio = min_beta / max_beta
    exponent = current_iter / total_iters
    beta = max_beta * (ratio ** exponent)
    return beta

def CNC(a, b, anomaly_mask,
                      lambda_normal=0.5,
                      lambda_anom=0.5,
                      margin=0.3):
    cos_loss = torch.nn.CosineSimilarity(dim=1)
    total_loss = 0.0

    for i in range(len(a)):
        with torch.no_grad():
            mask = F.interpolate(anomaly_mask, size=a[i].shape[2:], mode='bilinear', align_corners=True)
            mask = (mask > 0.5).float()  # 
        cos = cos_loss(a[i], b[i])
        dist = (1 - cos).unsqueeze(1)

        norm_loss = F.l1_loss(dist * (1 - mask), torch.zeros_like(dist), reduction='sum')
        norm_count = (1 - mask).sum() + 1e-6  
        norm_loss = norm_loss / norm_count


        # raw_margin_loss = torch.relu(margin - dist)
        # anom_margin = raw_margin_loss * mask 
        anom_margin = torch.relu(margin - (dist * mask))
        # anom_loss = anom_margin.sum() / (mask.sum() + 1e-6)
        anom_sum = mask.sum()
        if anom_sum > 0:
            anom_loss = anom_margin.sum() / anom_sum
        else:
            anom_loss = 0.0 
        total_loss += lambda_normal * norm_loss + lambda_anom * anom_loss

    return total_loss/len(a)


def cal_anomaly_map(fs_list, ft_list, out_height=224, out_width=224, amap_mode='mul', log=False):
    if not isinstance(([out_height, out_width]), tuple):
        out_size = ([out_height, out_width])
    # if amap_mode == 'mul':
    #     anomaly_map = np.ones(out_size)
    # else:
    #     anomaly_map = np.zeros(out_size)

    if amap_mode == 'mul':
        anomaly_map = np.ones([out_height, out_width])
    else:
        anomaly_map = np.zeros([out_height, out_width])
    a_map_list = []
    for i in range(len(ft_list)):
        fs = fs_list[i]
        ft = ft_list[i]
        a_map = 1 - F.cosine_similarity(fs, ft)
        a_map = torch.unsqueeze(a_map, dim=1)
        a_map = F.interpolate(a_map, size=out_size, mode='bilinear', align_corners=True)
        a_map = a_map[0, 0, :, :].to('cpu').detach().numpy()
        a_map_list.append(a_map)
        if amap_mode == 'mul':
            anomaly_map *= a_map
        else:
            anomaly_map += a_map
    return anomaly_map, a_map_list

def return_best_thr(y_true, y_score):
    precs, recs, thrs = precision_recall_curve(y_true, y_score)

    f1s = 2 * precs * recs / (precs + recs + 1e-7)
    f1s = f1s[:-1]
    thrs = thrs[~np.isnan(f1s)]
    f1s = f1s[~np.isnan(f1s)]
    best_thr = thrs[np.argmax(f1s)]
    return best_thr
def evaluation_oct(model, dataloader, device, _class_=None, reduction='max'):
    model.eval()
    gt_list_sp = []
    pr_list_sp = []
    with torch.no_grad():
        for img, label, _ in dataloader:
            img = img.to(device)
            en, de = model(img, phase="test")
            anomaly_map, _ = cal_anomaly_map(en, de, img.shape[-2], img.shape[-1], amap_mode='a')
            anomaly_map = gaussian_filter(anomaly_map, sigma=4)
            gt_list_sp.append(label.item())
            if reduction == 'max':
                pr_list_sp.append(np.max(anomaly_map))
            elif reduction == 'mean':
                pr_list_sp.append(np.mean(anomaly_map))

        thresh = return_best_thr(gt_list_sp, pr_list_sp)
        acc = accuracy_score(gt_list_sp, pr_list_sp >= thresh)
        f1 = f1_score(gt_list_sp, pr_list_sp >= thresh)
        auroc_sp = round(roc_auc_score(gt_list_sp, pr_list_sp), 4)
    return auroc_sp, f1, acc




def compute_pro(masks: ndarray, amaps: ndarray, num_th: int = 200) -> None:
    """Compute the area under the curve of per-region overlaping (PRO) and 0 to 0.3 FPR
    Args:
        category (str): Category of product
        masks (ndarray): All binary masks in test. masks.shape -> (num_test_data, h, w)
        amaps (ndarray): All anomaly maps in test. amaps.shape -> (num_test_data, h, w)
        num_th (int, optional): Number of thresholds
    """

    assert isinstance(amaps, ndarray), "type(amaps) must be ndarray"
    assert isinstance(masks, ndarray), "type(masks) must be ndarray"
    assert amaps.ndim == 3, "amaps.ndim must be 3 (num_test_data, h, w)"
    assert masks.ndim == 3, "masks.ndim must be 3 (num_test_data, h, w)"
    assert amaps.shape == masks.shape, "amaps.shape and masks.shape must be same"
    assert set(masks.flatten()) == {0, 1}, "set(masks.flatten()) must be {0, 1}"
    assert isinstance(num_th, int), "type(num_th) must be int"

    df = pd.DataFrame([], columns=["pro", "fpr", "threshold"])
    # binary_amaps = np.zeros_like(amaps, dtype=np.bool)
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th = amaps.min()
    max_th = amaps.max()
    delta = (max_th - min_th) / num_th

    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th] = 0
        binary_amaps[amaps > th] = 1

        pros = []
        for binary_amap, mask in zip(binary_amaps, masks):
            for region in measure.regionprops(measure.label(mask)):
                axes0_ids = region.coords[:, 0]
                axes1_ids = region.coords[:, 1]
                tp_pixels = binary_amap[axes0_ids, axes1_ids].sum()
                pros.append(tp_pixels / region.area)

        inverse_masks = 1 - masks
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / inverse_masks.sum()

        # df = df.append({"pro": mean(pros), "fpr": fpr, "threshold": th}, ignore_index=True)
        new_row = pd.DataFrame({"pro": [mean(pros)], "fpr": [fpr], "threshold": [th]})
        df = pd.concat([df, new_row], ignore_index=True)
    # Normalize FPR from 0 ~ 1 to 0 ~ 0.3
    df = df[df["fpr"] < 0.3]
    df["fpr"] = df["fpr"] / df["fpr"].max()

    pro_auc = auc(df["fpr"], df["pro"])
    return pro_auc


def get_gaussian_kernel(kernel_size=3, sigma=2, channels=1):
    # Create a x, y coordinate grid of shape (kernel_size, kernel_size, 2)
    x_coord = torch.arange(kernel_size)
    x_grid = x_coord.repeat(kernel_size).view(kernel_size, kernel_size)
    y_grid = x_grid.t()
    xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()

    mean = (kernel_size - 1) / 2.
    variance = sigma ** 2.

    # Calculate the 2-dimensional gaussian kernel which is
    # the product of two gaussian distributions for two different
    # variables (in this case called x and y)
    gaussian_kernel = (1. / (2. * math.pi * variance)) * \
                      torch.exp(
                          -torch.sum((xy_grid - mean) ** 2., dim=-1) / \
                          (2 * variance)
                      )

    # Make sure sum of values in gaussian kernel equals 1.
    gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)

    # Reshape to 2d depthwise convolutional weight
    gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size)
    gaussian_kernel = gaussian_kernel.repeat(channels, 1, 1, 1)

    gaussian_filter = torch.nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=kernel_size,
                                      groups=channels,
                                      bias=False, padding=kernel_size // 2)

    gaussian_filter.weight.data = gaussian_kernel
    gaussian_filter.weight.requires_grad = False

    return gaussian_filter
def cal_anomaly_maps(fs_list, ft_list, out_height=224, out_width=224):
    out_size = (out_height, out_width)

    a_map_list = []
    for i in range(len(ft_list)):
        fs = fs_list[i]
        ft = ft_list[i]
        a_map = 1 - F.cosine_similarity(fs, ft)
        a_map = torch.unsqueeze(a_map, dim=1)
        a_map = F.interpolate(a_map, size=out_size, mode='bilinear', align_corners=True)
        a_map_list.append(a_map)
    anomaly_map = torch.cat(a_map_list, dim=1).mean(dim=1, keepdim=True)
    return anomaly_map, a_map_list
def f1_score_max(y_true, y_score):
    precs, recs, thrs = precision_recall_curve(y_true, y_score)

    f1s = 2 * precs * recs / (precs + recs + 1e-7)
    f1s = f1s[:-1]
    return f1s.max()
def evaluation_batch(model, dataloader, device, _class_=None, max_ratio=0, resize_mask=None):
    model.eval()
    gt_list_px = []
    pr_list_px = []
    gt_list_sp = []
    pr_list_sp = []
    gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=4).to(device)

    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        for img, gt, label, img_path in dataloader:
            img = img.to(device)
            # starter.record()
            output = model(img)
            # ender.record()
            # torch.cuda.synchronize()
            # curr_time = starter.elapsed_time(ender)
            en, de = output[0], output[1]

            # anomaly_map, _ = cal_anomaly_maps(en, de, img.shape[-1])
            # anomaly_map = anomaly_map - anomaly_map.mean(dim=[1, 2, 3]).view(-1, 1, 1, 1)
            anomaly_map, _ = cal_anomaly_maps(en, de, img.shape[-2], img.shape[-1])

            if resize_mask is not None:
                anomaly_map = F.interpolate(anomaly_map, size=resize_mask, mode='bilinear', align_corners=False)
                gt = F.interpolate(gt, size=resize_mask, mode='nearest')

            anomaly_map = gaussian_kernel(anomaly_map)

            gt = gt.bool()
            if gt.shape[1] > 1:
                gt = torch.max(gt, dim=1, keepdim=True)[0]

            gt_list_px.append(gt)
            pr_list_px.append(anomaly_map)
            gt_list_sp.append(label)

            if max_ratio == 0:
                sp_score = torch.max(anomaly_map.flatten(1), dim=1)[0]
            else:
                anomaly_map = anomaly_map.flatten(1)
                sp_score = torch.sort(anomaly_map, dim=1, descending=True)[0][:, :int(anomaly_map.shape[1] * max_ratio)]
                sp_score = sp_score.mean(dim=1)
            pr_list_sp.append(sp_score)

        gt_list_px = torch.cat(gt_list_px, dim=0)[:, 0].cpu().numpy()
        pr_list_px = torch.cat(pr_list_px, dim=0)[:, 0].cpu().numpy()
        gt_list_sp = torch.cat(gt_list_sp).flatten().cpu().numpy()
        pr_list_sp = torch.cat(pr_list_sp).flatten().cpu().numpy()

        aupro_px = round(compute_pro(gt_list_px, pr_list_px),4)

        gt_list_px, pr_list_px = gt_list_px.ravel(), pr_list_px.ravel()

        auroc_px = round(roc_auc_score(gt_list_px, pr_list_px),4)
        auroc_sp = round(roc_auc_score(gt_list_sp, pr_list_sp),4)
        ap_px = round(average_precision_score(gt_list_px, pr_list_px),4)
        ap_sp = round(average_precision_score(gt_list_sp, pr_list_sp),4)

        f1_sp = round(f1_score_max(gt_list_sp, pr_list_sp),4)
        f1_px = round(f1_score_max(gt_list_px, pr_list_px),4)

    return [auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px]

from torch.optim.lr_scheduler import _LRScheduler
from torch.optim.lr_scheduler import ReduceLROnPlateau


class WarmCosineScheduler(_LRScheduler):

    def __init__(self, optimizer, base_value, final_value, total_iters, warmup_iters=0, start_warmup_value=0, ):
        self.final_value = final_value
        self.total_iters = total_iters
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

        iters = np.arange(total_iters - warmup_iters)
        schedule = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))
        self.schedule = np.concatenate((warmup_schedule, schedule))

        super(WarmCosineScheduler, self).__init__(optimizer)

    def get_lr(self):
        if self.last_epoch >= self.total_iters:
            return [self.final_value for base_lr in self.base_lrs]
        else:
            return [self.schedule[self.last_epoch] for base_lr in self.base_lrs]


def evaluation_noseg(model, dataloader, device, _class_=None, reduction='max'):
    model.eval()
    gt_list_sp = []
    pr_list_sp = []
    with torch.no_grad():
        for img, label, _ in dataloader:
            img = img.to(device)
            en, de = model(img)

            anomaly_map, _ = cal_anomaly_map(en, de, img.shape[-2], img.shape[-1], amap_mode='a')
            anomaly_map = gaussian_filter(anomaly_map, sigma=4)
            gt_list_sp.append(label.item())
            if reduction == 'max':
                pr_list_sp.append(np.max(anomaly_map))
            elif reduction == 'mean':
                pr_list_sp.append(np.mean(anomaly_map))

        thresh = return_best_thr(gt_list_sp, pr_list_sp)
        acc = accuracy_score(gt_list_sp, pr_list_sp >= thresh)
        f1 = f1_score(gt_list_sp, pr_list_sp >= thresh)
        auroc_sp = round(roc_auc_score(gt_list_sp, pr_list_sp), 4)
    return auroc_sp, f1, acc
