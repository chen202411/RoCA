
import torch
from dataset.dataset_fg_2 import MVTecADNoiseDataset, get_data_transforms
import numpy as np
import random
import os
from models.resnet import wide_resnet50_2
from models.de_resnet import de_wide_resnet50_2
from models.RoCA import RoCA
from dataset.dataset import MVTecDataset2
import argparse
from utils.utils import evaluation_batch,CNC,adaptive_beta,UAR
from torch.nn import functional as F

import warnings
import copy
import logging

warnings.filterwarnings("ignore")


def get_logger(name, save_path=None, level='INFO'):
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))

    log_format = logging.Formatter('%(message)s')
    streamHandler = logging.StreamHandler()
    streamHandler.setFormatter(log_format)
    logger.addHandler(streamHandler)

    if not save_path is None:
        os.makedirs(save_path, exist_ok=True)
        fileHandler = logging.FileHandler(os.path.join(save_path, 'log_new.txt'))
        fileHandler.setFormatter(log_format)
        logger.addHandler(fileHandler)

    return logger


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train(_class_, ckp_path):
    print_fn(_class_)
    setup_seed(111)
    total_iters = 10000
    batch_size = 4
    image_size = 256

    data_transform, gt_transform = get_data_transforms(image_size, image_size, _class_)
    train_path = '../mvtec_ad_2/' + _class_ + '/train'
    test_path = '../mvtec_ad_2/' + _class_
    anomaly_source_path = '../dtd/images/'
    train_data = MVTecADNoiseDataset(data_dir=train_path, anomaly_source_path=anomaly_source_path, transform=data_transform,
                                     gt_transform=gt_transform, classname=_class_)
    test_data = MVTecDataset2(root=test_path, transform=data_transform, gt_transform=gt_transform, phase="test")
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=8,
                                                   drop_last=False)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False, num_workers=8)

    encoder, bn = wide_resnet50_2(pretrained=True)
    decoder = de_wide_resnet50_2(pretrained=False, output_conv=2)

    encoder = encoder.to(device)
    bn = bn.to(device)
    decoder = decoder.to(device)
    encoder_freeze = copy.deepcopy(encoder)

    model = RoCA(encoder=encoder, encoder_freeze=encoder_freeze, bottleneck=bn, decoder=decoder)
    model = model.to(device)
    optimizer = torch.optim.AdamW(list(decoder.parameters()) + list(bn.parameters()),
                                  lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-5)
    optimizer2 = torch.optim.AdamW(list(encoder.parameters()),
                                   lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-5)
    print_fn('train image number:{}'.format(len(train_data)))
    print_fn('test image number:{}'.format(len(test_data)))

    auroc_px_best, auroc_sp_best, aupro_px_best = 0, 0, 0
    it = 0
    for epoch in range(int(np.ceil(total_iters / len(train_dataloader)))):
        model.train()

        loss_list = []
        for img, aug_img, anomaly_mask in train_dataloader:
            img = img.to(device)
            aug_img = aug_img.to(device)
            with torch.no_grad():
                anomaly_mask = anomaly_mask.to(device)
            # en_nor, de_nor= model(img,phase='1')
            en_nor, de_nor, en_aug, de_aug= model(img, aug_img)

            beta = adaptive_beta(it, total_iters, 0.5, 0.05)

            
            loss_nor = UAR(en_nor[:3], de_nor[:3], beta)/2+ \
                        UAR(en_nor[3:], de_nor[3:], beta)/2
            loss_aug = UAR(en_nor[:3], de_aug[3:], beta)/2+ \
                        UAR(en_nor[3:], de_aug[:3], beta)/2


            loss_r = loss_nor*0.5 + loss_aug*0.5

            loss_cnc = CNC(en_nor[3:],en_aug[:3], anomaly_mask)

            loss = loss_r + loss_cnc * 0.2
            optimizer.zero_grad()
            optimizer2.zero_grad()
            loss.backward()
            optimizer.step()
            optimizer2.step()
            loss_list.append(loss.item())
            if (it + 1) % 500 == 0:
                results = evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256)
                auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results
                
                model.train()

                print_fn('I-Auroc: {:.4f}, I-Ap: {:.4f}, I-F1: {:.4f}, P-Auroc:{:.4f}, P-Ap: {:.4f}, Aupro: {:.4f}, P-F1: {:.4f}'.
                                    format(auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, aupro_px, f1_px))
                if auroc_sp_best == 0 :
                    auroc_sp_best, ap_sp_best, f1_sp_best, auroc_px_best, ap_px_best, aupro_px_best, f1_px_best = \
                        auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, aupro_px, f1_px
                    torch.save({'model': model.state_dict(),}, ckp_path)
                else:
                    if auroc_sp + auroc_px + aupro_px >= auroc_sp_best + auroc_px_best + aupro_px_best:
                        auroc_sp_best, ap_sp_best, f1_sp_best, auroc_px_best, ap_px_best, aupro_px_best, f1_px_best = \
                            auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, aupro_px, f1_px
                        torch.save({'model': model.state_dict(),}, ckp_path)
            it += 1
            if it == total_iters:
                break
        print_fn('iter [{}/{}], loss:{:.4f}'.format(it, total_iters, np.mean(loss_list)))
    return auroc_sp_best, ap_sp_best, f1_sp_best, auroc_px_best, ap_px_best, aupro_px_best, f1_px_best


if __name__ == '__main__':
    os.environ['CUDA_LAUNCH_BLOCKING'] = "0"
    import argparse
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--save_dir', type=str, default='./saved_results')
    parser.add_argument('--save_name', type=str,
                        default='RoCA_mvtec')
    parser.add_argument('--gpu', default='0', type=str,
                        help='GPU id to use.')
    args = parser.parse_args()

    item_list = [
        'fabric',
        'fruit_jelly',
        'rice',
        'sheet_metal',        
        'vial',
        'wallplugs',
        'walnuts',
        'can', 
                 ]
    logger = get_logger(args.save_name, os.path.join(args.save_dir, args.save_name))
    print_fn = logger.info

    device = 'cuda:' + args.gpu if torch.cuda.is_available() else 'cpu'
    print_fn(device)
    result_list = []
    result_list_best = []
    for i, item in enumerate(item_list):
        ckp_path = os.path.join(args.save_dir, args.save_name) + '/' + item + '.pth'
        auroc_sp_best, ap_sp_best, f1_sp_best, auroc_px_best, ap_px_best, aupro_px_best, f1_px_best= train(item, ckp_path)
        print_fn('Best Auroc sample: {:.4f}, Sample Ap: {:.4f},Sample F1: {:.4f}, Auroc pixel:{:.4f}, Pixel Ap: {:.4f}, Pixel Aupro: {:.4f}, Pixel F1: {:.4f}'.
                                    format(auroc_sp_best, ap_sp_best, f1_sp_best, auroc_px_best, ap_px_best, aupro_px_best, f1_px_best))
        result_list_best.append([item, auroc_sp_best, ap_sp_best, f1_sp_best, auroc_px_best, ap_px_best, aupro_px_best, f1_px_best])
    best_auroc_sp = np.mean([result[1] for result in result_list_best])
    best_ap_sp = np.mean([result[2] for result in result_list_best])
    best_f1_sp = np.mean([result[3] for result in result_list_best])
    best_auroc_px = np.mean([result[4] for result in result_list_best])
    best_ap_px = np.mean([result[5] for result in result_list_best])
    best_aupro_px = np.mean([result[6] for result in result_list_best])
    best_f1_px = np.mean([result[7] for result in result_list_best])
    print_fn(result_list_best)
    print_fn('Best Auroc sample: {:.4f}, Sample Ap: {:.4f},Sample F1: {:.4f}, Auroc pixel:{:.4f}, Pixel Ap: {:.4f}, Pixel Aupro: {:.4f}, Pixel F1: {:.4f}'.
                                    format(best_auroc_sp, best_ap_sp, best_f1_sp, best_auroc_px, best_ap_px, best_aupro_px, best_f1_px))