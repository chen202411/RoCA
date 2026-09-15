import PIL
from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
import torch
import cv2
import glob
from utils.perlin import perlin_noise, get_forehead_mask
from torchvision import transforms
import PIL
from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
import torch
import cv2
import glob
from torchvision import transforms

SAVE_SYNTHETIC = False

MVTEC_CLASS_NAMES = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid',
    'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
    'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]


class ResizeShortestEdgeToMultiple32(object):

    
    def __init__(self, target_size):
        self.target_size = target_size
    
    def __call__(self, image):
        is_pil = isinstance(image, PIL.Image.Image)
        
        if is_pil:
            pil_image = image
            image = np.array(image)
        
        H, W = image.shape[:2]
        
        target_short_side = round(self.target_size / 32) * 32
        
        if H <= W:  
            scale = target_short_side / H
            
            new_W = int(W * scale)
            new_W = (new_W // 32) * 32
            
            new_H = target_short_side
        else:  
            scale = target_short_side / W
            
            new_H = int(H * scale)
            new_H = (new_H // 32) * 32
            
            new_W = target_short_side
        
        resized_image = cv2.resize(image, (new_W, new_H), interpolation=cv2.INTER_AREA)
        
        if is_pil:
            if len(resized_image.shape) == 3 and resized_image.shape[2] == 3:
                return PIL.Image.fromarray(resized_image, 'RGB')
            return PIL.Image.fromarray(resized_image)
        
        return resized_image
    

def get_data_transforms(size, isize,c):
    mean_train = [0.485, 0.456, 0.406]
    std_train = [0.229, 0.224, 0.225]
    if c in ['fruit_jelly']:
        ResizeShor = ResizeShortestEdgeToMultiple32(480)
    # elif c in ['can']:
    #     ResizeShor = ResizeShortestEdgeToMultiple32(448)
    elif c in ['sheet_metal',]:
        ResizeShor = ResizeShortestEdgeToMultiple32(288)
    elif c in ['vial','walnuts','can']:
        ResizeShor = ResizeShortestEdgeToMultiple32(320)
    else:
        ResizeShor = ResizeShortestEdgeToMultiple32(512)
    data_transforms = transforms.Compose([
        ResizeShor,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_train,
                             std=std_train)])    

    gt_transforms = transforms.Compose([
        ResizeShor,
        transforms.ToTensor()])
    return data_transforms, gt_transforms



class MVTecADNoiseDataset(Dataset):   # for train with anomaly images(add noise)
    def __init__(self, data_dir, anomaly_source_path=None, transform=None, gt_transform=None, rotate_90=False, random_rotate=0, classname=None):
        # gt_dir == None --> train
        # gt_dir != None -->test
        self.transform = transform
        self.gt_transform = gt_transform
    
        self.resize_shape = [512, 512]
        if classname in ['fruit_jelly']:
            self.resizer = ResizeShortestEdgeToMultiple32(480)
        elif classname in ['sheet_metal']:
            self.resizer = ResizeShortestEdgeToMultiple32(288)
        # elif classname in ['can']:
        #     self.resizer = ResizeShortestEdgeToMultiple32(448)
        elif classname in ['vial','walnuts','can']:
            self.resizer = ResizeShortestEdgeToMultiple32(320)
        else:
            self.resizer = ResizeShortestEdgeToMultiple32(512)
        
        self.classname = classname
        self.fg = '../All_fg_mask/mvtec_ad_2/'+ classname
        self.data_info = self.get_data_info(data_dir)

        self.anomaly_source_paths = sorted(glob.glob(anomaly_source_path + "/*/*.jpg"))
        #self.anomaly_source_paths = sorted(glob.glob(anomaly_source_path + "/*.jpg"))



    def __len__(self):
        return len(self.data_info)

    def get_data_info(self, data_dir):
        data_info = list()

        for root, dirs, _ in os.walk(data_dir):
            for sub_dir in dirs:
                img_names = os.listdir(os.path.join(root, sub_dir))
                img_names = list(filter(lambda x: x.endswith('.png'), img_names))
                for img_name in img_names:
                    img_path = os.path.join(root, sub_dir, img_name)

                    mask_path = os.path.join(self.fg, img_name.replace('.png', '.png'))
                    forehead_mask = Image.open(mask_path).convert("L")  

                    data_info.append((img_path, 0, 0, sub_dir, forehead_mask))
        np.random.shuffle(data_info)

        return data_info

    def __getitem__(self, index):
        img_path, gt, ad_label, ad_type, forehead_mask = self.data_info[index]
        image = Image.open(img_path).convert("RGB")
        image_resized = self.resizer(image)
        resized_w, resized_h = image_resized.size
        
        anomaly_source_idx = torch.randint(0, len(self.anomaly_source_paths), (1,)).item()
        dtd_image = Image.open(self.anomaly_source_paths[anomaly_source_idx]).convert("RGB")
        
        dtd_w, dtd_h = dtd_image.size
        target_ratio = resized_w / resized_h
        
        if dtd_w / dtd_h > target_ratio:
            new_h = dtd_h
            new_w = int(dtd_h * target_ratio)
            left = (dtd_w - new_w) // 2
            dtd_image = dtd_image.crop((left, 0, left + new_w, new_h))
        else:
            new_w = dtd_w
            new_h = int(dtd_w / target_ratio)
            top = (dtd_h - new_h) // 2
            dtd_image = dtd_image.crop((0, top, new_w, top + new_h))
        
        dtd_image = dtd_image.resize((resized_w, resized_h), Image.BILINEAR)
        
        if forehead_mask is not None:
            if isinstance(forehead_mask, Image.Image):
                forehead_mask = np.array(forehead_mask)
            forehead_mask = cv2.resize(
                forehead_mask, 
                (resized_w, resized_h), 
                interpolation=cv2.INTER_NEAREST
            )
        
        image_np = np.array(image_resized)
        dtd_image_np = np.array(dtd_image)
        
        aug_image, aug_mask = perlin_noise(
            image_np, 
            dtd_image_np, 
            aug_prob=1.0, 
            mask=forehead_mask
        )
    
        if SAVE_SYNTHETIC:
            save_dir = f'./noise_image2/mvtec2/{self.classname}/'
            os.makedirs(save_dir, exist_ok=True)

            img_name = os.path.basename(img_path).replace('.png', '')
            aug_image_np = np.array(aug_image).astype(np.float32)
            aug_image_np = np.clip(aug_image_np * 255, 0, 255).astype(np.uint8)
            if aug_image_np.ndim == 3 and aug_image_np.shape[0] in [1, 3]:
                aug_image_np = np.transpose(aug_image_np, (1, 2, 0))
            aug_image_pil = Image.fromarray(aug_image_np)
            aug_image_path = os.path.join(save_dir, f'{img_name}_aug.png')
            aug_image_pil.save(aug_image_path)

            aug_mask_np = np.array(aug_mask).astype(np.float32)
            aug_mask_np = np.clip(aug_mask_np * 255, 0, 255).astype(np.uint8)
            if aug_mask_np.ndim == 3 and aug_mask_np.shape[0] == 1:
                aug_mask_np = aug_mask_np.squeeze(0)
            if aug_mask_np.ndim == 3 and aug_mask_np.shape[-1] == 1:
                aug_mask_np = aug_mask_np.squeeze(-1)
            aug_mask_pil = Image.fromarray(aug_mask_np)
            aug_mask_path = os.path.join(save_dir, f'{img_name}_aug_mask.png')
            aug_mask_pil.save(aug_mask_path)

        if self.transform is not None:
            image = self.transform(image)
        if self.transform is not None:
            aug_image = self.transform(aug_image)
        if self.gt_transform is not None:
            aug_mask = self.gt_transform(aug_mask)

        return image, aug_image, aug_mask
    



    