import json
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



def get_data_transforms(size, isize, mean_train=None, std_train=None):
    mean_train = [0.485, 0.456, 0.406] if mean_train is None else mean_train
    std_train = [0.229, 0.224, 0.225] if std_train is None else std_train

    transform = transforms.Compose([

        transforms.ToTensor(),
        transforms.Normalize(mean=mean_train, std=std_train)])
    gt_train_transform = transforms.Compose([
        transforms.ToTensor()])

    data_transforms = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        # transforms.CenterCrop(isize),
        transforms.Normalize(mean=mean_train,
                             std=std_train)])
    gt_transforms = transforms.Compose([
        transforms.Resize((size, size)),
        # transforms.CenterCrop(isize),
        transforms.ToTensor()])
    return transform, gt_train_transform, data_transforms, gt_transforms






class RealIADDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root,
        category,
        transform,
        gt_transform,
        phase,
        mask=False,
        anomaly_source_path=None,
        dataset_name=None,      # 新增：与 MVTecAD 一致的 dataset_name
        classname=None          # 新增：与 MVTecAD 一致的 classname（不传则用category）
    ):
        self.img_path = os.path.join(root, 'realiad_1024', category)
        self.transform = transform
        self.gt_transform = gt_transform
        self.category = category
        self.phase = phase
        self.resize_shape = [256, 256]
        self.mask = mask

        # 异常源
        self.anomaly_source_paths = sorted(glob.glob(anomaly_source_path + "/*/*.jpg")) if anomaly_source_path else []

        # 兼容：classname 不传则使用 category；dataset_name 用于拼 All_fg_mask 路径
        self.dataset_name = dataset_name
        self.classname = classname if classname is not None else category

        # 和 MVTecAD 一致：从 All_fg_mask 取前景掩码
        # 仅当 mask=True 且 dataset_name 提供时启用
        self.fg = None
        if self.mask and self.dataset_name is not None:
            self.fg = f"../All_fg_mask/{self.dataset_name}/fg_mask/{self.classname}"

        # 读取 JSON 索引
        json_path = os.path.join(root, 'realiad_jsons', 'realiad_jsons', category + '.json')
        with open(json_path) as file:
            class_json = file.read()
        class_json = json.loads(class_json)

        self.img_paths, self.gt_paths, self.labels, self.types = [], [], [], []
        data_set = class_json[phase]
        for sample in data_set:
            self.img_paths.append(os.path.join(root, 'realiad_1024', category, sample['image_path']))
            label = sample['anomaly_class'] != 'OK'
            if label:
                self.gt_paths.append(os.path.join(root, 'realiad_1024', category, sample['mask_path']))
            else:
                self.gt_paths.append(None)
            self.labels.append(label)
            self.types.append(sample['anomaly_class'])

        self.img_paths = np.array(self.img_paths)
        self.gt_paths = np.array(self.gt_paths)
        self.labels = np.array(self.labels)
        self.types = np.array(self.types)
        self.cls_idx = 0

    def __len__(self):
        return len(self.img_paths)

    def _load_fg_mask_from_all(self, img_path):
        # 当启用 mask 且提供了 All_fg_mask 路径时，从指定目录加载同名 .png 掩码
        if not (self.mask and self.fg is not None):
            return None

        base = os.path.splitext(os.path.basename(img_path))[0] + ".png"
        mask_path = os.path.join(self.fg, base)
        if not os.path.exists(mask_path):
            # 找不到就返回 None，后续 perlin_noise 会忽略
            return None

        m = Image.open(mask_path).convert("L")
        # 掩码建议用 NEAREST 避免插值导致的灰度混叠
        m = m.resize(self.resize_shape, Image.NEAREST)
        return m

    def __getitem__(self, idx):
        img_path, gt, label, img_type = self.img_paths[idx], self.gt_paths[idx], self.labels[idx], self.types[idx]
        img = Image.open(img_path).convert('RGB')
        img = img.resize(self.resize_shape, Image.BILINEAR)

        # 从 All_fg_mask 读取前景掩码（与 MVTecAD 一致）
        forehead_mask = self._load_fg_mask_from_all(img_path)

        if self.phase == 'train':
            # 随机选择异常源图像
            if len(self.anomaly_source_paths) == 0:
                raise RuntimeError("anomaly_source_path 为空或未提供可用图像。")

            anomaly_idx = torch.randint(0, len(self.anomaly_source_paths), (1,)).item()
            noise_img = Image.open(self.anomaly_source_paths[anomaly_idx]).convert('RGB')
            noise_img = noise_img.resize(self.resize_shape, Image.BILINEAR)

            # 与 MVTecAD 相同传参：使用从 All_fg_mask 读到的 mask
            aug_img, aug_mask = perlin_noise(
                img,
                noise_img,
                aug_prob=1.0,
                mask=forehead_mask,
            )

            if self.transform is not None:
                img = self.transform(img)
            if self.transform is not None:
                aug_img = self.transform(aug_img)
            if self.gt_transform is not None:
                aug_mask = self.gt_transform(aug_mask)

            return img, aug_img, aug_mask

        else:
            label = self.labels[idx]
            if label == 0:
                # 与原实现保持一致（你的 transform/gt_transform 里应保证尺寸对齐）
                gt = torch.zeros([1, 256, 256])
            else:
                gt = Image.open(self.gt_paths[idx]).convert('L')
                gt = gt.resize(self.resize_shape, Image.NEAREST)
                if self.gt_transform is not None:
                    gt = self.gt_transform(gt)

            if self.transform is not None:
                img = self.transform(img)

            assert img.shape[1:] == gt.shape[1:], "图像与掩码尺寸不匹配！"
            return img, gt, label, img_path





class MVTecADNoiseDataset(Dataset):   # for train with anomaly images(add noise)
    def __init__(self, data_dir, anomaly_source_path=None, transform=None, gt_transform=None, rotate_90=False, random_rotate=0, mask=False, classname=None, dataset_name=None):
        # gt_dir == None --> train
        # gt_dir != None -->test
        self.transform = transform
        self.gt_transform = gt_transform
    
        self.resize_shape = [256, 256]
        
        self.mask = mask
        self.dataset_name = dataset_name
        self.classname = classname
        self.fg = '../All_fg_mask/'+dataset_name+'/fg_mask/'+ classname
        self.data_info = self.get_data_info(data_dir)

        self.anomaly_source_paths = sorted(glob.glob(anomaly_source_path + "/*/*.jpg"))

    def __len__(self):
        return len(self.data_info)

    def get_data_info(self, data_dir):
        data_info = list()

        for root, dirs, _ in os.walk(data_dir):
            for sub_dir in dirs:
                img_names = os.listdir(os.path.join(root, sub_dir))
                img_names = list(filter(lambda x: x.endswith(('.png', '.jpg', '.JPG', '.jpeg', '.JPEG')), img_names))
                for img_name in img_names:
                    img_path = os.path.join(root, sub_dir, img_name)

                    if self.mask is False:
                        forehead_mask = None
                    else:
                        mask_path = os.path.join(self.fg, img_name.replace('.png', '.png'))
                        forehead_mask = Image.open(mask_path).convert("L")  # 
                        forehead_mask = forehead_mask.resize(self.resize_shape, Image.BILINEAR)

                    data_info.append((img_path, 0, 0, sub_dir, forehead_mask))
        np.random.shuffle(data_info)

        return data_info

    def __getitem__(self, index):
        img_path, gt, ad_label, ad_type, forehead_mask = self.data_info[index]
        image = Image.open(img_path).convert("RGB")
        image = image.resize(self.resize_shape, Image.BILINEAR)

        anomaly_source_idx = torch.randint(0, len(self.anomaly_source_paths), (1,)).item()
        dtd_image = Image.open(self.anomaly_source_paths[anomaly_source_idx]).convert("RGB")
        dtd_image = dtd_image.resize(self.resize_shape, Image.BILINEAR)
        noise_image = dtd_image
        

        
        aug_image, aug_mask = perlin_noise(
            image, 
            noise_image, 
            aug_prob=1.0, 
            mask=forehead_mask
        )
    
        if SAVE_SYNTHETIC:
            save_dir = f'./noise_image/mvtec/{self.classname}/'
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

class OCTDataset(Dataset):
    def __init__(self, root, transform, phase, anomaly_source_path=None, gt_transform=None):
        # 初始化基础路径
        if phase == 'train':
            self.img_path = os.path.join(root, 'train')
        else:
            self.img_path = os.path.join(root, 'test')
        
        # 核心参数
        self.transform = transform
        self.gt_transform = gt_transform
        self.phase = phase
        self.resize_shape = [256, 256]  # 与 MVTec 保持一致
        
        # 训练阶段需要的异常源数据（柏林噪声用）
        if phase == 'train':
            if anomaly_source_path is None:
                raise ValueError("训练阶段必须提供 anomaly_source_path 参数")
            self.anomaly_source_paths = sorted(glob.glob(os.path.join(anomaly_source_path, "*/*.jpg")))
            if len(self.anomaly_source_paths) == 0:
                raise ValueError(f"在 {anomaly_source_path} 下未找到任何异常源图片")
        
        # 加载数据集
        self.img_paths, self.labels = self.load_dataset()  # good : 0, anomaly : 1

    def load_dataset(self):
        """加载数据集路径和标签，保持原有逻辑"""
        img_tot_paths = []
        tot_labels = []

        defect_types = os.listdir(self.img_path)
        for defect_type in defect_types:
            if defect_type == 'NORMAL':
                img_paths = glob.glob(os.path.join(self.img_path, defect_type) + "/*")
                img_tot_paths.extend(img_paths)
                tot_labels.extend([0] * len(img_paths))
            else:
                # 训练阶段只加载正常样本，测试阶段加载所有样本
                if self.phase == 'train':
                    continue
                img_paths = glob.glob(os.path.join(self.img_path, defect_type) + "/*")
                img_tot_paths.extend(img_paths)
                tot_labels.extend([1] * len(img_paths))

        return img_tot_paths, tot_labels

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path, label = self.img_paths[idx], self.labels[idx]
        
        # 读取并预处理原始图片
        image = Image.open(img_path).convert('RGB')
        image = image.resize(self.resize_shape, Image.BILINEAR)
        
        # 训练阶段：添加柏林噪声，返回 image, aug_image, aug_mask
        if self.phase == 'train':
            # 随机选择一个异常源图片
            anomaly_source_idx = torch.randint(0, len(self.anomaly_source_paths), (1,)).item()
            noise_image = Image.open(self.anomaly_source_paths[anomaly_source_idx]).convert("RGB")
            noise_image = noise_image.resize(self.resize_shape, Image.BILINEAR)

            # 添加柏林噪声，不使用前景掩码（mask=None）
            aug_image, aug_mask = perlin_noise(image, noise_image, aug_prob=1.0, mask=None)

            aug_image = np.clip(aug_image, 0, 1)  # 防止值溢出
            aug_image = Image.fromarray((aug_image * 255).astype(np.uint8))
            # 应用transform
            if self.transform is not None:
                image = self.transform(image)
            if self.transform is not None:
                aug_image = self.transform(aug_image)
            return image, aug_image, aug_mask
        
        # 测试阶段：保持原有逻辑，返回 image, label, img_path
        else:
            if self.transform is not None:
                image = self.transform(image)
            return image, label, img_path