import torch
import json
import os
import cv2
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class Data(Dataset):
    def __init__(self, json_file, image_dir, imageSize=416, is_train=True):
        self.image_dir = image_dir
        self.imageSize = imageSize
        self.is_train = is_train

        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.classes = data['classes']
        self.class_to_id = {cls: i for i, cls in enumerate(self.classes)}
        self.images = data['images']
        
        self.ann_dict = {img['id']: [] for img in self.images}
        for ann in data.get('annotations', []):
            self.ann_dict[ann['image_id']].append(ann)

        # tiền xử lí
        if self.is_train:
            self.transform = A.Compose([
                A.LongestMaxSize(max_size=self.imageSize),
                A.PadIfNeeded(min_height=self.imageSize, min_width=self.imageSize, border_mode=cv2.BORDER_CONSTANT, fill=(114, 114, 114)),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.7),
                A.Affine(scale=(0.8, 1.2), translate_percent=(-0.1, 0.1), rotate=(-15, 15), border_mode=cv2.BORDER_CONSTANT, fill=(114, 114, 114), p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.2))
        else:
            self.transform = A.Compose([
                A.LongestMaxSize(max_size=self.imageSize),
                A.PadIfNeeded(min_height=self.imageSize, min_width=self.imageSize, border_mode=cv2.BORDER_CONSTANT, fill=(114, 114, 114)),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_info = self.images[index]
        img_path = os.path.join(self.image_dir, img_info['file_name'].split('/')[-1])
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        orig_w, orig_h = img_info['width'], img_info['height']
        
        bboxes = []
        labels = []
        for box in self.ann_dict[img_info['id']]:
            class_id = self.class_to_id[box['class']]
            xmin, ymin, xmax, ymax = box['bbox']
            
            xmin, ymin = max(0, xmin), max(0, ymin)
            xmax, ymax = min(orig_w, xmax), min(orig_h, ymax)
            
            if xmax <= xmin or ymax <= ymin: continue
            
            # chuyển về dạng yolo
            x_c = ((xmin + xmax) / 2) / orig_w
            y_c = ((ymin + ymax) / 2) / orig_h
            w = (xmax - xmin) / orig_w
            h = (ymax - ymin) / orig_h
            
            bboxes.append([x_c, y_c, w, h])
            labels.append(class_id)

        try:
            transformed = self.transform(image=image, bboxes=bboxes, class_labels=labels)
            image_t = transformed['image']
            bboxes_t = transformed['bboxes']
            labels_t = transformed['class_labels']
        except Exception:
            image_t = A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(image=cv2.resize(image, (self.imageSize, self.imageSize)))['image']
            image_t = ToTensorV2()(image=image_t)['image']
            bboxes_t, labels_t = [], []

        if len(bboxes_t) > 0:
            targets = torch.tensor([[lbl] + list(bbox) for lbl, bbox in zip(labels_t, bboxes_t)], dtype=torch.float32)
        else:
            targets = torch.zeros((0, 5), dtype=torch.float32)

        return image_t, targets

# gom ảnh thành lô
def yolo_collate_fn(batch):
    imgs, targets = list(zip(*batch))
    imgs = torch.stack(imgs)
    targets_with_batch_idx = []
    for i, target in enumerate(targets):
        if target.shape[0] > 0:
            batch_idx = torch.full((target.shape[0], 1), i, dtype=torch.float32)
            targets_with_batch_idx.append(torch.cat((batch_idx, target), dim=1))
    
    if len(targets_with_batch_idx) > 0:
        targets_merged = torch.cat(targets_with_batch_idx, dim=0)
    else:
        targets_merged = torch.zeros((0, 6), dtype=torch.float32)
        
    return imgs, targets_merged