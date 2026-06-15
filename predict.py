import torch
import os
import json
import argparse
from tqdm import tqdm
from PIL import Image
import cv2
import numpy as np
import torchvision 
import urllib.request
import albumentations as A
from albumentations.pytorch import ToTensorV2
from models.yolo import YOLOMultiScale

# tải weight từ github nếu không có sẵn
def download_weights(url, save_path):
    if not os.path.exists(save_path):
        print(f"Không có file trọng số, đang tự động tải weights từ GitHub về ...")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        try:
            opener = urllib.request.build_opener()
            opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
            urllib.request.install_opener(opener)
            
            urllib.request.urlretrieve(url, save_path)
            print("Tải file trọng số thành công!")
        except Exception as e:
            print(f"Lỗi tải weights: {e}")
            exit(1)
    else:
        print(f"Đã tìm thấy file trọng số sẵn có tại: {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--val_data', type=str, default='./public/annotations/val.json')
    parser.add_argument('--image_dir', type=str, default='./public/val/images')
    parser.add_argument('--output', type=str, default='val_predictions.json')
    parser.add_argument('--weights', type=str, default='./models/best.pth')
    
    parser.add_argument('--conf_thresh', type=float, default=0.001) 
    parser.add_argument('--nms_thresh', type=float, default=0.55)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang chạy suy luận trên thiết bị: {device}")

    github_weight_url = "https://raw.githubusercontent.com/JiniasuZondes/ImgDetectModel/main/models/best.pth"
    download_weights(github_weight_url, args.weights)

    try:
        with open(args.val_data, 'r', encoding='utf-8') as f:
            val_info = json.load(f)
        classes = val_info.get('classes', ["person", "car", "dog", "cat", "chair"])
        img_dict = {img['file_name'].split('/')[-1]: (img['id'], img['width'], img['height']) for img in val_info.get('images', [])}
    except FileNotFoundError:
        classes = ["person", "car", "dog", "cat", "chair"]
        img_dict = {}

    model = YOLOMultiScale(num_classes=5).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.eval()

    image_size = 416
    strides = [8, 16, 32]
    
    grids, strides_tensor = [], []
    for stride in strides:
        h, w = image_size // stride, image_size // stride
        yv, xv = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
        grid = torch.stack((xv, yv), 2).view(-1, 2)
        grids.append(grid)
        strides_tensor.append(torch.full((h * w, 1), stride, device=device))
    grids = torch.cat(grids, dim=0).unsqueeze(0)
    strides_tensor = torch.cat(strides_tensor, dim=0).unsqueeze(0)

    # đồng bộ với tiền xử lý dữ liệu 
    transform = A.Compose([
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=cv2.BORDER_CONSTANT, fill=(114, 114, 114)),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    results_dict = {}
    image_files = [f for f in os.listdir(args.image_dir) if f.endswith(('.jpg', '.png'))]

    with torch.no_grad():
        for img_name in tqdm(image_files):
            img_path = os.path.join(args.image_dir, img_name)
            
            image_bgr = cv2.imread(img_path)
            if image_bgr is None: continue
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            
            orig_h, orig_w = image_rgb.shape[:2]
            img_id = img_dict.get(img_name, (img_name, orig_w, orig_h))[0]
            results_dict[img_id] = []
            
            ratio = image_size / max(orig_w, orig_h)
            new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
            pad_w = (image_size - new_w) / 2.0  
            pad_h = (image_size - new_h) / 2.0  
            
            tensor = transform(image=image_rgb)['image'].unsqueeze(0).to(device)
            out = model(tensor) 
            
            preds_reg = out[..., :4]
            preds_obj = out[..., 4]
            preds_cls = out[..., 5:]

            xy = (preds_reg[..., :2] + grids) * strides_tensor
            wh = torch.exp(torch.clamp(preds_reg[..., 2:4], min=-10.0, max=10.0)) * strides_tensor
            
            x1y1 = xy - wh / 2
            x2y2 = xy + wh / 2
            boxes = torch.cat((x1y1, x2y2), dim=-1).squeeze(0) 

            scores = torch.sigmoid(preds_obj.squeeze(0)).unsqueeze(1) * torch.sigmoid(preds_cls.squeeze(0)) 
            max_scores, class_ids = torch.max(scores, dim=1)
            
            mask = max_scores > args.conf_thresh
            boxes = boxes[mask]
            max_scores = max_scores[mask]
            class_ids = class_ids[mask]

            if len(boxes) == 0:
                continue

            # ánh xạ ngược tọa độ hình học chính xác giải quyết cái viền xám
            boxes[:, 0] = (boxes[:, 0] - pad_w) / ratio
            boxes[:, 2] = (boxes[:, 2] - pad_w) / ratio
            boxes[:, 1] = (boxes[:, 1] - pad_h) / ratio
            boxes[:, 3] = (boxes[:, 3] - pad_h) / ratio

            boxes[:, 0].clamp_(0, orig_w)
            boxes[:, 2].clamp_(0, orig_w)
            boxes[:, 1].clamp_(0, orig_h)
            boxes[:, 3].clamp_(0, orig_h)

            max_coordinate = boxes.max()
            offsets = class_ids.to(boxes.dtype) * (max_coordinate + 1000)
            boxes_for_nms = boxes + offsets[:, None]
            
            keep = torchvision.ops.nms(boxes_for_nms, max_scores, args.nms_thresh)

            final_boxes = boxes[keep]
            final_scores = max_scores[keep]
            final_class_ids = class_ids[keep]

            for b, s, c in zip(final_boxes, final_scores, final_class_ids):
                x1, y1, x2, y2 = b.tolist()
                
                x1 = max(0.0, float(x1))
                y1 = max(0.0, float(y1))
                x2 = min(float(orig_w), float(x2))
                y2 = min(float(orig_h), float(y2))

                if x2 <= x1 or y2 <= y1:
                    continue  

                results_dict[img_id].append({
                    "class": classes[c.item()],
                    "confidence": float(s.item()),
                    "bbox": [x1, y1, x2, y2]
                })

    results = [{"image_id": k, "boxes": v} for k, v in results_dict.items()]

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
        
    print(f"Xong. Kết quả dự đoán đã được kết xuất tại file: {args.output}")

if __name__ == '__main__':
    main()