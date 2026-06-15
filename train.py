import torch
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader
import argparse
import os
import copy

from models.yolo import YOLOMultiScale
from utils.data import Data, yolo_collate_fn
from utils.loss import YOLOXLoss

# ema lưu trọng số trung bình khi thay đổi 
class ModelEMA:
    def __init__(self, model, decay=0.9999, updates=0):
        self.ema = copy.deepcopy(model.module if hasattr(model, 'module') else model).eval()
        self.updates = updates
        self.decay = lambda x: decay * (1 - math.exp(-x / 2000))
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model):
        self.updates += 1
        d = self.decay(self.updates)
        msd = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v *= d
                v += (1 - d) * msd[k].detach()
import math

def train_fn(train_loader, model, optimizer, loss_fn, scaler, ema, device):
    model.train()
    loop = tqdm(train_loader, leave=True)
    mean_loss = []

    for batch_idx, (imgs, targets) in enumerate(loop):
        imgs = imgs.to(device)
        targets = targets.to(device)

        # áp amp ép ma trận về float16
        with torch.amp.autocast('cuda'):
            out = model(imgs)
            
        # loss vẫn tính float32
        loss = loss_fn(out.float(), targets, image_size=416)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        
        #  clip grad tránh nổ 
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        
        scaler.step(optimizer)
        scaler.update()
        
        ema.update(model)

        mean_loss.append(loss.item())
        loop.set_postfix(loss=loss.item())

    return sum(mean_loss) / len(mean_loss)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_data', type=str, required=True)
    parser.add_argument('--val_data', type=str, required=True)
    parser.add_argument('--image_dir', type=str, required=True)
    parser.add_argument('--val_image_dir', type=str, required=True)
    parser.add_argument('--checkpoint_dir', type=str, default='./models/')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3) 
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training on: {device}")
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    model = YOLOMultiScale(num_classes=5).to(device)
    ema = ModelEMA(model)
    loss_fn = YOLOXLoss(num_classes=5).to(device)
    
    # dùng adamW tránh overfit
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)

    def lr_lambda(epoch):
        warmup = 3
        if epoch < warmup: return (epoch + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / (args.epochs - warmup)))
            
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler('cuda') 

    train_dataset = Data(json_file=args.train_data, image_dir=args.image_dir, image_size=416, is_train=True)
    train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True, collate_fn=yolo_collate_fn)

    best_loss = float('inf')

    for epoch in range(args.epochs):
        print(f"\n--- Epoch {epoch+1}/{args.epochs} ---")
        
        avg_loss = train_fn(train_loader, model, optimizer, loss_fn, scaler, ema, device)
        scheduler.step()

        if avg_loss < best_loss:
            best_loss = avg_loss
            checkpoint_path = os.path.join(args.checkpoint_dir, "best.pth")
            torch.save(ema.ema.state_dict(), checkpoint_path)
            print(f"lưu trọng số EMA tốt nhất (Loss: {best_loss:.4f})")

if __name__ == "__main__":
    main()