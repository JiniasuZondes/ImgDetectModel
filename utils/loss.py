import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# tính iou 2 box, áp cả generated iou
def bbox_iou(box1, box2, x1y1x2y2=True, GIoU=False, eps=1e-7):
    if not x1y1x2y2:
        b1_x1, b1_x2 = box1[..., 0] - box1[..., 2] / 2, box1[..., 0] + box1[..., 2] / 2
        b1_y1, b1_y2 = box1[..., 1] - box1[..., 3] / 2, box1[..., 1] + box1[..., 3] / 2
        b2_x1, b2_x2 = box2[..., 0] - box2[..., 2] / 2, box2[..., 0] + box2[..., 2] / 2
        b2_y1, b2_y2 = box2[..., 1] - box2[..., 3] / 2, box2[..., 1] + box2[..., 3] / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[..., 0], box1[..., 1], box1[..., 2], box1[..., 3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[..., 0], box2[..., 1], box2[..., 2], box2[..., 3]

    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)

    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    if GIoU:
        cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
        ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
        c_area = cw * ch + eps
        return iou - (c_area - union) / c_area
    return iou

class YOLOXLoss(nn.Module): 
    def __init__(self, num_classes=5):
        super().__init__()
        self.num_classes = num_classes
        self.strides = [8, 16, 32]
        self.bcewithlog_loss = nn.BCEWithLogitsLoss(reduction="none")
        self.center_radius = 2.5 

    # sủa tọa độ ảo về kích thước gốc
    def make_grid(self, h, w, dtype, device):
        yv, xv = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                                torch.arange(w, device=device, dtype=dtype), indexing='ij')
        return torch.stack((xv, yv), 2).view(-1, 2)

    def decode_boxes(self, preds, image_size):
        device, dtype = preds.device, preds.dtype
        grids, strides = [], []
        for stride in self.strides:
            h, w = image_size // stride, image_size // stride
            grid = self.make_grid(h, w, dtype, device)
            grids.append(grid)
            strides.append(torch.full((h * w, 1), stride, dtype=dtype, device=device))
        
        grids = torch.cat(grids, dim=0)
        strides = torch.cat(strides, dim=0)
        xy = (preds[..., :2] + grids.unsqueeze(0)) * strides.unsqueeze(0)
        wh = torch.exp(torch.clamp(preds[..., 2:4], min=-10.0, max=10.0)) * strides.unsqueeze(0)
        decoded_boxes = torch.cat((xy, wh), dim=-1)

        return decoded_boxes, grids, strides

    def get_in_boxes_info(self, gt_bboxes, expanded_strides, x_shifts, y_shifts, total_num_anchors, num_gt):
        gt_bboxes_per_image = gt_bboxes.unsqueeze(1).repeat(1, total_num_anchors, 1)
        x_centers_per_image = ((x_shifts + 0.5) * expanded_strides).unsqueeze(0).repeat(num_gt, 1)
        y_centers_per_image = ((y_shifts + 0.5) * expanded_strides).unsqueeze(0).repeat(num_gt, 1)

        b_l = x_centers_per_image - (gt_bboxes_per_image[:, :, 0] - gt_bboxes_per_image[:, :, 2] / 2)
        b_r = (gt_bboxes_per_image[:, :, 0] + gt_bboxes_per_image[:, :, 2] / 2) - x_centers_per_image
        b_t = y_centers_per_image - (gt_bboxes_per_image[:, :, 1] - gt_bboxes_per_image[:, :, 3] / 2)
        b_b = (gt_bboxes_per_image[:, :, 1] + gt_bboxes_per_image[:, :, 3] / 2) - y_centers_per_image
        bbox_deltas = torch.stack([b_l, b_t, b_r, b_b], 2)
        is_in_boxes = bbox_deltas.min(dim=-1).values > 0.0
        
        center_radius = self.center_radius
        c_l = x_centers_per_image - (gt_bboxes_per_image[:, :, 0] - center_radius * expanded_strides)
        c_r = (gt_bboxes_per_image[:, :, 0] + center_radius * expanded_strides) - x_centers_per_image
        c_t = y_centers_per_image - (gt_bboxes_per_image[:, :, 1] - center_radius * expanded_strides)
        c_b = (gt_bboxes_per_image[:, :, 1] + center_radius * expanded_strides) - y_centers_per_image
        center_deltas = torch.stack([c_l, c_t, c_r, c_b], 2)
        is_in_centers = center_deltas.min(dim=-1).values > 0.0

        is_in_boxes_all = is_in_boxes | is_in_centers
        is_in_boxes_and_center = is_in_boxes & is_in_centers
        return is_in_boxes_all, is_in_boxes_and_center

    def forward(self, predictions, targets_merged, image_size=416):
        device = predictions.device
        B, N_anchors, _ = predictions.shape
        
        preds_reg = predictions[..., :4]
        preds_obj = predictions[..., 4]
        preds_cls = predictions[..., 5:]

        pred_boxes, grids, strides_tensor = self.decode_boxes(preds_reg, image_size)
        x_shifts, y_shifts = grids[:, 0], grids[:, 1]
        expanded_strides = strides_tensor.squeeze(1)

        cls_targets, reg_targets, obj_targets, fg_masks = [], [], [], []
        num_fg = 0.0

        for b in range(B):
            batch_mask = targets_merged[:, 0] == b
            gt_boxes = targets_merged[batch_mask, 2:6] * image_size 
            gt_classes = targets_merged[batch_mask, 1].long()
            num_gt = gt_boxes.shape[0]

            if num_gt == 0:
                cls_targets.append(torch.zeros((0, self.num_classes), device=device))
                reg_targets.append(torch.zeros((0, 4), device=device))
                obj_targets.append(torch.zeros((N_anchors, 1), device=device))
                fg_masks.append(torch.zeros(N_anchors, dtype=torch.bool, device=device))
                continue

            with torch.no_grad():
                fg_mask, is_in_boxes_and_center = self.get_in_boxes_info(gt_boxes, expanded_strides, x_shifts, y_shifts, N_anchors, num_gt)
                valid_mask = fg_mask.sum(0) > 0 
                
                p_boxes_valid = pred_boxes[b, valid_mask]
                p_cls_valid = preds_cls[b, valid_mask]
                p_obj_valid = preds_obj[b, valid_mask]

                pair_wise_ious = bbox_iou(gt_boxes.unsqueeze(1), p_boxes_valid.unsqueeze(0), x1y1x2y2=False)
                pair_wise_ious_loss = -torch.log(pair_wise_ious + 1e-8)

                p_cls_valid = p_cls_valid.float().unsqueeze(0).repeat(num_gt, 1, 1).sigmoid_()
                p_obj_valid = p_obj_valid.float().unsqueeze(0).repeat(num_gt, 1).sigmoid_()
                
                gt_cls_per_image = F.one_hot(gt_classes, self.num_classes).float().unsqueeze(1).repeat(1, p_cls_valid.shape[1], 1)
                
                pair_wise_cls_loss = F.binary_cross_entropy(p_cls_valid * p_obj_valid.unsqueeze(-1), gt_cls_per_image, reduction="none").sum(-1)

                cost_matrix = pair_wise_cls_loss + 3.0 * pair_wise_ious_loss + 100000.0 * (~is_in_boxes_and_center[:, valid_mask])

                # áp dynamic k để chọn anchor
                matching_matrix = torch.zeros_like(cost_matrix)
                topk_ious, _ = torch.topk(pair_wise_ious, min(10, pair_wise_ious.shape[1]), dim=1)
                dynamic_ks = torch.clamp(topk_ious.sum(1).int(), min=1)
                
                for gt_idx in range(num_gt):
                    _, pos_idx = torch.topk(cost_matrix[gt_idx], k=dynamic_ks[gt_idx].item(), largest=False)
                    matching_matrix[gt_idx][pos_idx] = 1.0

                anchor_matching_gt = matching_matrix.sum(0)
                if (anchor_matching_gt > 1).sum() > 0:  # nếu 2 vật đè nhau
                    _, cost_argmin = torch.min(cost_matrix[:, anchor_matching_gt > 1], dim=0)
                    matching_matrix[:, anchor_matching_gt > 1] *= 0.0
                    matching_matrix[cost_argmin, anchor_matching_gt > 1] = 1.0

                fg_mask_inboxes = matching_matrix.sum(0) > 0.0
                valid_mask[valid_mask.clone()] = fg_mask_inboxes

                matched_gt_inds = matching_matrix[:, fg_mask_inboxes].argmax(0)
                gt_matched_classes = gt_classes[matched_gt_inds]
                gt_matched_boxes = gt_boxes[matched_gt_inds]

                cls_target = F.one_hot(gt_matched_classes, self.num_classes).float() * pair_wise_ious[matched_gt_inds, fg_mask_inboxes].unsqueeze(-1)
                obj_target = fg_mask_inboxes.unsqueeze(-1).float()
                
                cls_targets.append(cls_target)
                reg_targets.append(gt_matched_boxes)
                obj_targets.append(obj_target.to(device))
                fg_masks.append(valid_mask)
                num_fg += valid_mask.sum().item()

        cls_targets = torch.cat(cls_targets, 0)
        reg_targets = torch.cat(reg_targets, 0)
        
        obj_targets_full = torch.zeros((B * N_anchors, 1), device=device)
        for b in range(B):
            obj_targets_full[b * N_anchors : (b + 1) * N_anchors][fg_masks[b]] = 1.0

        fg_masks = torch.cat(fg_masks, 0)
        
        preds_reg = preds_reg.view(-1, 4)
        preds_obj = preds_obj.view(-1, 1)
        preds_cls = preds_cls.view(-1, self.num_classes)
        pred_boxes = pred_boxes.view(-1, 4)

        num_fg = max(num_fg, 1)
        loss_obj = (self.bcewithlog_loss(preds_obj, obj_targets_full)).sum() / num_fg
        
        if num_fg > 1:
            loss_cls = (self.bcewithlog_loss(preds_cls[fg_masks], cls_targets)).sum() / num_fg
            iou_loss = 1.0 - bbox_iou(pred_boxes[fg_masks], reg_targets, x1y1x2y2=False, GIoU=True)
            loss_box = iou_loss.sum() / num_fg
        else:
            loss_cls = torch.tensor(0.0, device=device)
            loss_box = torch.tensor(0.0, device=device)

        return loss_obj + loss_cls + 5.0 * loss_box