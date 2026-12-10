import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    """Robust pixel-level regression loss."""
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x.float() - y.float()
        return torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))


class SAMLoss(nn.Module):
    """Spectral angle mapper loss for hyperspectral reconstruction."""
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        pred = pred.float()
        target = target.float()
        dot = torch.sum(pred * target, dim=1)
        pred_norm = torch.linalg.vector_norm(pred, dim=1)
        target_norm = torch.linalg.vector_norm(target, dim=1)
        cos = dot / torch.clamp(pred_norm * target_norm, min=self.eps)
        cos = torch.clamp(cos, -1.0 + 1e-6, 1.0 - 1e-6)
        return torch.mean(torch.acos(cos))


class SemLDASRLoss(nn.Module):
    """
    Two-stage SemLDASR label4 loss.

    Stage1: semantic classification loss.
    Stage2: velocity matching + SR reconstruction + SAM spectral loss.
    """
    def __init__(
            self,
            lambda_v=0.1, #chikusei lambda_v=1.0;
            lambda_sr=1.0,
            lambda_sam=0.10, #chikusei lambda_sam=0.1;
            ignore_label=-1,
            **_
    ):
        super().__init__()
        self.lambda_v = lambda_v
        self.lambda_sr = lambda_sr
        self.lambda_sam = lambda_sam

        self.charbonnier = CharbonnierLoss()
        self.sam = SAMLoss()
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_label)

    def forward_stage1(self, outputs, targets):
        y_pred = outputs["y_pred"]
        label_hr = targets["label_hr"]

        if label_hr is None:
            raise ValueError("Stage1 requires label_hr for semantic pretraining.")

        label_hr = label_hr.long()
        if (label_hr != -1).any():
            loss_cls = self.ce_loss(y_pred, label_hr)
        else:
            loss_cls = y_pred.float().mean() * 0.0

        stats = {
            "loss_cls": loss_cls.item(),
            "total_loss": loss_cls.item()
        }
        return loss_cls, stats

    def forward_stage2(self, outputs, targets):
        v_pred = outputs["v_pred"]
        v_target = outputs["v_target"]
        loss_v = F.mse_loss(v_pred.float(), v_target.float())

        hr_pred = outputs["hr_pred"]
        hr_gt = targets["hr"]
        loss_sr = self.charbonnier(hr_pred, hr_gt)
        loss_sam = self.sam(hr_pred, hr_gt)

        total_loss = (
            self.lambda_v * loss_v
            + self.lambda_sr * loss_sr
            + self.lambda_sam * loss_sam
        )

        stats = {
            "loss_velocity": loss_v.item(),
            "loss_sr": loss_sr.item(),
            "loss_sam": loss_sam.item(),
            "total_loss": total_loss.item()
        }
        return total_loss, stats

    def forward(self, outputs, targets, stage):
        if stage == "stage1":
            return self.forward_stage1(outputs, targets)
        if stage == "stage2":
            return self.forward_stage2(outputs, targets)
        raise ValueError(f"stage must be 'stage1' or 'stage2', got: {stage}")
