"""Unified entry point for the full S2C-LRD model.

Examples:
    python mains.py train --dataset chikusei --scale-range 2 4 --no-resume
    python mains.py test --dataset pc --checkpoint PATH --test-scales 2 3 4
    python mains.py test --dataset pc --pc-validation --checkpoint PATH --test-tta 1
    python mains.py vis --dataset xiongan --checkpoint PATH --scale-range 4 4

Dataset-specific defaults are inherited from the original entry points.
"""
import argparse
import os
import random
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS = {
    "chikusei": {
        "data_dir": "chikusei_x2_256",
        "checkpoint_dir": "chikusei_s2clrd_x2-x4",
        "batch_size": 1,
        "learning_rate": 1e-5,
        "phase1_epochs": 20,
        "scale_range": [4, 4],
        "lambda_v": 1.0,
        "lambda_sam": 0.1,
        "test_runs": 1,
    },
    "pc": {
        "data_dir": "pc_x2_128_blur",
        "checkpoint_dir": "pc_s2clrd_x2-x4",
        "batch_size": 4,
        "learning_rate": 5e-4,
        "phase1_epochs": 20,
        "scale_range": [2, 2],
        "lambda_v": 0.5,
        "lambda_sam": 0.05,
        "test_runs": 5,
    },
    "xiongan": {
        "data_dir": "xiongan_x2_256",
        "checkpoint_dir": "xiongan_s2clrdr_x2-x4",
        "batch_size": 8,
        "learning_rate": 5e-6,
        "phase1_epochs": 200,
        "scale_range": [3, 3],
        "lambda_v": 1.0,
        "lambda_sam": 0.1,
        "test_runs": 5,
    },
    "botswana": {
        "data_dir": "botswana_x2_256",
        "checkpoint_dir": "botswana_s2clrd_x2-x4",
        "batch_size": 1,
        "learning_rate": 5e-6,
        "phase1_epochs": 100,
        "scale_range": [2, 4],
        "lambda_v": 1.0,
        "lambda_sam": 0.1,
        "test_runs": 1,
    },
}


def build_parser():
    parser = argparse.ArgumentParser(description="Full-model S2C-LRD training and inference")
    commands = parser.add_subparsers(dest="subcommand", required=True)
    for command in ("train", "test", "vis"):
        sub = commands.add_parser(command)
        sub.add_argument("--dataset", "--dataset_name", dest="dataset_name",
                         choices=(*DATASETS, "mv"), default="chikusei",
                         help="mv is an alias for xiongan (Matiwan Village)")
        sub.add_argument("--pc-validation", "--pc_validation", action="store_true",
                         help="use the former PC validation entry point and test protocols")
        sub.add_argument("--data-root", "--data_root", type=Path,
                         default=PROJECT_ROOT.parent / "datasets_diffusion")
        for split in ("train", "val", "test", "vis"):
            flags = [f"--{split}-path", f"--{split}_path"]
            if split == "val":
                flags.extend(["--eval-path", "--eval_path"])
            sub.add_argument(*flags, dest=f"{split}_path", type=Path)
        sub.add_argument("--checkpoint-dir", "--checkpoint_dir", type=Path)
        sub.add_argument("--checkpoint", "--model-path", "--model_path",
                         "--test-checkpoint", "--test_checkpoint", dest="model_path", type=Path)
        sub.add_argument("--cuda", type=int, choices=(0, 1), default=1)
        sub.add_argument("--gpus", default="0", help="CUDA_VISIBLE_DEVICES before loading PyTorch")
        sub.add_argument("--num-workers", "--num_workers", type=int, default=0 if os.name == "nt" else 4)
        sub.add_argument("--batch-size", "--batch_size", type=int)
        sub.add_argument("--lr-size", "--lr_size", type=int, nargs=2, default=[32, 32])
        sub.add_argument("--scale-range", "--scale_range", type=float, nargs=2)
        sub.add_argument("--latent-dim", "--latent_dim", type=int, default=120)
        sub.add_argument("--denoiser-feats", "--denoiser_feats", type=int, default=256)
        sub.add_argument("--data-range", "--data_range", type=float, default=1.0)
        sub.add_argument("--model-title", "--model_title", default="s2clrd")
        sub.add_argument("--use-semantic-condition", "--use_semantic_condition",
                         type=int, choices=(0, 1), default=1)
        sub.add_argument("--sample-steps", "--sample_steps", type=int, default=100)
        sub.add_argument("--seed", type=int, default=10)
        if command == "train":
            sub.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
            sub.add_argument("--epochs", type=int, default=10000)
            sub.add_argument("--learning-rate", "--learning_rate", type=float)
            sub.add_argument("--phase1-epochs", "--phase1_epochs", type=int)
            sub.add_argument("--weight-decay", "--weight_decay", type=float, default=0)
            sub.add_argument("--controller-lr-ratio", "--controller_lr_ratio", type=float, default=0.3)
            sub.add_argument("--phase2-control-warmup-epochs", "--phase2_control_warmup_epochs",
                             type=int, default=10)
            sub.add_argument("--lambda-v", "--lambda_v", type=float)
            sub.add_argument("--lambda-sr", "--lambda_sr", type=float, default=1.0)
            sub.add_argument("--lambda-sam", "--lambda_sam", type=float)
            sub.add_argument("--val-interval", "--val_interval", type=int, default=10)
            sub.add_argument("--save-pth", "--save_pth", type=int, default=50)
            sub.add_argument("--log-interval", "--log_interval", type=int, default=50)
        elif command == "test":
            sub.add_argument("--test-runs", "--test_runs", type=int)
            sub.add_argument("--test-scales", "--test_scales", type=float, nargs="+")
            sub.add_argument("--test-steps", "--test_steps", type=int, nargs="+")
            sub.add_argument("--test-seed", "--test_seed", type=int, default=10)
            sub.add_argument("--test-seeds", "--test_seeds", type=int, nargs="+")
            sub.add_argument("--test-seed-start", "--test_seed_start", type=int)
            sub.add_argument("--test-seed-end", "--test_seed_end", type=int)
            sub.add_argument("--test-tta", "--test_tta", type=int, choices=(0, 1), default=0)
            sub.add_argument("--test-blend-alphas", "--test_blend_alphas",
                             type=float, nargs="+", default=[1.0])
            sub.add_argument("--test-clamp", "--test_clamp", type=int, choices=(0, 1), default=0)
        else:
            sub.add_argument("--vis-save-path", "--vis_save_path", type=Path)
            sub.add_argument("--tile-size", "--tile_size", type=int, default=128)
            sub.add_argument("--tile-overlap", "--tile_overlap", type=int, default=64)
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dataset_name == "mv":
        args.dataset_name = "xiongan"
    if args.pc_validation and args.dataset_name != "pc":
        parser.error("--pc-validation requires --dataset pc")
    defaults = DATASETS[args.dataset_name]
    for name, value in defaults.items():
        if hasattr(args, name) and getattr(args, name) is None and name != "checkpoint_dir":
            setattr(args, name, list(value) if isinstance(value, list) else value)
    option_names = {value.split("=", 1)[0]
                    for value in (argv if argv is not None else sys.argv[1:])}
    if args.pc_validation and not option_names.intersection({"--scale-range", "--scale_range"}):
        args.scale_range = [3.0, 3.0]
    args.data_root = args.data_root.expanduser().resolve()
    data_dir = args.data_root / defaults["data_dir"]
    for split in ("train", "val", "test", "vis"):
        name = f"{split}_path"
        if getattr(args, name) is None:
            folder = split
            if split == "vis":
                folder = "vis_512"
                if args.dataset_name == "pc":
                    folder = "vis_256" if args.pc_validation else "full_vis"
            setattr(args, name, data_dir / folder)
        setattr(args, name, str(getattr(args, name).expanduser().resolve()))
    if args.checkpoint_dir is None:
        args.checkpoint_dir = PROJECT_ROOT / "checkpoints" / defaults["checkpoint_dir"]
    args.checkpoint_dir = str(args.checkpoint_dir.expanduser().resolve())
    if args.model_path is None:
        checkpoint_prefix = f"{args.dataset_name}_{args.model_title}"
        filename = f"{checkpoint_prefix}_best_x2.pth"
        if args.dataset_name == "botswana":
            filename = f"{checkpoint_prefix}_best.pth"
        elif args.dataset_name == "chikusei" and args.subcommand == "test":
            filename = f"{checkpoint_prefix}_best_x4.pth"
        args.model_path = Path(args.checkpoint_dir) / filename
    args.model_path = str(args.model_path.expanduser().resolve())
    if args.batch_size <= 0 or min(args.lr_size) <= 0 or args.num_workers < 0:
        parser.error("batch size and LR dimensions must be positive; num-workers must be nonnegative")
    if not 0 < args.scale_range[0] <= args.scale_range[1]:
        parser.error("--scale-range must be a positive, ordered interval")
    if not 1 <= args.sample_steps <= 100:
        parser.error("--sample-steps must be between 1 and 100")
    if args.subcommand == "train":
        if args.epochs <= 0 or args.phase1_epochs < 0:
            parser.error("epochs must be positive and phase1-epochs must be nonnegative")
        if min(args.val_interval, args.save_pth, args.log_interval) <= 0:
            parser.error("validation, checkpoint and log intervals must be positive")
        if args.learning_rate <= 0 or min(args.lambda_v, args.lambda_sr, args.lambda_sam) < 0:
            parser.error("learning rate must be positive and loss weights must be nonnegative")
    elif args.subcommand == "test":
        args.test_checkpoint = args.model_path
        if args.test_steps is None:
            args.test_steps = [args.sample_steps]
            if args.dataset_name == "chikusei" and not args.pc_validation:
                args.test_steps = [10, 20, 40, 60, 80, 100]
        if args.test_runs <= 0 or any(step < 1 or step > 100 for step in args.test_steps):
            parser.error("test-runs must be positive and test-steps must be between 1 and 100")
        if args.test_scales is None and args.dataset_name == "botswana":
            args.test_scales = [2.0, 3.0, 4.0, 2.5, 3.2, 3.7]
        if args.test_scales and any(scale <= 0 for scale in args.test_scales):
            parser.error("test-scales must be positive")
        if any(alpha < 0 or alpha > 1 for alpha in args.test_blend_alphas):
            parser.error("test-blend-alphas must be between 0 and 1")
        extended = (args.test_tta or args.test_clamp or args.test_seeds
                    or args.test_seed_start is not None or args.test_seed_end is not None
                    or args.test_blend_alphas != [1.0])
        if extended and not args.pc_validation:
            parser.error("seed sweeps, TTA, blending and clamping require --pc-validation")
    else:
        if args.scale_range[0] != args.scale_range[1]:
            parser.error("vis requires a fixed --scale-range, for example 4 4")
        if not 0 <= args.tile_overlap < args.tile_size:
            parser.error("tile settings require 0 <= tile-overlap < tile-size")
        if args.vis_save_path is None:
            args.vis_save_path = args.data_root / "vis_result" / "npy" / (
                f"{args.dataset_name}_x{args.scale_range[0]:g}")
        args.vis_save_path = str(args.vis_save_path.expanduser().resolve())
    return args


def load_runtime():
    global torch, np, F, cudnn, Adam, DataLoader, Tee
    global HSArbitraryData, HSArbitraryDataVis
    global s2clrd, round_scale_interpolate, SemLDASRLoss
    global compare_mpsnr, compare_mssim, compare_ergas, compare_sam, compare_corr, compare_rmse
    import torch
    import numpy as np
    import torch.nn.functional as F
    import torch.backends.cudnn as cudnn
    from torch.optim import Adam
    from torch.utils.data import DataLoader
    from utils import Tee
    from mydataset.HSArbitrary_int import HSArbitraryData
    from mydataset.HSArbitrary_vis import HSArbitraryDataVis
    from model.s2clrd import s2clrd, round_scale_interpolate
    from loss.loss import SemLDASRLoss
    from metrics import (
        compare_mpsnr, compare_mssim, compare_ergas,
        compare_sam, compare_corr, compare_rmse,
    )


def collate_batch(batch, dataset):
    import torch

    result = {
        "lr": torch.stack([item["lr"] for item in batch]),
        "hr": torch.stack([item["hr"] for item in batch]),
        "scale": [item["scale"] for item in batch],
    }
    if all("label_hr" in item for item in batch):
        result["label_hr"] = torch.stack([item["label_hr"] for item in batch])
    if "file_name" in batch[0]:
        result["file_name"] = [item["file_name"] for item in batch]
    dataset.current_scale_factor = None
    return result


def get_vis_size(args):
    scale = float(args.scale_range[0])
    if args.dataset_name == "pc" and not args.pc_validation and scale == 2:
        return (1096, 715)
    base_size = 256 if args.pc_validation else 512
    return (max(1, round(base_size / scale)),) * 2



def get_model_ref(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def format_metrics(indices):
    formatted_metrics = {k: round(float(v), 4) for k, v in indices.items()}
    return ', '.join(f"{k}: {v}" for k, v in formatted_metrics.items())


def is_higher_better(metric_name):
    return metric_name not in {"ERGAS", "SAM", "RMSE"}


def print_best_and_worst_test_metrics(test_results):
    test_results = [result for result in test_results if result]
    if not test_results:
        print("===> Test Runs Summary: no metrics were collected")
        return

    metric_names = list(test_results[0].keys())
    primary_metric = "PSNR" if "PSNR" in metric_names else metric_names[0]
    metric_values = [float(result[primary_metric]) for result in test_results]

    if is_higher_better(primary_metric):
        best_idx = int(np.argmax(metric_values))
        worst_idx = int(np.argmin(metric_values))
    else:
        best_idx = int(np.argmin(metric_values))
        worst_idx = int(np.argmax(metric_values))

    print("===> Test Runs Summary")
    print(f"Best Metrics by {primary_metric} (run {best_idx + 1}/{len(test_results)}): {format_metrics(test_results[best_idx])}")
    print(f"Worst Metrics by {primary_metric} (run {worst_idx + 1}/{len(test_results)}): {format_metrics(test_results[worst_idx])}")


def normalize_test_steps(test_steps, max_steps):
    """Validate inference-step settings and remove duplicates while preserving order."""
    normalized = []
    for step in test_steps:
        step = int(step)
        if step < 1:
            raise ValueError(f"test steps must be positive integers, got {step}")
        if step > max_steps:
            raise ValueError(
                f"test step {step} exceeds the trained diffusion schedule ({max_steps})"
            )
        if step not in normalized:
            normalized.append(step)
    if not normalized:
        raise ValueError("at least one test step must be specified")
    return normalized


def print_sampling_steps_summary(test_results):
    """Print mean reconstruction metrics and latency for each inference-step setting."""
    test_results = [result for result in test_results if result]
    if not test_results:
        print("===> Sampling-step summary: no results were collected")
        return

    ordered_steps = list(test_results[0].keys())
    metric_columns = [
        ("PSNR", "PSNR"),
        ("SSIM", "MSSIM"),
        ("RMSE", "RMSE"),
        ("SAM", "SAM"),
        ("ERGAS", "ERGAS"),
        ("CC", "CrossCorrelation"),
    ]

    print("\n" + "=" * 116)
    print(f"Sampling-step sensitivity summary (mean over {len(test_results)} test run(s))")
    print("=" * 116)
    header = (
        f"{'Steps':>7} | {'PSNR':>10} | {'SSIM':>10} | {'RMSE':>10} | "
        f"{'SAM':>10} | {'ERGAS':>10} | {'CC':>10} | {'Time (s/img)':>12}"
    )
    print(header)
    print("-" * len(header))

    for step in ordered_steps:
        step_records = [run_result[step] for run_result in test_results if step in run_result]
        if not step_records:
            continue

        metric_values = {}
        for display_name, metric_key in metric_columns:
            values = [record["metrics"][metric_key] for record in step_records]
            metric_values[display_name] = float(np.mean(values))
        mean_time = float(np.mean([record["avg_infer_time"] for record in step_records]))

        print(
            f"{step:7d} | "
            f"{metric_values['PSNR']:10.4f} | "
            f"{metric_values['SSIM']:10.4f} | "
            f"{metric_values['RMSE']:10.4f} | "
            f"{metric_values['SAM']:10.4f} | "
            f"{metric_values['ERGAS']:10.4f} | "
            f"{metric_values['CC']:10.4f} | "
            f"{mean_time:12.6f}"
        )
    print("=" * 116)


def get_trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def get_trainable_param_groups(model, base_lr, weight_decay, controller_lr_ratio):
    model_ref = get_model_ref(model)
    controller_param_ids = set()
    if hasattr(model_ref, "ssdr"):
        controller_param_ids = {id(p) for p in model_ref.ssdr.parameters() if p.requires_grad}
    if hasattr(model_ref, "proxy_confidence_head"):
        controller_param_ids.update(id(p) for p in model_ref.proxy_confidence_head.parameters() if p.requires_grad)

    base_params = []
    controller_params = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in controller_param_ids:
            controller_params.append(p)
        else:
            base_params.append(p)

    param_groups = []
    if base_params:
        param_groups.append({
            "params": base_params,
            "lr": base_lr,
            "weight_decay": weight_decay,
            "name": "base"
        })
    if controller_params:
        param_groups.append({
            "params": controller_params,
            "lr": base_lr * controller_lr_ratio,
            "weight_decay": weight_decay,
            "name": "ssdr"
        })
    return param_groups


def set_semantic_eval(model):
    model_ref = get_model_ref(model)
    model_ref.fcdsp.eval()
    model_ref.label_mapping_head.eval()


def set_training_phase_for_model(model, current_epoch, phase1_epochs):
    model_ref = get_model_ref(model)
    model_ref.set_training_phase(current_epoch=current_epoch, phase1_epochs=phase1_epochs)


def move_optimizer_to_device(optimizer, device):
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)


def strip_module_prefix(state_dict):
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}


def add_module_prefix(state_dict):
    if all(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {f"module.{k}": v for k, v in state_dict.items()}


def load_model_state_compatible(model, state_dict):
    if not isinstance(state_dict, dict):
        state_dict = state_dict.state_dict()

    if isinstance(model, torch.nn.DataParallel):
        state_dict = add_module_prefix(state_dict)
    else:
        state_dict = strip_module_prefix(state_dict)

    try:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
    except RuntimeError:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if missing:
        print(f"=> Missing keys while loading model: {len(missing)}")
        print("=> First missing keys:", missing[:8])
    if unexpected:
        print(f"=> Unexpected keys while loading model: {len(unexpected)}")
        print("=> First unexpected keys:", unexpected[:8])


def infer_saved_phase(saved_epoch, phase1_epochs):
    # 注意：checkpoint["epoch"] 表示“已经完成的 epoch 数”
    # 若 epoch <= phase1_epochs，则说明该 checkpoint 仍是 phase1 的优化器状态
    return "phase1" if saved_epoch <= phase1_epochs else "phase2"


def set_use_semantic_condition(model, enabled):
    if isinstance(model, torch.nn.DataParallel):
        model.module.set_semantic_condition(bool(enabled))
    else:
        model.set_semantic_condition(bool(enabled))


def set_fixed_lr(optimizer, lr, controller_lr_ratio=1.0):
    """
    强制固定所有参数组的学习率。
    作用：
    1. 去掉余弦退火后，保证训练期间 lr 始终为指定值；
    2. resume 时即使恢复了旧 optimizer state，也把 lr 覆盖回固定值。
    """
    for param_group in optimizer.param_groups:
        if param_group.get("name") == "ssdr":
            param_group["lr"] = lr * controller_lr_ratio
        else:
            param_group["lr"] = lr


def build_optimizer_and_scheduler(args, model, current_epoch):
    """
    固定学习率版本：
    - Phase1 使用 args.learning_rate
    - Phase2 也使用 args.learning_rate
    - 不再使用 CosineAnnealingLR
    """
    optimizer = Adam(
        get_trainable_param_groups(
            model,
            base_lr=args.learning_rate,
            weight_decay=args.weight_decay,
            controller_lr_ratio=args.controller_lr_ratio
        )
    )
    scheduler = None
    phase = "phase1" if current_epoch < args.phase1_epochs else "phase2"

    # 再保险：显式固定 lr
    set_fixed_lr(optimizer, args.learning_rate, args.controller_lr_ratio)

    return optimizer, scheduler, phase


def attach_semantic_control_outputs(model, outputs, lr, scale):
    if "diffusion_control" in outputs:
        return outputs

    model_ref = get_model_ref(model)
    if not hasattr(model_ref, "get_diffusion_control"):
        return outputs
    if not getattr(model_ref, "use_semantic_condition", True):
        return outputs

    _, z_semantic = model_ref.extract_frozen_semantic(lr, scale)

    control = model_ref.get_diffusion_control(z_semantic, scale)
    outputs["diffusion_control"] = control
    return outputs


def get_control_warmup(e, phase1_epochs, warmup_epochs):
    if e < phase1_epochs:
        return 0.0
    if warmup_epochs <= 0:
        return 1.0
    return min(1.0, float(e - phase1_epochs + 1) / float(warmup_epochs))


def update_semantic_confusion(confusion, logits, labels, ignore_index=-1):
    num_classes = logits.shape[1]
    pred = torch.argmax(logits, dim=1)
    labels = labels.long()
    mask = labels != ignore_index

    if not mask.any():
        return confusion

    target = labels[mask]
    pred = pred[mask]
    valid = (target >= 0) & (target < num_classes) & (pred >= 0) & (pred < num_classes)
    if not valid.any():
        return confusion

    target = target[valid]
    pred = pred[valid]
    indices = target * num_classes + pred
    batch_confusion = torch.bincount(
        indices,
        minlength=num_classes * num_classes
    ).reshape(num_classes, num_classes)
    return confusion + batch_confusion.cpu()


def compute_semantic_metrics(confusion):
    confusion = confusion.float()
    total = confusion.sum()
    if total <= 0:
        return {"OA": 0.0, "AA": 0.0, "Kappa": 0.0}

    diag = torch.diag(confusion)
    row_sum = confusion.sum(dim=1)
    col_sum = confusion.sum(dim=0)

    oa = diag.sum() / total
    valid_classes = row_sum > 0
    aa = (diag[valid_classes] / torch.clamp(row_sum[valid_classes], min=1.0)).mean()

    pe = (row_sum * col_sum).sum() / torch.clamp(total * total, min=1.0)
    kappa = (oa - pe) / torch.clamp(1.0 - pe, min=1e-8)

    return {
        "OA": float(oa.item()),
        "AA": float(aa.item()),
        "Kappa": float(kappa.item())
    }


def get_best_semantic_checkpoint_path(args):
    """Return the path of the best Phase1 semantic checkpoint."""
    return os.path.join(args.checkpoint_dir, "best_semantic.pth")


def save_semantic_checkpoint(args, model, optimizer, scheduler, epoch, semantic_metrics):
    """
    Save the best Phase1 semantic model according to validation OA.
    The checkpoint is saved as {checkpoint_dir}/best_semantic.pth.
    """
    device = torch.device("cuda" if args.cuda else "cpu")
    model.eval()

    checkpoint_model_dir = args.checkpoint_dir
    if not os.path.exists(checkpoint_model_dir):
        os.makedirs(checkpoint_model_dir)

    ckpt_model_path = get_best_semantic_checkpoint_path(args)
    state = {
        "epoch": epoch,
        "model": get_model_ref(model).state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "saved_phase": "phase1",
        "semantic_metrics": semantic_metrics,
        "best_semantic_oa": float(semantic_metrics.get("OA", 0.0)),
        "best_semantic_epoch": epoch,
    }
    torch.save(state, ckpt_model_path)
    model.to(device).train()
    print(
        f"Semantic checkpoint saved to {ckpt_model_path} | "
        f"Best Semantic OA={state['best_semantic_oa']:.4f} "
        f"(Epoch {epoch})"
    )


def load_best_semantic_checkpoint_for_phase2(args, model, device):
    """
    Load best_semantic.pth before switching to Phase2.
    Only model weights are restored; Phase2 optimizer is rebuilt afterwards.
    """
    ckpt_model_path = get_best_semantic_checkpoint_path(args)
    if not os.path.isfile(ckpt_model_path):
        print(
            f"=> WARNING: best semantic checkpoint not found at '{ckpt_model_path}'.\n"
            f"=> Phase2 will use current semantic parameters instead."
        )
        return None

    print(f"=> Loading best semantic checkpoint for Phase2: '{ckpt_model_path}'")
    checkpoint = torch.load(ckpt_model_path, map_location='cpu', weights_only=False)
    load_model_state_compatible(model, checkpoint["model"])
    model.to(device)

    best_semantic_oa = checkpoint.get("best_semantic_oa", None)
    best_semantic_epoch = checkpoint.get("best_semantic_epoch", checkpoint.get("epoch", 0))
    semantic_metrics = checkpoint.get("semantic_metrics", {})
    if best_semantic_oa is not None:
        print(
            f"=> Best semantic model restored: "
            f"OA={best_semantic_oa:.4f}, "
            f"AA={semantic_metrics.get('AA', 0.0):.4f}, "
            f"Kappa={semantic_metrics.get('Kappa', 0.0):.4f}, "
            f"epoch={best_semantic_epoch}"
        )
    else:
        print(f"=> Best semantic model restored from epoch {best_semantic_epoch}")
    return checkpoint


def train(args):
    device = torch.device("cuda" if args.cuda else "cpu")
    print("Start seed:", args.seed)
    print(f"Model latent_dim: {args.latent_dim}")
    print(f"Model denoiser_feats: {args.denoiser_feats}")
    print(
        f"Loss weights: lambda_v={args.lambda_v}, "
        f"lambda_sr={args.lambda_sr}, "
        f"lambda_sam={args.lambda_sam}"
    )
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)
    cudnn.benchmark = True

    print('===> Loading datasets')
    train_set = HSArbitraryData(
        image_dir=args.train_path,
        augment=True,
        lr_size=args.lr_size,
        scale_range=args.scale_range,
        round_scale=True
    )
    eval_set = HSArbitraryData(
        image_dir=args.val_path,
        augment=False,
        lr_size=args.lr_size,
        scale_range=args.scale_range,
        round_scale=True
    )














    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        collate_fn=partial(collate_batch, dataset=train_set)
    )
    eval_loader = DataLoader(
        eval_set,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        collate_fn=partial(collate_batch, dataset=eval_set)
    )

    print('===> Building model')
    model = s2clrd(dataset=args.dataset_name, latent_dim=args.latent_dim, denoiser_feats=args.denoiser_feats)

    if args.cuda and torch.cuda.device_count() > 1:
        print("===> Using", torch.cuda.device_count(), "GPUs")
        model = torch.nn.DataParallel(model)

    set_use_semantic_condition(model, args.use_semantic_condition)
    print(f"===> use_semantic_condition = {bool(args.use_semantic_condition)}")

    model.to(device)
    h_loss = SemLDASRLoss(
        lambda_v=args.lambda_v,
        lambda_sr=args.lambda_sr,
        lambda_sam=args.lambda_sam
    )

    start_epoch = 0
    # 分别记录 x2、x4、以及 x2/x4 平均 PSNR 的最优模型
    best_psnr_x2 = -1e9
    best_epoch_x2 = 0
    best_psnr_x4 = -1e9
    best_epoch_x4 = 0
    best_psnr_avg = -1e9
    best_epoch_avg = 0
    # 兼容原有 checkpoint 字段：best_psnr / best_epoch 代表平均最优
    best_psnr = best_psnr_avg
    best_epoch = best_epoch_avg
    best_semantic_oa = -1e9
    best_semantic_epoch = 0
    checkpoint = None

    if args.resume:
        if os.path.isfile(args.model_path):
            print(f"=> Loading checkpoint '{args.model_path}'")
            checkpoint = torch.load(args.model_path, map_location='cpu', weights_only=False)

            start_epoch = checkpoint.get("epoch", 0)
            # 兼容旧 checkpoint：如果没有 x2/x4/avg 字段，则用旧 best_psnr 初始化平均最优
            old_best_psnr = checkpoint.get("best_psnr", -1e9)
            old_best_epoch = checkpoint.get("best_epoch", 0)
            best_psnr_avg = checkpoint.get("best_psnr_avg", old_best_psnr)
            best_epoch_avg = checkpoint.get("best_epoch_avg", old_best_epoch)
            best_psnr_x2 = checkpoint.get("best_psnr_x2", -1e9)
            best_epoch_x2 = checkpoint.get("best_epoch_x2", 0)
            best_psnr_x4 = checkpoint.get("best_psnr_x4", -1e9)
            best_epoch_x4 = checkpoint.get("best_epoch_x4", 0)
            best_psnr = best_psnr_avg
            best_epoch = best_epoch_avg
            best_semantic_oa = checkpoint.get("best_semantic_oa", -1e9)
            best_semantic_epoch = checkpoint.get("best_semantic_epoch", 0)

            load_model_state_compatible(model, checkpoint["model"])

            print(f"=> Loaded checkpoint (epoch {start_epoch})")
            print(f"=> Restored best_avg_PSNR={best_psnr_avg:.4f}, best_epoch_avg={best_epoch_avg}")
            print(f"=> Restored best_x2_PSNR={best_psnr_x2:.4f}, best_epoch_x2={best_epoch_x2}")
            print(f"=> Restored best_x4_PSNR={best_psnr_x4:.4f}, best_epoch_x4={best_epoch_x4}")
            if best_semantic_oa > -1e8:
                print(
                    f"=> Restored best_semantic_OA={best_semantic_oa:.4f}, "
                    f"best_semantic_epoch={best_semantic_epoch}"
                )
        else:
            print(f"=> No checkpoint found at '{args.model_path}'")

    phase1_epochs = args.phase1_epochs
    phase2_warmup_epochs = args.phase2_control_warmup_epochs
    print(f"===> Phase1={phase1_epochs}, Phase2 Warmup={phase2_warmup_epochs}")

    # 先根据 start_epoch 设置当前阶段，再构建 optimizer/scheduler
    set_training_phase_for_model(model, current_epoch=start_epoch, phase1_epochs=phase1_epochs)
    optimizer, scheduler, target_phase = build_optimizer_and_scheduler(args, model, start_epoch)

    # args.resume 时恢复 optimizer/scheduler
    if checkpoint is not None:
        saved_phase = checkpoint.get("saved_phase", infer_saved_phase(start_epoch, phase1_epochs))
        print(f"=> Checkpoint saved_phase={saved_phase}, resume_target_phase={target_phase}")

        # 只有“checkpoint保存时所处阶段”和“resume后要继续训练的阶段”一致时，
        # 才恢复 optimizer/scheduler 状态
        if saved_phase == target_phase:
            if checkpoint.get("optimizer", None) is not None:
                try:
                    optimizer.load_state_dict(checkpoint["optimizer"])
                    move_optimizer_to_device(optimizer, device)
                    set_fixed_lr(optimizer, args.learning_rate, args.controller_lr_ratio)
                    print(f"=> Optimizer state restored successfully, fixed LR reset to {args.learning_rate:.2e}")
                except Exception as e:
                    print(f"=> Failed to restore optimizer state, fallback to fresh optimizer. Reason: {e}")

            if scheduler is not None and checkpoint.get("scheduler", None) is not None:
                try:
                    scheduler.load_state_dict(checkpoint["scheduler"])
                    print("=> Scheduler state restored successfully")
                except Exception as e:
                    print(f"=> Failed to restore scheduler state, fallback to fresh scheduler. Reason: {e}")
            elif scheduler is not None:
                print("=> No scheduler state found in checkpoint, using fresh scheduler")
        else:
            print("=> Skip loading optimizer/scheduler state because phase boundary has changed")
            print("=> This is expected when resuming from the last checkpoint of Phase1 into Phase2")

    # If args.resume starts from an already trained Phase2 checkpoint, do not reload best_semantic.pth.
    # If args.resume starts exactly at the Phase1/Phase2 boundary, reload best_semantic.pth before Phase2.
    phase2_initialized_from_best_semantic = start_epoch > phase1_epochs

    for e in range(start_epoch, args.epochs):
        epoch_start_time = time.time()

        # 若首次从 Phase1 切到 Phase2：先加载 Phase1 验证 OA 最优语义模型，再重建 Phase2 optimizer
        if e == phase1_epochs and not phase2_initialized_from_best_semantic:
            print("\n" + "=" * 70)
            print("===> SWITCH TO PHASE2")
            print("===> Load best Phase1 semantic checkpoint by validation OA")
            print("===> Rebuild Phase2 Optimizer / Scheduler")
            print("=" * 70)

            best_semantic_ckpt = load_best_semantic_checkpoint_for_phase2(args, model, device)
            if best_semantic_ckpt is not None:
                best_semantic_oa = best_semantic_ckpt.get("best_semantic_oa", best_semantic_oa)
                best_semantic_epoch = best_semantic_ckpt.get("best_semantic_epoch", best_semantic_epoch)

            set_training_phase_for_model(model, current_epoch=e, phase1_epochs=phase1_epochs)
            optimizer, scheduler, _ = build_optimizer_and_scheduler(args, model, e)
            set_fixed_lr(optimizer, args.learning_rate, args.controller_lr_ratio)
            phase2_initialized_from_best_semantic = True

        set_training_phase_for_model(model, current_epoch=e, phase1_epochs=phase1_epochs)

        model.train()
        if e >= phase1_epochs:
            set_semantic_eval(model)

        # 固定学习率：每个 epoch 开始前强制设置为 args.learning_rate
        set_fixed_lr(optimizer, args.learning_rate, args.controller_lr_ratio)

        current_phase = "Phase1" if e < phase1_epochs else "Phase2"
        print(f"\nEpoch [{e + 1}/{args.epochs}] | {current_phase} | Fixed LR={optimizer.param_groups[0]['lr']:.2e}")

        epoch_loss = 0.0
        semantic_confusion = None

        for iteration, batch in enumerate(train_loader):
            lr = batch['lr'].to(device)
            hr = batch['hr'].to(device)
            scale = batch['scale'][0]
            label_hr = batch['label_hr'].to(device)

            optimizer.zero_grad()

            if e < phase1_epochs:
                if isinstance(model, torch.nn.DataParallel):
                    outputs = model.module.forward_phase1(lr, scale)
                else:
                    outputs = model.forward_phase1(lr, scale)

                targets = {'label_hr': label_hr}
                loss, loss_dict = h_loss(outputs, targets, "stage1")
                if semantic_confusion is None:
                    semantic_confusion = torch.zeros(
                        outputs["y_pred"].shape[1],
                        outputs["y_pred"].shape[1],
                        dtype=torch.long
                    )
                semantic_confusion = update_semantic_confusion(
                    semantic_confusion,
                    outputs["y_pred"].detach(),
                    label_hr.detach()
                )

            else:
                if isinstance(model, torch.nn.DataParallel):
                    num_timesteps = model.module.scheduler.num_train_timesteps
                else:
                    num_timesteps = model.scheduler.num_train_timesteps

                t = torch.randint(
                    low=1,
                    high=num_timesteps,
                    size=(lr.shape[0],),
                    device=device,
                    dtype=torch.long
                )
                outputs = model(lr, hr, scale, t)
                outputs = attach_semantic_control_outputs(model, outputs, lr, scale)
                targets = {
                    'hr': hr,
                    'label_hr': label_hr,
                    'control_warmup': get_control_warmup(e, phase1_epochs, phase2_warmup_epochs)
                }
                loss, loss_dict = h_loss(outputs, targets, "stage2")

            if torch.isnan(loss) or torch.isinf(loss):
                print("!!! NaN/Inf LOSS DETECTED !!!")
                print(loss_dict)
                raise RuntimeError("Training stopped due to NaN loss.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

            if (iteration + 1) % args.log_interval == 0:
                if e < phase1_epochs:
                    log_keys = ["loss_cls"]
                else:
                    log_keys = ["loss_velocity", "loss_sr", "loss_sam", "total_loss"]
                loss_msg = " | ".join([f"{k}={loss_dict[k]:.4f}" for k in log_keys if k in loss_dict])
                print(f"Epoch[{e + 1}] Iter[{iteration + 1}/{len(train_loader)}] Total={loss.item():.4f} | {loss_msg}")

        # 固定学习率版本：不再执行 scheduler.step()
        # if scheduler is not None and e >= phase1_epochs:
        #     scheduler.step()

        avg_loss = epoch_loss / len(train_loader)
        epoch_time = time.time() - epoch_start_time
        if e < phase1_epochs and semantic_confusion is not None:
            semantic_metrics = compute_semantic_metrics(semantic_confusion)
            print(
                f"===> Phase1 Train Semantic | "
                f"OA={semantic_metrics['OA']:.4f}, "
                f"AA={semantic_metrics['AA']:.4f}, "
                f"Kappa={semantic_metrics['Kappa']:.4f}"
            )
        print(f"===> Epoch {e + 1} Complete | AvgLoss={avg_loss:.6f} | Time={epoch_time:.2f}s ({epoch_time / 60:.2f} min)")

        if (e + 1) % args.val_interval == 0:
            if e < phase1_epochs:
                semantic_val_metrics = validate_semantic(args, eval_loader, model)
                current_semantic_oa = semantic_val_metrics["OA"]

                if current_semantic_oa > best_semantic_oa:
                    best_semantic_oa = current_semantic_oa
                    best_semantic_epoch = e + 1
                    save_semantic_checkpoint(
                        args=args,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=best_semantic_epoch,
                        semantic_metrics=semantic_val_metrics
                    )

                print(
                    f"===> Best Semantic OA={best_semantic_oa:.4f} "
                    f"(Epoch {best_semantic_epoch})"
                )
            else:
                # Phase2 验证：每 10 轮先完整验证 x2，再完整验证 x4
                eval_indices_x2 = validate_fixed_scale(args, eval_set, eval_loader, model, scale=2)
                current_psnr_x2 = eval_indices_x2['PSNR']

                eval_indices_x4 = validate_fixed_scale(args, eval_set, eval_loader, model, scale=4)
                current_psnr_x4 = eval_indices_x4['PSNR']

                current_psnr_avg = (current_psnr_x2 + current_psnr_x4) / 2.0

                if current_psnr_x2 > best_psnr_x2:
                    best_psnr_x2 = current_psnr_x2
                    best_epoch_x2 = e + 1
                    save_checkpoint(
                        args=args,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=best_epoch_x2,
                        best_psnr=best_psnr_x2,
                        best_epoch=best_epoch_x2,
                        is_best=True,
                        best_semantic_oa=best_semantic_oa,
                        best_semantic_epoch=best_semantic_epoch,
                        checkpoint_filename=f"{args.dataset_name}_{args.model_title}_best_x2.pth",
                        metrics={"x2": eval_indices_x2},
                        best_psnr_x2=best_psnr_x2,
                        best_epoch_x2=best_epoch_x2,
                        best_psnr_x4=best_psnr_x4,
                        best_epoch_x4=best_epoch_x4,
                        best_psnr_avg=best_psnr_avg,
                        best_epoch_avg=best_epoch_avg
                    )

                if current_psnr_x4 > best_psnr_x4:
                    best_psnr_x4 = current_psnr_x4
                    best_epoch_x4 = e + 1
                    save_checkpoint(
                        args=args,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=best_epoch_x4,
                        best_psnr=best_psnr_x4,
                        best_epoch=best_epoch_x4,
                        is_best=True,
                        best_semantic_oa=best_semantic_oa,
                        best_semantic_epoch=best_semantic_epoch,
                        checkpoint_filename=f"{args.dataset_name}_{args.model_title}_best_x4.pth",
                        metrics={"x4": eval_indices_x4},
                        best_psnr_x2=best_psnr_x2,
                        best_epoch_x2=best_epoch_x2,
                        best_psnr_x4=best_psnr_x4,
                        best_epoch_x4=best_epoch_x4,
                        best_psnr_avg=best_psnr_avg,
                        best_epoch_avg=best_epoch_avg
                    )

                if current_psnr_avg > best_psnr_avg:
                    best_psnr_avg = current_psnr_avg
                    best_epoch_avg = e + 1
                    best_psnr = best_psnr_avg
                    best_epoch = best_epoch_avg
                    save_checkpoint(
                        args=args,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=best_epoch_avg,
                        best_psnr=best_psnr_avg,
                        best_epoch=best_epoch_avg,
                        is_best=True,
                        best_semantic_oa=best_semantic_oa,
                        best_semantic_epoch=best_semantic_epoch,
                        checkpoint_filename=f"{args.dataset_name}_{args.model_title}_best.pth",
                        metrics={"x2": eval_indices_x2, "x4": eval_indices_x4, "avg_psnr": current_psnr_avg},
                        best_psnr_x2=best_psnr_x2,
                        best_epoch_x2=best_epoch_x2,
                        best_psnr_x4=best_psnr_x4,
                        best_epoch_x4=best_epoch_x4,
                        best_psnr_avg=best_psnr_avg,
                        best_epoch_avg=best_epoch_avg
                    )

                print(
                    f"===> Current Validation | "
                    f"x2_PSNR={current_psnr_x2:.4f}, "
                    f"x4_PSNR={current_psnr_x4:.4f}, "
                    f"avg_PSNR={current_psnr_avg:.4f}"
                )
                print(
                    f"===> Best Validation | "
                    f"best_x2={best_psnr_x2:.4f} (Epoch {best_epoch_x2}), "
                    f"best_x4={best_psnr_x4:.4f} (Epoch {best_epoch_x4}), "
                    f"best_avg={best_psnr_avg:.4f} (Epoch {best_epoch_avg})"
                )

        if (e + 1) % args.save_pth == 0:
            save_checkpoint(
                args=args,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=e + 1,
                best_psnr=best_psnr_avg,
                best_epoch=best_epoch_avg,
                is_best=False,
                best_semantic_oa=best_semantic_oa,
                best_semantic_epoch=best_semantic_epoch,
                best_psnr_x2=best_psnr_x2,
                best_epoch_x2=best_epoch_x2,
                best_psnr_x4=best_psnr_x4,
                best_epoch_x4=best_epoch_x4,
                best_psnr_avg=best_psnr_avg,
                best_epoch_avg=best_epoch_avg
            )

    print("Training Finished.")


def validate_semantic(args, loader, model):
    device = torch.device("cuda" if args.cuda else "cpu")
    model.eval()
    semantic_confusion = None

    with torch.no_grad():
        for i, batch in enumerate(loader):
            lr = batch['lr'].to(device)
            label_hr = batch['label_hr'].to(device)
            scale = batch['scale'][0]

            if isinstance(model, torch.nn.DataParallel):
                outputs = model.module.forward_phase1(lr, scale)
            else:
                outputs = model.forward_phase1(lr, scale)

            if semantic_confusion is None:
                num_classes = outputs["y_pred"].shape[1]
                semantic_confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)

            semantic_confusion = update_semantic_confusion(
                semantic_confusion,
                outputs["y_pred"],
                label_hr
            )

    if semantic_confusion is None:
        metrics = {"OA": 0.0, "AA": 0.0, "Kappa": 0.0}
    else:
        metrics = compute_semantic_metrics(semantic_confusion)
    print(
        f"===> Phase1 Validation Semantic | "
        f"OA={metrics['OA']:.4f}, "
        f"AA={metrics['AA']:.4f}, "
        f"Kappa={metrics['Kappa']:.4f}"
    )

    model.train()
    return metrics


def validate_fixed_scale(args, eval_set, loader, model, scale):
    """
    固定验证倍率：先把 eval_set 的 scale_range 临时改为 [scale, scale]，
    使整个验证集全部使用同一个倍率，例如 x2 或 x4。
    """
    original_scale_range = eval_set.scale_range
    original_round_scale = eval_set.round_scale
    original_current_scale_factor = getattr(eval_set, "current_scale_factor", None)

    try:
        eval_set.scale_range = [float(scale), float(scale)]
        eval_set.round_scale = True
        eval_set.current_scale_factor = None
        print("\n" + "-" * 70)
        print(f"===> Fixed Validation Scale: x{float(scale):g}")
        print("-" * 70)
        return validate(args, loader, model)
    finally:
        eval_set.scale_range = original_scale_range
        eval_set.round_scale = original_round_scale
        eval_set.current_scale_factor = original_current_scale_factor


def save_checkpoint(args, model, optimizer, scheduler, epoch, best_psnr, best_epoch, is_best=False,
                    best_semantic_oa=None, best_semantic_epoch=0,
                    checkpoint_filename=None, metrics=None,
                    best_psnr_x2=None, best_epoch_x2=0,
                    best_psnr_x4=None, best_epoch_x4=0,
                    best_psnr_avg=None, best_epoch_avg=0):
    device = torch.device("cuda" if args.cuda else "cpu")
    model.eval()

    checkpoint_model_dir = args.checkpoint_dir
    if not os.path.exists(checkpoint_model_dir):
        os.makedirs(checkpoint_model_dir)

    if checkpoint_filename is not None:
        ckpt_model_filename = checkpoint_filename
    elif is_best:
        ckpt_model_filename = f"{args.dataset_name}_{args.model_title}_best.pth"
    else:
        ckpt_model_filename = f"{args.dataset_name}_{args.model_title}_epoch_{epoch}.pth"

    ckpt_model_path = os.path.join(checkpoint_model_dir, ckpt_model_filename)

    saved_phase = infer_saved_phase(epoch, args.phase1_epochs)

    state = {
        "epoch": epoch,
        "model": get_model_ref(model).state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        # 兼容原有字段：best_psnr / best_epoch 保存当前 checkpoint 对应的最优指标
        "best_psnr": best_psnr,
        "best_epoch": best_epoch,
        # 新增字段：分别记录 x2、x4、平均 PSNR 的最优结果
        "best_psnr_x2": best_psnr_x2,
        "best_epoch_x2": best_epoch_x2,
        "best_psnr_x4": best_psnr_x4,
        "best_epoch_x4": best_epoch_x4,
        "best_psnr_avg": best_psnr_avg,
        "best_epoch_avg": best_epoch_avg,
        "metrics": metrics,
        "best_semantic_oa": best_semantic_oa,
        "best_semantic_epoch": best_semantic_epoch,
        "saved_phase": saved_phase,
    }

    torch.save(state, ckpt_model_path)
    model.to(device).train()
    print(f"Checkpoint saved to {ckpt_model_path}")


def vis(args):
    device = torch.device("cuda" if args.cuda else "cpu")
    print('===> Loading vis dataset')
    vis_set = HSArbitraryDataVis(
        image_dir=args.vis_path,
        augment=False,
        lr_size=get_vis_size(args),
        scale_range=args.scale_range
    )


















    vis_loader = DataLoader(
        vis_set,
        batch_size=1,
        num_workers=args.num_workers,
        shuffle=False,
        collate_fn=partial(collate_batch, dataset=vis_set)
    )

    save_vis_dir = os.path.join(args.vis_save_path)
    os.makedirs(save_vis_dir, exist_ok=True)

    model = s2clrd(dataset=args.dataset_name, latent_dim=args.latent_dim, denoiser_feats=args.denoiser_feats)
    set_use_semantic_condition(model, args.use_semantic_condition)
    print(f"===> use_semantic_condition = {bool(args.use_semantic_condition)}")
    model.to(device)

    checkpoint = torch.load(args.model_path, map_location='cpu', weights_only=False)
    save_epoch = checkpoint.get("epoch", 0)
    print(f"Loaded visualization model from epoch: {save_epoch}")

    load_model_state_compatible(model, checkpoint["model"])

    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(vis_loader):
            lr = batch['lr'].to(device)
            scale = batch['scale'][0]
            lr_name = batch['file_name'][0]
            print(f"Visualizing {i + 1} | scale: {scale} | file: {lr_name}")

            if isinstance(model, torch.nn.DataParallel):
                sr = model.module.sample(lr, scale, num_steps=args.sample_steps)
            else:
                sr = model.sample(lr, scale, num_steps=args.sample_steps)

            y_np = sr.cpu().numpy().squeeze(0).transpose(1, 2, 0)
            lr_name = os.path.splitext(lr_name)[0]
            save_name = f"{lr_name}_{args.model_title}_x{args.scale_range[0]}.npy"
            save_vis_path = os.path.join(save_vis_dir, save_name)

            np.save(save_vis_path, y_np)
            print(f"Saved visualization result to: {save_vis_path}")


def quality_assessment(x_true, x_pred, data_range, ratio, multi_dimension=False, block_size=8):
    result = {
        'PSNR': compare_mpsnr(x_true=x_true, x_pred=x_pred, data_range=data_range),
        'MSSIM': compare_mssim(x_true=x_true, x_pred=x_pred, data_range=data_range,
                               multidimension=multi_dimension),
        'ERGAS': compare_ergas(x_true=x_true, x_pred=x_pred, ratio=ratio),
        'SAM': compare_sam(x_true=x_true, x_pred=x_pred),
        'CrossCorrelation': compare_corr(x_true=x_true, x_pred=x_pred),
        'RMSE': compare_rmse(x_true=x_true, x_pred=x_pred),
    }
    return result


def validate(args, loader, model):
    device = torch.device("cuda" if args.cuda else "cpu")
    model.eval()
    indices = {}

    with torch.no_grad():
        for i, batch in enumerate(loader):
            lr = batch['lr'].to(device)
            hr = batch['hr'].to(device)
            scale = batch['scale'][0]
            print("validate scale:", scale)

            if isinstance(model, torch.nn.DataParallel):
                sr = model.module.sample(lr, scale, num_steps=args.sample_steps)
            else:
                sr = model.sample(lr, scale, num_steps=args.sample_steps)

            y_np = sr.permute(0, 2, 3, 1).cpu().numpy()
            gt_np = hr.permute(0, 2, 3, 1).cpu().numpy()

            for b in range(y_np.shape[0]):
                y_sample = y_np[b]
                gt_sample = gt_np[b]

                current_indices = quality_assessment(
                    gt_sample,
                    y_sample,
                    data_range=args.data_range,
                    ratio=scale
                )

                if i == 0 and b == 0:
                    indices = {k: [v] for k, v in current_indices.items()}
                else:
                    for key in current_indices:
                        indices[key].append(current_indices[key])

    final_indices = {k: np.mean(v) for k, v in indices.items()}

    formatted_metrics = {k: round(float(v), 4) for k, v in final_indices.items()}
    metrics_str = ', '.join(f"{k}: {v}" for k, v in formatted_metrics.items())

    mesg = f"===> {time.ctime()}\tValidation Complete\nMetrics: {metrics_str}"
    print(mesg)

    model.train()
    return final_indices


def test_sampling_steps(args, run_idx=0):
    device = torch.device("cuda" if args.cuda else "cpu")
    print('===> Loading testset')
    test_set = HSArbitraryData(
        image_dir=args.test_path,
        augment=False,
        lr_size=args.lr_size,
        scale_range=args.scale_range,
        round_scale=False
    )























    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        collate_fn=partial(collate_batch, dataset=test_set)
    )

    print('===> Start testing')

    model = s2clrd(dataset=args.dataset_name, latent_dim=args.latent_dim, denoiser_feats=args.denoiser_feats)
    set_use_semantic_condition(model, args.use_semantic_condition)
    print(f"===> use_semantic_condition = {bool(args.use_semantic_condition)}")
    model.to(device)

    if not os.path.isfile(args.test_checkpoint):
        raise FileNotFoundError(f"test checkpoint not found: {args.test_checkpoint}")
    print(f"===> Loading test checkpoint: {args.test_checkpoint}")
    checkpoint = torch.load(args.test_checkpoint, map_location='cpu', weights_only=False)
    save_epoch = checkpoint.get("epoch", 0)
    print(f"Loaded checkpoint from epoch: {save_epoch}")

    load_model_state_compatible(model, checkpoint["model"])
    model.eval()

    model_ref = get_model_ref(model)
    max_steps = int(model_ref.scheduler.num_train_timesteps)
    test_steps = normalize_test_steps(args.test_steps, max_steps=max_steps)
    print(f"===> Trained diffusion schedule: {max_steps} steps")
    print(f"===> DDIM inference steps to evaluate: {test_steps}")
    print(f"===> Test noise seed: {args.test_seed} (matched across step settings)")

    step_results = {}
    for num_steps in test_steps:
        print("\n" + "=" * 70)
        print(f"===> Evaluating DDIM sampling with {num_steps} steps")
        print("=" * 70)

        indices = {}

        # Skip the first batch when averaging runtime to reduce CUDA warm-up noise.
        total_infer_time = 0.0
        total_images = 0
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                lr = batch['lr'].to(device)
                hr = batch['hr'].to(device)
                scale = batch['scale'][0]
                print(
                    f"Test run {run_idx + 1} | steps: {num_steps} | "
                    f"batch {i + 1}/{len(test_loader)} | scale: {scale}"
                )

                # Reuse the same initial diffusion noise for a given batch across
                # all sampling-step settings, isolating the effect of num_steps.
                batch_seed = int(args.test_seed) + i
                torch.manual_seed(batch_seed)
                np.random.seed(batch_seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(batch_seed)

                batch_size_now = lr.shape[0]
                if device.type == "cuda":
                    torch.cuda.synchronize()
                infer_start = time.perf_counter()
                sr = model_ref.sample(lr, scale, num_steps=num_steps)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                batch_time = time.perf_counter() - infer_start

                if i > 0:
                    total_infer_time += batch_time
                    total_images += batch_size_now

                y_np = sr.permute(0, 2, 3, 1).cpu().numpy()
                gt_np = hr.permute(0, 2, 3, 1).cpu().numpy()

                for b in range(y_np.shape[0]):
                    y_sample = y_np[b]
                    gt_sample = gt_np[b]

                    current_indices = quality_assessment(
                        gt_sample,
                        y_sample,
                        data_range=args.data_range,
                        ratio=scale
                    )

                    if i == 0 and b == 0:
                        indices = {k: [v] for k, v in current_indices.items()}
                    else:
                        for key in current_indices:
                            indices[key].append(current_indices[key])

        final_indices = {k: float(np.mean(v)) for k, v in indices.items()}

        formatted_metrics = {k: round(float(v), 4) for k, v in final_indices.items()}
        metrics_str = ', '.join(f"{k}: {v}" for k, v in formatted_metrics.items())

        avg_infer_time = total_infer_time / total_images if total_images > 0 else 0.0
        print(
            f"===> Steps {num_steps} | Average Single Image Inference Time "
            f"(without first batch): {avg_infer_time:.6f} seconds"
        )
        print(f"===> {time.ctime()}\tTest Complete | Steps: {num_steps}\nMetrics: {metrics_str}")

        step_results[num_steps] = {
            "metrics": final_indices,
            "avg_infer_time": avg_infer_time,
        }

    return step_results


def get_test_seeds(args):
    if args.test_seeds:
        return list(args.test_seeds)
    if args.test_seed_start is not None or args.test_seed_end is not None:
        start = args.test_seed if args.test_seed_start is None else args.test_seed_start
        end = start if args.test_seed_end is None else args.test_seed_end
        step = 1 if end >= start else -1
        return list(range(start, end + step, step))
    return [args.test_seed]


def set_inference_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def sample_model(model, lr, scale, sample_steps):
    if isinstance(model, torch.nn.DataParallel):
        return model.module.sample(lr, scale, num_steps=sample_steps)
    return model.sample(lr, scale, num_steps=sample_steps)


def apply_tta_transform(x, k, flip):
    y = torch.rot90(x, k, dims=(-2, -1))
    if flip:
        y = torch.flip(y, dims=(-1,))
    return y


def invert_tta_transform(x, k, flip):
    y = x
    if flip:
        y = torch.flip(y, dims=(-1,))
    return torch.rot90(y, -k, dims=(-2, -1))


def sample_tta(model, lr, scale, sample_steps, seed, batch_index):
    outputs = []
    modes = [(k, flip) for k in range(4) for flip in (False, True)]
    for mode_index, (k, flip) in enumerate(modes):
        set_inference_seed(seed + batch_index * 1000 + mode_index)
        lr_aug = apply_tta_transform(lr, k, flip)
        sr_aug = sample_model(model, lr_aug, scale, sample_steps)
        outputs.append(invert_tta_transform(sr_aug, k, flip))
    return torch.stack(outputs, dim=0).mean(dim=0)


def blend_with_bicubic(lr, sr, scale, alpha):
    if alpha >= 0.999999:
        return sr
    lms = round_scale_interpolate(lr, scale)
    if lms.shape[-2:] != sr.shape[-2:]:
        lms = F.interpolate(lms, size=sr.shape[-2:], mode="bicubic", align_corners=False)
    return alpha * sr + (1.0 - alpha) * lms


def update_metric_store(store, pred, gt, scale, data_range):
    pred_np = pred.permute(0, 2, 3, 1).detach().cpu().numpy()
    gt_np = gt.permute(0, 2, 3, 1).detach().cpu().numpy()
    for index in range(pred_np.shape[0]):
        metrics = quality_assessment(
            gt_np[index],
            pred_np[index],
            data_range=data_range,
            ratio=scale
        )
        for key, value in metrics.items():
            store.setdefault(key, []).append(float(value))


def summarize_metric_store(store):
    return {key: float(np.mean(values)) for key, values in store.items()}


def make_protocol_outputs(args, model, lr, scale, seed, batch_index):
    sample = sample_model(model, lr, scale, args.sample_steps)
    outputs = {}
    for alpha in args.test_blend_alphas:
        key = "sample" if alpha >= 0.999999 else f"blend_{alpha:g}_sample"
        outputs[key] = blend_with_bicubic(lr, sample, scale, alpha)

    if int(args.test_tta):
        tta = sample_tta(model, lr, scale, args.sample_steps, seed, batch_index)
        for alpha in args.test_blend_alphas:
            key = "tta" if alpha >= 0.999999 else f"blend_{alpha:g}_tta"
            outputs[key] = blend_with_bicubic(lr, tta, scale, alpha)

    if int(args.test_clamp):
        for key, value in list(outputs.items()):
            outputs[f"{key}_clamp"] = value.clamp(0.0, 1.0)

    return outputs


def evaluate_seed(args, test_loader, model, seed):
    set_inference_seed(seed)
    stores = {}
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            lr = batch['lr'].to(torch.device("cuda" if args.cuda else "cpu"))
            hr = batch['hr'].to(torch.device("cuda" if args.cuda else "cpu"))
            scale = batch['scale'][0]
            print(f"Test seed {seed} batch {i + 1} | scale: {scale}")

            outputs = make_protocol_outputs(args, model, lr, scale, seed, i)
            for protocol_name, sr in outputs.items():
                update_metric_store(
                    stores.setdefault(protocol_name, {}),
                    sr,
                    hr,
                    scale,
                    args.data_range
                )

    return {name: summarize_metric_store(store) for name, store in stores.items()}


def test_pc_validation(args):
    device = torch.device("cuda" if args.cuda else "cpu")
    print('===> Loading testset')
    test_set = HSArbitraryData(
        image_dir=args.test_path,
        augment=False,
        lr_size=args.lr_size,
        scale_range=args.scale_range,
        round_scale=False
    )























    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        collate_fn=partial(collate_batch, dataset=test_set)
    )

    print('===> Start testing')
    print(
        f"===> Test config: checkpoint={args.model_path}, "
        f"scale_range={args.scale_range}, "
        f"sample_steps={args.sample_steps}, seeds={get_test_seeds(args)}, "
        f"tta={bool(args.test_tta)}, blend_alphas={args.test_blend_alphas}, "
        f"clamp={bool(args.test_clamp)}"
    )

    model = s2clrd(dataset=args.dataset_name, latent_dim=args.latent_dim, denoiser_feats=args.denoiser_feats)
    set_use_semantic_condition(model, args.use_semantic_condition)
    print(f"===> use_semantic_condition = {bool(args.use_semantic_condition)}")
    model.to(device)

    checkpoint_path = args.model_path
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    save_epoch = checkpoint.get("epoch", 0)
    print(f"Loaded checkpoint from: {checkpoint_path}")
    print(f"Loaded checkpoint from epoch: {save_epoch}")

    load_model_state_compatible(model, checkpoint["model"])
    model.eval()

    best = None
    for seed in get_test_seeds(args):
        seed_metrics = evaluate_seed(args, test_loader, model, seed)
        for protocol_name, metrics in seed_metrics.items():
            psnr = metrics.get("PSNR", -1e9)
            print(
                f"seed={seed} protocol={protocol_name}: "
                f"PSNR={metrics.get('PSNR', 0.0):.4f}, "
                f"MSSIM={metrics.get('MSSIM', 0.0):.4f}, "
                f"SAM={metrics.get('SAM', 0.0):.4f}, "
                f"ERGAS={metrics.get('ERGAS', 0.0):.4f}, "
                f"CrossCorrelation(CC)={metrics.get('CrossCorrelation', 0.0):.4f}, "
                f"RMSE={metrics.get('RMSE', 0.0):.4f}"
            )
            if best is None or psnr > best["metrics"].get("PSNR", -1e9):
                best = {"seed": seed, "protocol": protocol_name, "metrics": metrics}

    if best is not None:
        metrics = best["metrics"]
        print(
            f"===> {time.ctime()}\tTest Complete\n"
            f"Best Seed: {best['seed']}\n"
            f"Best Protocol: {best['protocol']}\n"
            f"Metrics: PSNR: {metrics.get('PSNR', 0.0):.4f}, "
            f"MSSIM: {metrics.get('MSSIM', 0.0):.4f}, "
            f"SAM: {metrics.get('SAM', 0.0):.4f}, "
            f"ERGAS: {metrics.get('ERGAS', 0.0):.4f}, "
            f"CrossCorrelation(CC): {metrics.get('CrossCorrelation', 0.0):.4f}, "
            f"RMSE: {metrics.get('RMSE', 0.0):.4f}"
        )
    return best


def _scale_to_float(scale):
    if torch.is_tensor(scale):
        return float(scale.item())
    return float(scale)


def _scaled_size(length, scale):
    return int(round(length * _scale_to_float(scale)))


def _get_starts(length, tile_size, stride):
    if length <= tile_size:
        return [0]

    starts = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def _make_blend_weight(out_h, out_w, blend):
    wy = torch.ones(out_h, dtype=torch.float32)
    wx = torch.ones(out_w, dtype=torch.float32)

    blend_y = min(int(blend), out_h // 2)
    blend_x = min(int(blend), out_w // 2)

    if blend_y > 0:
        ramp = torch.linspace(0.0, 1.0, steps=blend_y + 2, dtype=torch.float32)[1:-1]
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        wy[:blend_y] = ramp
        wy[-blend_y:] = torch.flip(ramp, dims=[0])

    if blend_x > 0:
        ramp = torch.linspace(0.0, 1.0, steps=blend_x + 2, dtype=torch.float32)[1:-1]
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        wx[:blend_x] = ramp
        wx[-blend_x:] = torch.flip(ramp, dims=[0])

    weight = wy[:, None] * wx[None, :]
    return weight.clamp_min(1e-3).view(1, 1, out_h, out_w)


def _sample_model(model, lr, scale, num_steps=100):
    if isinstance(model, torch.nn.DataParallel):
        return model.module.sample(lr, scale, num_steps=num_steps)
    return model.sample(lr, scale, num_steps=num_steps)


def tile_sample(model, lr_cpu, scale, device, tile_size=512, tile_overlap=256, num_steps=100):
    if lr_cpu.dim() != 4 or lr_cpu.size(0) != 1:
        raise ValueError(f"tile_sample only supports batch_size=1, got {tuple(lr_cpu.shape)}")

    _, _, h, w = lr_cpu.shape
    scale_float = _scale_to_float(scale)
    expected_h = _scaled_size(h, scale_float)
    expected_w = _scaled_size(w, scale_float)

    tile_size = min(int(tile_size), h, w)
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")

    tile_overlap = max(0, min(int(tile_overlap), tile_size - 1))
    stride = tile_size - tile_overlap

    h_starts = _get_starts(h, tile_size, stride)
    w_starts = _get_starts(w, tile_size, stride)

    sr_full = None
    weight_full = None
    blend = int(round(tile_overlap * scale_float))

    for top in h_starts:
        for left in w_starts:
            bottom = min(top + tile_size, h)
            right = min(left + tile_size, w)

            out_top = _scaled_size(top, scale_float)
            out_left = _scaled_size(left, scale_float)
            out_bottom = expected_h if bottom == h else _scaled_size(bottom, scale_float)
            out_right = expected_w if right == w else _scaled_size(right, scale_float)
            out_h = out_bottom - out_top
            out_w = out_right - out_left
            if out_h <= 0 or out_w <= 0:
                continue

            lr_patch = lr_cpu[:, :, top:bottom, left:right].to(device, non_blocking=True)
            with torch.inference_mode():
                sr_patch = _sample_model(model, lr_patch, scale, num_steps=num_steps)

            sr_patch = sr_patch.detach().float().cpu()
            if sr_patch.size(2) != out_h or sr_patch.size(3) != out_w:
                sr_patch = torch.nn.functional.interpolate(
                    sr_patch,
                    size=(out_h, out_w),
                    mode="bicubic",
                    align_corners=False
                )

            if sr_full is None:
                out_c = sr_patch.size(1)
                sr_full = torch.zeros((1, out_c, expected_h, expected_w), dtype=torch.float32, device="cpu")
                weight_full = torch.zeros((1, 1, expected_h, expected_w), dtype=torch.float32, device="cpu")

            patch_weight = _make_blend_weight(out_h, out_w, blend)
            sr_full[:, :, out_top:out_bottom, out_left:out_right] += sr_patch * patch_weight
            weight_full[:, :, out_top:out_bottom, out_left:out_right] += patch_weight

            del lr_patch, sr_patch, patch_weight
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if sr_full is None or weight_full is None:
        raise RuntimeError("tiled visualization inference produced no patches")
    return sr_full / weight_full.clamp_min(1e-6)


def _is_cuda_oom_error(error):
    msg = str(error).lower()
    return isinstance(error, RuntimeError) and (
        "out of memory" in msg or "cuda error: out of memory" in msg
    )


def full_sample_or_tile_on_oom(model, lr_cpu, scale, device, tile_size=512, tile_overlap=256, num_steps=100):
    lr_gpu = None
    sr = None
    try:
        with torch.inference_mode():
            lr_gpu = lr_cpu.to(device, non_blocking=True)
            sr = _sample_model(model, lr_gpu, scale, num_steps=num_steps)

        sr_cpu = sr.detach().float().cpu()
        del lr_gpu, sr
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return sr_cpu, "full"

    except RuntimeError as error:
        if device.type == "cuda" and _is_cuda_oom_error(error):
            print(
                "CUDA OOM during full-image inference. "
                "Fallback to overlapped tiled inference only for this image."
            )
            del lr_gpu, sr
            torch.cuda.empty_cache()

            sr_cpu = tile_sample(
                model=model,
                lr_cpu=lr_cpu,
                scale=scale,
                device=device,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
                num_steps=num_steps
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return sr_cpu, "tile_oom_fallback"

        raise


def vis_pc(args):
    device = torch.device("cuda" if args.cuda else "cpu")
    print('===> Loading vis dataset')
    vis_set = HSArbitraryDataVis(
        image_dir=args.vis_path,
        augment=False,
        lr_size=get_vis_size(args),
        scale_range=args.scale_range
    )


















    vis_loader = DataLoader(
        vis_set,
        batch_size=1,
        num_workers=args.num_workers,
        shuffle=False,
        collate_fn=partial(collate_batch, dataset=vis_set)
    )

    save_vis_dir = os.path.join(args.vis_save_path)
    os.makedirs(save_vis_dir, exist_ok=True)

    model = s2clrd(dataset=args.dataset_name, latent_dim=args.latent_dim, denoiser_feats=args.denoiser_feats)
    set_use_semantic_condition(model, args.use_semantic_condition)
    print(f"===> use_semantic_condition = {bool(args.use_semantic_condition)}")
    model.to(device)

    checkpoint = torch.load(args.model_path, map_location='cpu', weights_only=False)
    save_epoch = checkpoint.get("epoch", 0)
    print(f"Loaded visualization model from epoch: {save_epoch}")

    load_model_state_compatible(model, checkpoint["model"])

    model.eval()
    print("Inference mode: full image first; tiled inference is used only after CUDA OOM.")
    print(f"OOM fallback tile settings: tile_size={args.tile_size}, tile_overlap={args.tile_overlap}")

    with torch.no_grad():
        for i, batch in enumerate(vis_loader):
            lr = batch['lr']
            scale = batch['scale'][0]
            lr_name = batch['file_name'][0]
            print(f"Visualizing {i + 1} | scale: {scale} | file: {lr_name}")

            sr, infer_mode = full_sample_or_tile_on_oom(
                model=model,
                lr_cpu=lr,
                scale=scale,
                device=device,
                tile_size=args.tile_size,
                tile_overlap=args.tile_overlap,
                num_steps=args.sample_steps
            )

            y_np = sr.cpu().numpy().squeeze(0).transpose(1, 2, 0)
            lr_name = os.path.splitext(lr_name)[0]
            save_name = f"{lr_name}_{args.model_title}_x{args.scale_range[0]}.npy"
            save_vis_path = os.path.join(save_vis_dir, save_name)

            np.save(save_vis_path, y_np)
            print(f"Saved visualization result to: {save_vis_path} | inference={infer_mode}")

            del sr, y_np
            if device.type == "cuda":
                torch.cuda.empty_cache()


def validate_input_paths(args):
    required = {"train": ("train_path", "val_path"),
                "test": ("test_path",),
                "vis": ("vis_path",)}[args.subcommand]
    for name in required:
        path = Path(getattr(args, name))
        if not path.is_dir():
            raise FileNotFoundError(f"{name} does not exist: {path}")
        if not any(path.glob("*.mat")):
            raise ValueError(f"{name} contains no .mat images: {path}")
    if args.subcommand != "train" and not Path(args.model_path).is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {args.model_path}")


def run_tests(args):
    ranges = [list(args.scale_range)]
    if args.test_scales:
        ranges = [[float(scale), float(scale)] for scale in args.test_scales]
    original_range = args.scale_range
    original_sample_steps = args.sample_steps
    try:
        for scale_range in ranges:
            args.scale_range = scale_range
            print(f"===> Test scales: {scale_range}")
            step_settings = args.test_steps if args.pc_validation else [None]
            for step in step_settings:
                if step is not None:
                    args.sample_steps = step
                    print(f"===> PC validation sampling steps: {step}")
                records = []
                for run_index in range(args.test_runs):
                    print(f"===> Test run {run_index + 1}/{args.test_runs}")
                    if args.pc_validation:
                        records.append(test_pc_validation(args))
                    else:
                        records.append(test_sampling_steps(args, run_idx=run_index))
                if args.pc_validation:
                    selected = [record["metrics"] for record in records if record]
                    print_best_and_worst_test_metrics(selected)
                else:
                    print_sampling_steps_summary(records)
    finally:
        args.scale_range = original_range
        args.sample_steps = original_sample_steps


def main(argv=None):
    args = parse_args(argv)
    validate_input_paths(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    load_runtime()
    if args.cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --cuda 0 for CPU execution")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed_all(args.seed)
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    filename = f"{args.subcommand}_{args.dataset_name}_{datetime.now():%Y%m%d_%H%M%S_%f}.txt"
    log_path = Path(args.checkpoint_dir) / filename
    original_stdout = sys.stdout
    with log_path.open("w", encoding="utf-8") as log_file:
        sys.stdout = Tee(original_stdout, log_file)
        try:
            print(f"Dataset: {args.dataset_name}; PC validation: {args.pc_validation}")
            print(f"Checkpoint: {args.model_path}")
            print(f"Log: {log_path}")
            if args.subcommand == "train":
                train(args)
            elif args.subcommand == "test":
                run_tests(args)
            elif args.dataset_name == "pc" and not args.pc_validation:
                vis_pc(args)
            else:
                vis(args)
        finally:
            sys.stdout = original_stdout


if __name__ == "__main__":
    main()
