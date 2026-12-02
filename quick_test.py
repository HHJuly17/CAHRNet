# -*- coding: utf-8 -*-
"""Quick self-contained inference and verification script for CAHRNet."""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from archs.CAHRNet_arch import CAHRNet


def load_rgb_tensor(image_path):
    """Load an image as a (1, 3, H, W) float32 RGB tensor in [0, 1]."""
    img = Image.open(image_path).convert('RGB')
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0), arr


def save_rgb_tensor(tensor, out_path):
    """Save a (1, 3, H, W) tensor in [0, 1] as an 8-bit RGB PNG image."""
    arr = tensor.squeeze(0).detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    uint8_img = np.round(arr * 255.0).astype(np.uint8)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    Image.fromarray(uint8_img).save(out_path)
    return arr


def rgb01_to_y255(img_rgb):
    """Convert [0, 1] RGB numpy image (H, W, 3) to ITU-R BT.601 Y channel in [16, 235]."""
    return np.dot(img_rgb.astype(np.float64), [65.481, 128.553, 24.966]) + 16.0


def calculate_psnr_y(sr_rgb, hr_rgb, crop_border):
    """Compute Y-channel PSNR (dB) matching BasicSR/MATLAB conventions."""
    sr_y = rgb01_to_y255(sr_rgb)
    hr_y = rgb01_to_y255(hr_rgb)
    if crop_border > 0:
        sr_y = sr_y[crop_border:-crop_border, crop_border:-crop_border]
        hr_y = hr_y[crop_border:-crop_border, crop_border:-crop_border]
    mse = np.mean((sr_y - hr_y) ** 2)
    if mse == 0:
        return float('inf')
    return 20.0 * math.log10(255.0 / math.sqrt(mse))


def calculate_ssim_y(sr_rgb, hr_rgb, crop_border):
    """Compute Y-channel SSIM using an 11x11 Gaussian window (sigma=1.5)."""
    sr_y = rgb01_to_y255(sr_rgb)
    hr_y = rgb01_to_y255(hr_rgb)
    if crop_border > 0:
        sr_y = sr_y[crop_border:-crop_border, crop_border:-crop_border]
        hr_y = hr_y[crop_border:-crop_border, crop_border:-crop_border]

    coords = torch.arange(11, dtype=torch.float64) - 5.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    g1d = g1d / g1d.sum()
    window = (g1d[:, None] @ g1d[None, :]).unsqueeze(0).unsqueeze(0)

    img1 = torch.from_numpy(sr_y).unsqueeze(0).unsqueeze(0)
    img2 = torch.from_numpy(hr_y).unsqueeze(0).unsqueeze(0)

    mu1 = F.conv2d(img1, window)
    mu2 = F.conv2d(img2, window)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window) - mu1_mu2

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean().item())


def _display_path(path, root_dir):
    """Return a relative path when on the same drive as root_dir, otherwise the original path."""
    try:
        return os.path.relpath(path, root_dir)
    except ValueError:
        return path


def load_checkpoint(model, weights_path, device):
    """Load checkpoint weights supporting BasicSR ('params_ema'/'params') or raw state_dict."""
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f'Checkpoint file not found: {weights_path}')
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        state_dict = ckpt.get('params_ema', ckpt.get('params', ckpt))
    else:
        state_dict = ckpt
    model.load_state_dict(state_dict, strict=True)


def run_quick_test(args):
    root_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = args.input if os.path.isabs(args.input) else os.path.join(root_dir, args.input)
    gt_path = None
    if args.gt:
        gt_path = args.gt if os.path.isabs(args.gt) else os.path.join(root_dir, args.gt)
    out_dir = args.output if os.path.isabs(args.output) else os.path.join(root_dir, args.output)

    if not os.path.isfile(input_path):
        raise FileNotFoundError(f'Input LR image not found: {input_path}')

    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = CAHRNet(
        n_resblocks=24,
        n_resgroups=1,
        n_colors=3,
        n_feats=60,
        scale=args.scale,
        res_scale=1.0,
        share_num=4,
    ).to(device)
    model.eval()

    if args.weights and args.weights.lower() != 'none':
        weights_path = args.weights if os.path.isabs(args.weights) else os.path.join(root_dir, args.weights)
        load_checkpoint(model, weights_path, device)
        weight_status = _display_path(weights_path, root_dir)
    else:
        weight_status = 'random initialization (no checkpoint loaded)'

    lr_tensor, lr_np = load_rgb_tensor(input_path)
    lr_tensor = lr_tensor.to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        sr_tensor = model(lr_tensor)
    elapsed = time.perf_counter() - t0

    stem = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(out_dir, f'{stem}_CAHRNet_x{args.scale}.png')
    sr_np = save_rgb_tensor(sr_tensor, out_path)

    total_params = sum(p.numel() for p in model.parameters())
    print('=== CAHRNet Quick Test ===')
    print(f'Device        : {device}')
    print(f'Scale         : x{args.scale}')
    print(f'Parameters    : {total_params:,} ({total_params / 1e3:.2f} K)')
    print(f'Weights       : {weight_status}')
    print(f'Input LR      : {_display_path(input_path, root_dir)} -> shape {lr_np.shape}')
    print(f'Output SR     : {_display_path(out_path, root_dir)} -> shape {sr_np.shape}')
    print(f'Inference time: {elapsed:.3f} s')

    if gt_path and os.path.isfile(gt_path):
        _, gt_np = load_rgb_tensor(gt_path)
        if gt_np.shape != sr_np.shape:
            raise ValueError(f'GT shape {gt_np.shape} does not match SR shape {sr_np.shape}')
        psnr_sr = calculate_psnr_y(sr_np, gt_np, crop_border=args.scale)
        ssim_sr = calculate_ssim_y(sr_np, gt_np, crop_border=args.scale)

        bic_img = Image.open(input_path).convert('RGB').resize(
            (sr_np.shape[1], sr_np.shape[0]), Image.BICUBIC
        )
        bic_np = np.asarray(bic_img, dtype=np.float32) / 255.0
        psnr_bic = calculate_psnr_y(bic_np, gt_np, crop_border=args.scale)
        ssim_bic = calculate_ssim_y(bic_np, gt_np, crop_border=args.scale)

        print(f'Bicubic (Y)   : PSNR = {psnr_bic:.4f} dB | SSIM = {ssim_bic:.4f}')
        print(f'CAHRNet (Y)   : PSNR = {psnr_sr:.4f} dB | SSIM = {ssim_sr:.4f}')

    print('Quick test completed successfully.')


def main():
    parser = argparse.ArgumentParser(description='Run a quick verification test of CAHRNet on an example rock image.')
    parser.add_argument('--input', type=str, default='examples/carbonate2D_x2_lr.png', help='Path to input LR image.')
    parser.add_argument('--gt', type=str, default='examples/carbonate2D_x2_hr.png', help='Optional path to HR ground-truth image.')
    parser.add_argument('--weights', type=str, default='weights/CAHRNet_x2_example.pth', help="Checkpoint path, or 'none' for random weights.")
    parser.add_argument('--output', type=str, default='results/quick_test', help='Directory to save the reconstructed SR image.')
    parser.add_argument('--scale', type=int, default=2, choices=[2, 4], help='Upscaling factor.')
    parser.add_argument('--device', type=str, default='', help="Device override ('cpu' or 'cuda').")
    args = parser.parse_args()
    run_quick_test(args)


if __name__ == '__main__':
    main()
