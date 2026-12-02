# -*- coding: utf-8 -*-
"""Compute model parameter count and MACs/FLOPs for CAHRNet."""

import argparse
import torch

from archs.CAHRNet_arch import CAHRNet

try:
    from thop import profile
except ImportError:
    profile = None


def main():
    parser = argparse.ArgumentParser(description='Compute parameters and MACs of CAHRNet.')
    parser.add_argument('--scale', type=int, default=2, choices=[2, 4], help='Super-resolution scale factor.')
    parser.add_argument('--height', type=int, default=640, help='Input LR height.')
    parser.add_argument('--width', type=int, default=360, help='Input LR width.')
    parser.add_argument('--n_resblocks', type=int, default=24, help='Number of HFRB blocks.')
    parser.add_argument('--n_resgroups', type=int, default=1, help='Number of residual groups.')
    parser.add_argument('--n_feats', type=int, default=60, help='Feature channel width.')
    parser.add_argument('--share_num', type=int, default=4, help='Cross-block attention sharing interval.')
    args = parser.parse_args()

    model = CAHRNet(
        n_resblocks=args.n_resblocks,
        n_resgroups=args.n_resgroups,
        n_colors=3,
        n_feats=args.n_feats,
        scale=args.scale,
        res_scale=1.0,
        share_num=args.share_num,
    )
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f'Model: CAHRNet (x{args.scale})')
    print(f'Input shape: (1, 3, {args.height}, {args.width})')
    print(f'Parameters [K]: {total_params / 1e3:.3f}')

    if profile is None:
        print("Multi-adds [G]: unavailable ('thop' is not installed; run `pip install thop`).")
        return

    dummy_input = torch.randn(1, 3, args.height, args.width)
    macs, _ = profile(model, inputs=(dummy_input,), verbose=False)
    print(f'Multi-adds [G]: {macs / 1e9:.3f}')


if __name__ == '__main__':
    main()
