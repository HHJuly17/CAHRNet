# -*- coding: utf-8 -*-
import os.path as osp

import archs  # noqa: F401 - register CAHRNet into BasicSR ARCH_REGISTRY
from basicsr.train import train_pipeline

if __name__ == '__main__':
    root_path = osp.abspath(osp.join(__file__, osp.pardir))
    train_pipeline(root_path)
