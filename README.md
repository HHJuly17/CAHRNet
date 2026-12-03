# CAHRNet

Official PyTorch implementation for the manuscript:

> **A Cross-Block Attention and High-Pass Refinement Network for Digital Rock Image Super-Resolution**  
> Yubo Zhang et al.  
> Submitted to *Computers & Geosciences*

---

## 1. Purpose

**CAHRNet** (Cross-Block Attention and High-Pass Refinement Network) is a deep learning super-resolution network designed for 2D digital rock $\mu$-CT images (carbonate and sandstone rocks) at ×2 and ×4 upscaling factors. It combines:
- **HFRB** (High-Frequency Refinement Block), pairing **CSCA** (Cross-Block Shared Context Aggregation, including Local Depthwise Refinement **LDR**) with **SGAB** (Spatial Gated Attention Block) inside a residual group (`ResGroup`);
- **ADPF** (Adaptive Detail-Preserving Fusion), combining **HPAR** (High-Pass Attention Refinement) with a parallel large-kernel structural residual branch (**LKAT**) to enhance fine pore boundaries and high-frequency rock textures.

---

## 2. Repository Structure

```text
CAHRNet/
├── LICENSE                         # MIT License
├── README.md                       # Documentation and usage guide
├── requirements.txt                # Python package dependencies
├── archs/
│   ├── __init__.py                 # Architecture auto-discovery
│   └── CAHRNet_arch.py             # CAHRNet, HPAR, ADPF, CSCA, HFRB, LKAT, SGAB, ResGroup
├── options/
│   ├── train_CAHRNet_carbonate_x2.yml
│   ├── train_CAHRNet_carbonate_x4.yml
│   ├── train_CAHRNet_sandstone_x2.yml
│   ├── train_CAHRNet_sandstone_x4.yml
│   ├── test_CAHRNet_carbonate_x2.yml
│   ├── test_CAHRNet_carbonate_x4.yml
│   ├── test_CAHRNet_sandstone_x2.yml
│   └── test_CAHRNet_sandstone_x4.yml
├── examples/                       # Example DeepRock-SR test pairs for quick verification
│   ├── carbonate2D_x2_lr.png       # 250x250 LR carbonate rock image
│   ├── carbonate2D_x2_hr.png       # 500x500 HR ground-truth image
│   ├── sandstone2D_x2_lr.png       # 250x250 LR sandstone rock image
│   └── sandstone2D_x2_hr.png       # 500x500 HR ground-truth image
├── weights/
│   └── CAHRNet_x2_example.pth      # Example ×2 checkpoint (5,000-iter snapshot) for quick testing
├── quick_test.py                   # Self-contained quick test script (CPU or GPU)
├── train.py                        # Full BasicSR training entrypoint
├── test.py                         # Full BasicSR evaluation entrypoint
└── flops.py                        # Parameter and MACs/FLOPs inspection script
```

---

## 3. Environment Setup

Experiments reported in the manuscript were trained on **Ubuntu 22.04** with **Python 3.12**, **PyTorch 2.6.0** (**CUDA 12.4**), and **BasicSR 1.3.3.3**. The codebase is compatible with **Python >= 3.8** and **PyTorch >= 1.8** (quick test verified on **PyTorch 2.8.0**).

1. Clone this repository:
   ```bash
   git clone https://github.com/HHJuly17/CAHRNet.git
   cd CAHRNet
   ```

2. Install dependencies:
   - **Minimal environment for the Quick Test only** (no BasicSR required):
     ```bash
     pip install torch numpy pillow
     ```
   - **Full environment for training, full-dataset evaluation, and MACs calculation**:
     ```bash
     pip install -r requirements.txt
     ```

---

## 4. Quick Test (Verification with Included Example Files)

To verify that the code runs properly without downloading the full dataset, run the included `quick_test.py` script using the sample digital rock images in `examples/` and the example checkpoint in `weights/CAHRNet_x2_example.pth` (a 5,000-iteration snapshot provided to verify inference and metric evaluation; full 80,000-iteration training configurations are under `options/`):

```bash
python quick_test.py
```

You can also test the included sandstone example:

```bash
python quick_test.py --input examples/sandstone2D_x2_lr.png --gt examples/sandstone2D_x2_hr.png
```

### Expected Output

On a CPU (and faster on GPU), the default command completes in ~13 seconds, saves the reconstructed image to `results/quick_test/carbonate2D_x2_lr_CAHRNet_x2.png`, and prints output similar to:

```text
=== CAHRNet Quick Test ===
Device        : cpu
Scale         : x2
Parameters    : 1,082,402 (1082.40 K)
Weights       : weights/CAHRNet_x2_example.pth
Input LR      : examples/carbonate2D_x2_lr.png -> shape (250, 250, 3)
Output SR     : results/quick_test/carbonate2D_x2_lr_CAHRNet_x2.png -> shape (500, 500, 3)
Inference time: 12.605 s
Bicubic (Y)   : PSNR = 28.1565 dB | SSIM = 0.7675
CAHRNet (Y)   : PSNR = 29.8944 dB | SSIM = 0.8400
Quick test completed successfully.
```

To test on a custom LR image (with `--weights none` if only verifying forward-pass shape compatibility at ×4):

```bash
python quick_test.py --input path/to/lr.png --scale 4 --weights none
```

---

## 5. Full Training and Testing (DeepRock-SR)

Full training and benchmark evaluation use **BasicSR** (`basicsr >= 1.3.3.3`; benchmark results in the manuscript were produced with BasicSR 1.3.3.3).

### 5.1 Dataset Preparation

Place the **DeepRock-SR** dataset (carbonate2D and sandstone2D) under `./RockDataSet/` (or update `dataroot_gt` / `dataroot_lq` in `options/*.yml`):

```text
RockDataSet/
├── DeepRockSR_train/
│   ├── carbonate2D/
│   │   ├── carbonate2D_train_HR/
│   │   ├── carbonate2D_train_LR_default_X2/
│   │   └── carbonate2D_train_LR_default_X4/
│   └── sandstone2D/
│       ├── sandstone2D_train_HR/
│       ├── sandstone2D_train_LR_default_X2/   # filenames use '{}x2'
│       └── sandstone2D_train_LR_default_X4/   # filenames use '{}x4'
└── DeepRockSR_test/
    ├── carbonate2D/
    │   ├── carbonate2D_test_HR/
    │   ├── carbonate2D_test_LR_default_X2/
    │   └── carbonate2D_test_LR_default_X4/
    └── sandstone2D/
        ├── sandstone2D_test_HR/
        ├── sandstone2D_test_LR_default_X2/
        └── sandstone2D_test_LR_default_X4/
```

### 5.2 Training

Single-GPU training (matches `num_gpu: 1` in `options/train_CAHRNet_*.yml`):

```bash
# Carbonate 2D (x2 and x4)
python train.py -opt options/train_CAHRNet_carbonate_x2.yml
python train.py -opt options/train_CAHRNet_carbonate_x4.yml

# Sandstone 2D (x2 and x4)
python train.py -opt options/train_CAHRNet_sandstone_x2.yml
python train.py -opt options/train_CAHRNet_sandstone_x4.yml
```

Training logs and checkpoints are saved under `./experiments/`.

### 5.3 Evaluation

After updating `path.pretrain_network_g` in the corresponding test configuration (for ×4 models, point to the trained `./experiments/.../models/net_g_latest.pth`), run:

```bash
python test.py -opt options/test_CAHRNet_carbonate_x2.yml
python test.py -opt options/test_CAHRNet_carbonate_x4.yml
python test.py -opt options/test_CAHRNet_sandstone_x2.yml
python test.py -opt options/test_CAHRNet_sandstone_x4.yml
```

Evaluation outputs and reconstructed images are saved under `./results/`.

### 5.4 Parameter Count & MACs

```bash
python flops.py --scale 2 --height 640 --width 360
python flops.py --scale 4 --height 320 --width 180
```

---

## 6. Contact & License

- **Corresponding Author**: Dr. Yubo Zhang (`zhangyubo@nepu.edu.cn`)
- **License**: Released under the [MIT License](LICENSE).

## Acknowledgements

This codebase builds upon [BasicSR](https://github.com/XPixelGroup/BasicSR) and [MAN](https://github.com/icandle/MAN) (Multi-scale Attention Network). We thank the authors for making their implementations publicly available.
