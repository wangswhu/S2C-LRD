# S²C-LRD

Official implementation of **S2C-LRD: Scale-semantic-controlled Latent Residual Diffusion Network for Arbitrary-scale Hyperspectral Image Super-resolution**, published in *Information Fusion* (2026).

[Paper](https://doi.org/10.1016/j.inffus.2026.105060)

S²C-LRD reconstructs hyperspectral images at arbitrary scales through latent residual diffusion, guided by semantic priors, continuous-scale proxies, and scale-semantic diffusion controls.

## Requirements

Tested with Python 3.10, PyTorch 2.1.1, CUDA 11.8, and Mamba-SSM 1.1.3.

```bash
pip install torch==2.1.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt --no-build-isolation
```

Mamba requires a compatible CUDA/PyTorch build and CUDA build tools when compiled from source.

## Data

Supported datasets: Chikusei (`chikusei`), Pavia Center (`pc`), Matiwan Village (`mv` or `xiongan`), and Botswana (`botswana`).

Prepare `.mat` files in separate `train`, `val`, and `test` directories:

- `gt`: normalized HR hyperspectral image of shape `H × W × C`, with values in `[0, 1]`.
- `seg`: semantic labels of shape `H × W`, required for stage-I training and validation. Labels are `1` to `K`; `0` denotes ignored pixels. Semantic labels are not required for testing.

LR inputs are generated online from `gt` using bicubic downsampling.

## Training

```bash
python mains.py train --dataset chikusei \
  --train-path ./data/train --val-path ./data/val \
  --checkpoint-dir ./checkpoints/chikusei \
  --scale-range 2 4 --no-resume
```

Training first learns the semantic prior, then freezes it for super-resolution training. Use `--phase1-epochs` to set the first-stage duration and `--epochs` to set the total number of epochs.

## Testing

```bash
python mains.py test --dataset chikusei \
  --test-path ./data/test \
  --checkpoint ./checkpoints/chikusei/chikusei_s2clrd_best.pth \
  --test-scales 2 3 4 2.5 3.2 3.7 --test-steps 100
```

Evaluation reports PSNR, SSIM, RMSE, SAM, ERGAS, and CC. Additional options are available through `python mains.py train --help`, `python mains.py test --help`, and `python mains.py vis --help`.

## Citation

If you find this code useful, please cite:

```bibtex
@article{wang2026s2clrd,
  title   = {{S2C-LRD}: Scale-semantic-controlled Latent Residual Diffusion Network for Arbitrary-scale Hyperspectral Image Super-resolution},
  author  = {Wang, Shuo and Zhang, Zhenbei and Pi, Yingdong and Zhang, Haiming and Wang, Xinyi and Wang, Mi},
  journal = {Information Fusion},
  year    = {2026},
  pages   = {105060},
  doi     = {10.1016/j.inffus.2026.105060},
  url     = {https://doi.org/10.1016/j.inffus.2026.105060}
}
```
