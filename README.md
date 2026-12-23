<div align="center">

# RECON

### A Recover-and-Convert Network for RGBT Tiny Object Detection

**AAAI 2027**

Peiran Peng · Zhenghao Hu · Shiqi Huang · Haolin Song · Runqin Xu · Pin Lv

Institute of Automation, Chinese Academy of Sciences<br>
School of Artificial Intelligence, University of Chinese Academy of Sciences<br>
University College London

**[Project page](https://troy-peng-0327.github.io/RECON-release/)** · [arXiv](https://arxiv.org/abs/2612.16106) · [Paper PDF](https://arxiv.org/pdf/2612.16106) · [Model weights](weights/recon_rgbt_tiny_48.2.pth) · [BibTeX](#citation)

</div>

When a vehicle occupies only a few pixels, downsampling can erase the detail that separates it from the road. RECON recovers that detail in the visible and thermal backbones before learning how much to trust each sensor at each location. On RGBT-Tiny, it improves the two-stream RT-DETR baseline from **45.4 to 48.2 AP<sup>s</sup>**.

| Visible ground truth | Dual RT-DETR (cat) | RECON |
|:---:|:---:|:---:|
| ![Visible frame with annotations](docs/assets/night-rgbgt.png) | ![Baseline predictions on the thermal frame](docs/assets/night-baseline.png) | ![RECON predictions on the thermal frame](docs/assets/night-ours.png) |

Green boxes indicate matched detections, red boxes mark missed targets, and yellow boxes indicate unmatched predictions. [Explore the daytime and nighttime comparisons](https://troy-peng-0327.github.io/RECON-release/#qualitative).

## Method

![RECON architecture with cross-modal enhancement after each backbone stage and residual fusion at three scales](docs/assets/method1.png)

- **Recover.** [Cross-Modal Spatial-Frequency Enhancement (CoSFE)](src/nn/backbone/cosfe.py) uses both sensors to select spatial kernels per channel and spectral transforms per frequency bin after each of four backbone stages.
- **Convert.** [Modality-Aware Residual Fusion (MARF)](src/nn/backbone/marf.py) recalibrates channels and learns spatially varying modality weights at three feature scales.

Both modules use zero-initialized residual paths so that the detector starts with the behavior of the concatenation baseline.

## Results

The following values come from Tables 1–3 of the [paper](https://arxiv.org/pdf/2612.16106). The released configuration and checkpoint cover **RGBT-Tiny**.

| Benchmark | Metric | Dual RT-DETR (cat) | RECON | Gain |
|:--|:--|--:|--:|--:|
| RGBT-Tiny | SAFit AP<sup>s</sup> | 45.4 | **48.2** | +2.8 |
| RGBTDronePerson | AP<sub>50</sub> | 55.2 | **57.4** | +2.2 |
| FLIR-aligned | AP | 47.7 | **49.4** | +1.7 |
| LLVIP | AP | 68.6 | **69.8** | +1.2 |

## Evaluate the RGBT-Tiny checkpoint

### 1. Install the dependencies

Use Python 3.11 and [Git LFS](https://git-lfs.com/). Run the commands below from a Bash shell. Choose a PyTorch build compatible with your GPU driver and the versions in [requirements.txt](requirements.txt).

```bash
git lfs install
git clone https://github.com/Troy-peng-0327/RECON-release.git
cd RECON-release
git lfs pull

conda create -n recon python=3.11 -y
conda activate recon
python -m pip install -r requirements.txt
```

The [checkpoint](weights/recon_rgbt_tiny_48.2.pth) should be **410,668,406 bytes**. If the file contains only a few lines of text, run `git lfs pull` before loading it.

### 2. Prepare paired images and annotations

Obtain [RGBT-Tiny](https://github.com/XinyiYing/RGBT-Tiny) from the dataset authors. The [configuration](configs/rgbt/rgbt_tiny_recon.yml) expects the following paths. For evaluation alone, only the two `val/` directories and `thermal_test2017.json` are needed.

```text
data/RGBT-Tiny/
├── visible/images/
│   ├── train/
│   └── val/
├── infrared/images/
│   ├── train/
│   └── val/
├── thermal_train2017.json
└── thermal_test2017.json
```

Use COCO-format thermal annotations. Each `file_name` in the JSON must resolve to an image in both modality directories. The [paired loader](src/data/coco/coco_dataset_dual.py) derives the infrared path by replacing `visible` with `infrared` and stacks the two images into six channels.

### 3. Run evaluation

The released checkpoint stores the exponential moving average (EMA) weights under `ema.module`. Use `-t` to load those weights and `--test-only` to skip training.

```bash
python tools/train.py -c configs/rgbt/rgbt_tiny_recon.yml \
  -t weights/recon_rgbt_tiny_48.2.pth --test-only
```

Check the log for `SAFit metric ENABLED` and read the `all` row of the printed table. The evaluator reports fractions, so **0.482** corresponds to **48.2 AP<sup>s</sup>**. If you change the annotation path and it no longer contains `RGBT-Tiny`, set `use_safit_eval: true` at the top level of the YAML file to keep the same evaluation protocol.

<details>
<summary>Export COCO-format predictions on a CUDA device</summary>

```bash
mkdir -p output
python eval/infer_dump.py \
  --config configs/rgbt/rgbt_tiny_recon.yml \
  --ckpt weights/recon_rgbt_tiny_48.2.pth \
  --use ema --out output/recon_predictions.json
```

The JSON contains image IDs, category IDs, boxes in `[x, y, width, height]` format and confidence scores.

</details>

## Train on RGBT-Tiny

The [default training configuration](configs/rgbt/rgbt_tiny_recon.yml) uses GIoU for box regression and [SAFit-g](https://arxiv.org/abs/2406.14482) for Hungarian matching. The regression term is `2 × (1 − GIoU)`. The matching term is `−2 × SAFit-g`, where SAFit-g blends GIoU and normalized Wasserstein distance similarity based on the target box area after multi-scale resizing. Classification and L1 terms are unchanged.

By default, `SetCriterion.scale_regression` is `False` and `SetCriterion.matcher.scale_matching` is `True`. Set `scale_matching` to `False` to use GIoU for both. The reported 48.2 AP<sup>s</sup> is for the existing checkpoint. Evaluation still uses the original SAFit metric.

Download the [RT-DETR-R50vd checkpoint pretrained on COCO + Objects365](https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_2x_coco_objects365_from_paddle.pth) into `weights/`. The conversion script copies the pretrained backbone into both streams and preserves the encoder and decoder parameters.

```bash
python tools/make_dual_init.py \
  --src weights/rtdetr_r50vd_2x_coco_objects365_from_paddle.pth \
  --out weights/rtdetr_r50vd_dual.pth

python tools/train.py -c configs/rgbt/rgbt_tiny_recon.yml \
  -t weights/rtdetr_r50vd_dual.pth --seed 0
```

The configuration uses 12 epochs, a batch size of 16 and a learning-rate decay at epoch 8. Training writes `best.pth` and the latest `checkpoint.pth` to `output/recon_rgbt_tiny/`. To resume an interrupted run, pass `-r output/recon_rgbt_tiny/checkpoint.pth` in place of the `-t` argument.

## Citation

[Download the BibTeX entry](docs/assets/RECON.bib) or copy the [arXiv citation](https://arxiv.org/bibtex/2612.16106).

```bibtex
@misc{peng2026reconrecoverandconvertnetworkrgbt,
  title={RECON: A Recover-and-Convert Network for RGBT Tiny Object Detection},
  author={Peiran Peng and Zhenghao Hu and Shiqi Huang and Haolin Song and Runqin Xu and Pin Lv},
  year={2026},
  eprint={2612.16106},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.16106},
}
```

## Acknowledgments

RECON builds on [RT-DETR](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetr_pytorch). We thank the [RGBT-Tiny authors](https://github.com/XinyiYing/RGBT-Tiny) for the paired imagery and SAFit benchmark.
