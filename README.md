# ReIB: Reversible Information Bottleneck for Unsupervised Semantic Segmentation

ReIB is an unsupervised semantic segmentation framework based on the **Reversible Information Bottleneck** principle. It leverages pretrained DINOv3 features and introduces a reconstruction-guided contrastive learning objective to learn compact yet reversible representations, enabling dense clustering without pixel-level annotations for training. Labels are used only for model selection and evaluation.

![Framework](Framework.png)

## Environment

**Python:** 3.12  
**CUDA:** 12.8

### Core Dependencies

| Package | Version |
|---|---|
| torch | 2.9.1+cu128 |
| torchvision | 0.24.1+cu128 |
| pytorch-lightning | 2.5.6 |
| hydra-core | 1.3.2 |
| omegaconf | 2.3.0 |
| optuna | 4.6.0 |
| numpy | 2.1.2 |
| scikit-learn | 1.7.2 |
| scipy | 1.15.3 |
| Pillow | 11.3.0 |
| seaborn | 0.13.2 |
| wandb | 0.23.0 |

### Installation

```bash
conda create -n ReIB python=3.12
conda activate ReIB
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install pytorch-lightning==2.5.6 hydra-core==1.3.2 omegaconf==2.3.0
pip install optuna numpy scikit-learn scipy Pillow seaborn wandb
```

## Pretrained Backbones

Download pretrained DINOv3 weights and place them under `../Pretrained_Models/`:

* **DINOv3-S** (ViT-S/16): [`dinov3_vits16_pretrain_lvd1689m-08c60483.pth`](https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQAYX3GOvRW-TqblUVXtEZF-AXRuz5w5JFLVEf-287QBcfI?e=XS9vRy)
* **DINOv3-B** (ViT-B/16): [`dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`](https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQDhyLd0zpL0QZUe39IYf_QFAbm_Uq-HwdoQJZbEauxd5cs?e=RYEI7Y)

## Training

Each dataset has its own configuration file and search script. Set the dataset path and the model paths in the configuration file first.

| Dataset | Configuration | Search script |
| :--- | :--- | :--- |
| **COCO-Stuff** | `configs/train_config.yml` (ViT-S/16) | `hyperparameter_search.py` |
| **Cityscapes** | `configs/train_config_cityscapes.yml` (ViT-B/16) | `hyperparameter_search_epoch.py` |
| **Potsdam-3** | `configs/train_config_potsdam.yml` (ViT-B/16) | `hyperparameter_search_potsdam.py` |

Training has two phases:

1. **Correlation loss only.** The segmentation head is trained with the correlation loss alone. Set `recon_loss_weight: 0` and `pretrained_seg: ~`.
2. **Joint training.** The restoration path is added, and the segmentation head, the centroids of the soft assignment, and the restorer are trained with both losses. Set `pretrained_seg` to the checkpoint of the first phase and restore `recon_loss_weight`.

Both phases use the same command:

```bash
python train_segmentation.py                                              # COCO-Stuff
python train_segmentation.py --config-name=train_config_cityscapes.yml    # Cityscapes
python train_segmentation.py --config-name=train_config_potsdam.yml       # Potsdam-3
```

The hyperparameters are searched with Optuna, with 100 trials per search by default (`--n_trials`):

```bash
python hyperparameter_search.py    # COCO-Stuff
```

### Loss weights

The paper writes the objective as `L_total = L_corr + λ · L_retr`. In the code, each term has its own coefficient: `stego_loss_weight` for `L_corr` and `recon_loss_weight` for `L_retr`.

The ratios `L_corr : L_retr` reported in the paper are ratios between the **values of the two losses after weighting**, not between the two coefficients. The weighted values are logged during training as `loss/stego_weighted` and `loss/recon_weighted`. For the COCO-Stuff ViT-S/16 model, `loss/stego_weighted : loss/recon_weighted` is about 3:1.

## Evaluation

| Dataset | Variant | Download Link |
| :--- | :--- | :--- |
| **COCO-Stuff** | Small | [Download Link](https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQAmotg1_dY7TZaNmGDqfZ12AWBeal-0oFoC2E2q1f-Ztts?e=BwKR1G) |
| | Base | To be added |
| **Cityscapes** | Small | [Download Link](https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQCScnTtTCJkTbwM--8H06EhAWY_-4DqpnjrHl5Z5UKVJNQ?e=sWFo8e) |
| | Base | [Download Link](https://entuedu-my.sharepoint.com/:u:/g/personal/haitian003_e_ntu_edu_sg/IQD1moSgGF9aQooctOt1xOCUAasRp3UJllT0PGAX6t1BXgw?e=Qg6V6M) |
| **Potsdam-3** | Base | To be added |

Set `model_paths` in `configs/eval_config.yml`, then run:

```bash
python eval_segmentation.py
```

The evaluation applies CRF refinement (`run_crf: True`). The mIoU logged during training, which also appears in the checkpoint file names, is computed without CRF.
