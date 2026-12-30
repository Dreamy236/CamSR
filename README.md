## CamSR

This repository contains the official implementation of **CamSR**, a collaborative network of attention and Mamba for lightweight image super-resolution. The code retains the BasicSR training framework, with the network and training wrapper implemented as `CamSR` and `CamSRModel`.

## Environment

CamSR relies on the `mamba-ssm` selective-scan CUDA extension; production training and inference require a CUDA-capable GPU. Following are our experimental environment configurations. It may work with other versions.

- Ubuntu 22.04
- Python 3.10
- CUDA 11.8
- PyTorch 2.3.1 + cu118

## Data Preparation

We use DIV2K + Flickr2K (DF2K) as the training set, and Set5, Set14, BSD100, Urban100, and Manga109 as the standard testing sets. For details on dataset preparation and directory organization, please refer to the [MambaIR](https://github.com/csguoh/MambaIR) repository.

Place the datasets under the `dataset/` directory with the following layout (example):

```
dataset/
├── DF2K/
│   ├── HR/
│   ├── LR_bicubic/
│   │   ├── X2/
│   │   ├── X3/
│   │   └── X4/
├── SR/
│   ├── Set5/
│   ├── Set14/
│   ├── BSD100/
│   ├── Urban100/
│   └── Manga109/
```

LR and HR filenames must match, and each HR image should be the corresponding scale factor times the LR size. You may need to adjust the dataset paths in the YAML configuration files under `options/train/` and `options/test/` according to your local directory structure.

## Training

Run the following command from the repository root:

```bash
python basicsr/train.py -opt options/train/train_CamSR_x2.yml
```

Training checkpoints and logs are saved under the `experiments/` and `tb_logger/` directory, following the structure defined in the configuration file.

**Optional:** Resume an interrupted training run:

```bash
python basicsr/train.py -opt options/train/train_CAMSR_x2.yml --auto_resume
```

## Testing

After training, set the `path.pretrain_network_g` field and the test dataset paths in `options/test/test_CamSR_x2.yml`, then run:

```bash
python basicsr/test.py -opt options/test/test_CamSR_x2.yml
```

Test results (PSNR/SSIM) are saved under the `results/` directory, following the settings in the YAML file.

---

## Acknowledgements

The training framework is based on [BasicSR](https://github.com/xinntao/BasicSR). Environment configuration and dataset organization reference [MambaIR](https://github.com/csguoh/MambaIR). We thank the authors of both projects for their open-source contributions.
