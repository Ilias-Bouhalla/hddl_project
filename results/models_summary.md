# Récapitulatif des modèles évalués

Généré automatiquement depuis `src/models_list.py`, `results/ranks.csv` et `results/erf.csv` (**21 modèles** ImageNet-1K, évalués en `224×224` via `NormalizedModel`).

| Modèle | Source | Recette | Convolution | Noyaux | Prof. | Params (M) | RF théo. | ERF r50 | ERF r90 | Shape-Sens | Texture-Sens | Shape-Pref | Poids / URL |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `bagnet9` | bagnet | bagnet_official (SGD 90ep) | `pointwise_1x1` | 1x1 (+3x3 borné) | 50 | 15.69 | 9 | 2.3 | 3.7 | **0.0518** | 0.7196 | 0.067 | `https://bitbucket.org/wielandbrendel/bag-of-feature-pretrained-models/raw/249e8fa82c0913623a807d9d35eeab9da7dcc2a8/bagnet8-34f4ccd2.pth.tar` |
| `bagnet17` | bagnet | bagnet_official (SGD 90ep) | `pointwise_1x1` | 1x1 (+3x3 borné) | 50 | 16.21 | 17 | 4.6 | 7.1 | **0.0988** | 0.8033 | 0.110 | `https://bitbucket.org/wielandbrendel/bag-of-feature-pretrained-models/raw/249e8fa82c0913623a807d9d35eeab9da7dcc2a8/bagnet16-105524de.pth.tar` |
| `bagnet33` | bagnet | bagnet_official (SGD 90ep) | `pointwise_1x1` | 1x1 (+3x3 borné) | 50 | 18.31 | 33 | 9.8 | 14.2 | **0.2438** | 0.8026 | 0.233 | `https://bitbucket.org/wielandbrendel/bag-of-feature-pretrained-models/raw/249e8fa82c0913623a807d9d35eeab9da7dcc2a8/bagnet32-2ddd53ed.pth.tar` |
| `alexnet` | torchvision | IMAGENET1K_V1 (SGD 90ep) | `standard_dense` | 11x11, 5x5, 3x3 | 8 | 61.10 | 167 | 35.4 | 64.0 | **0.3619** | 0.5648 | 0.390 | `https://download.pytorch.org/models/alexnet-owt-7be5be79.pth` |
| `vgg11_bn` | torchvision | IMAGENET1K_V1 (SGD 90ep) | `standard_dense` | 3x3 | 11 | 132.86 | 150 | 28.1 | 50.2 | **0.4523** | 0.7358 | 0.381 | `https://download.pytorch.org/models/vgg11_bn-6002323d.pth` |
| `vgg16` | torchvision | IMAGENET1K_V1 (SGD 90ep) | `standard_dense` | 3x3 | 16 | 138.36 | 212 | 34.0 | 61.1 | **0.4776** | 0.6337 | 0.430 | `https://download.pytorch.org/models/vgg16-397923af.pth` |
| `vgg16_bn` | torchvision | IMAGENET1K_V1 (SGD 90ep) | `standard_dense` | 3x3 | 16 | 138.37 | 212 | 34.3 | 62.5 | **0.5535** | 0.6673 | 0.453 | `https://download.pytorch.org/models/vgg16_bn-6c64b313.pth` |
| `vgg19_bn` | torchvision | IMAGENET1K_V1 (SGD 90ep) | `standard_dense` | 3x3 | 19 | 143.68 | 268 | 39.2 | 73.2 | **0.6130** | 0.6161 | 0.499 | `https://download.pytorch.org/models/vgg19_bn-c79401a0.pth` |
| `resnet18` | torchvision | IMAGENET1K_V1 (SGD 90ep) | `standard_dense` | 3x3 (BasicBlock) | 18 | 11.69 | 435 | 64.8 | 102.5 | **0.5741** | 0.5675 | 0.503 | `https://download.pytorch.org/models/resnet18-f37072fd.pth` |
| `resnet34` | torchvision | IMAGENET1K_V1 (SGD 90ep) | `standard_dense` | 3x3 (BasicBlock) | 34 | 21.80 | 899 | 66.6 | 103.0 | **0.5680** | 0.5637 | 0.502 | `https://download.pytorch.org/models/resnet34-b627a593.pth` |
| `resnet50` | torchvision | IMAGENET1K_V1 (SGD 90ep) | `standard_dense` | 3x3 (Bottleneck) | 50 | 25.56 | 427 | 59.2 | 98.8 | **0.5630** | 0.5684 | 0.498 | `https://download.pytorch.org/models/resnet50-0676ba61.pth` |
| `resnet101` | torchvision | IMAGENET1K_V1 (SGD 90ep) | `standard_dense` | 3x3 (Bottleneck) | 101 | 44.55 | 971 | 59.1 | 100.4 | **0.6590** | 0.5303 | 0.554 | `https://download.pytorch.org/models/resnet101-63fe2227.pth` |
| `resnet152` | torchvision | IMAGENET1K_V1 (SGD 90ep) | `standard_dense` | 3x3 (Bottleneck) | 152 | 60.19 | 1451 | 60.7 | 101.3 | **0.6379** | 0.5180 | 0.552 | `https://download.pytorch.org/models/resnet152-394f9c45.pth` |
| `inception_v3` | torchvision | IMAGENET1K_V1 (RMSProp) | `factorized_asym` | 1x7/7x1, 1x3/3x1 | 48 | 27.16 | 1311 | 64.7 | 97.6 | **0.6762** | 0.4880 | 0.581 | `https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth` |
| `mobilenet_v2` | torchvision_direct | IMAGENET1K_V1 (SGD) | `depthwise_3x3` | 3x3 (DW separable) | 53 | 3.50 | — | 64.3 | 103.6 | **0.5006** | 0.6092 | 0.451 | `https://download.pytorch.org/models/mobilenet_v2-b0353104.pth` |
| `legacy_xception` | timm | TF classic IN-1K | `depthwise_3x3` | 3x3 (DW separable) | 71 | 22.86 | — | 66.3 | 101.1 | **0.5793** | 0.5423 | 0.517 | `hf://timm/legacy_xception.tf_in1k` |
| `mobilenetv3_large_100.ra_in1k` | timm | timm RA (RandAugment + RMSProp) | `depthwise_3x3` | 3x3/5x5 (DW separable + SE) | 20 | 5.48 | — | 56.9 | 102.6 | **0.6526** | 0.6313 | 0.508 | `hf://timm/mobilenetv3_large_100.ra_in1k` |
| `resnet50.a1_in1k` | timm | timm A1 (LAMB 600ep BCE+RA+Mixup) | `standard_dense` | 3x3 (Bottleneck) | 50 | 25.56 | 427 | 55.7 | 95.0 | **0.7846** | 0.6869 | 0.533 | `hf://timm/resnet50.a1_in1k` |
| `convnext_tiny.fb_in1k` | timm | ConvNeXt (AdamW 300ep RA+Mixup) | `depthwise_lk` | 7x7 (DW separable) | 28 | 28.59 | — | 60.0 | 103.1 | **0.8557** | 0.7132 | 0.545 | `hf://timm/convnext_tiny.fb_in1k` |
| `unireplknet_t` | local_ckpt | UniRepLKNet (AdamW 300ep RA+Mixup) | `depthwise_lk` | 13x13 (DW dilated-reparam) | 31 | 31.69 | — | 51.2 | 100.5 | **0.8780** | 0.6281 | 0.583 | `checkpoints/unireplknet_t_in1k_224_acc83.21.pth` |
| `replknet31b` | local_ckpt | RepLKNet (AdamW 300ep RA+Mixup) | `depthwise_lk` | 31x31 (DW reparam) | 31 | 79.86 | — | 60.3 | 103.1 | **0.8437** | 0.7211 | 0.539 | `checkpoints/RepLKNet-31B_ImageNet-1K_224.pth` |
