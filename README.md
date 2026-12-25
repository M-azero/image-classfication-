# Cat vs. Dog Image Classification

A cat/dog image classifier built with PyTorch by fine-tuning a ResNet-18 that was pretrained on ImageNet.

![Sample predictions](predictions.png)

## Files

| File | Purpose |
| --- | --- |
| `model.py` | Trains the model and saves the best checkpoint (heavily commented) |
| `predict.py` | Labels images and saves a grid of results to `predictions.png` |
| `cat_dog_resnet18.pth` | Trained weights, so you can predict without training |
| `requirements.txt` | Python dependencies |

## Setup

```bash
git clone https://github.com/M-azero/image-classfication-.git
cd image-classfication-
pip install -r requirements.txt
```

A CUDA GPU is used if available; otherwise everything runs on the CPU.

## Dataset

The images are not included in this repository. Download them from Kaggle:
[Cats and Dogs image classification](https://www.kaggle.com/datasets/samuelcortinhas/cats-and-dogs-image-classification) (697 images, about 68 MB).

Extract the archive so the folders look like this:

```
cat-dog/
├── train/
│   ├── cats/    279 images
│   └── dogs/    278 images
└── test/
    ├── cats/
    └── dogs/
```

## Usage

Predict on your own images (files or folders):

```bash
python predict.py path/to/image.jpg
python predict.py cat-dog/test/cats cat-dog/test/dogs
```

With no arguments, `predict.py` reads images placed directly in `cat-dog/test/`. The grid shows up to 10 images, chosen at random if there are more.

Train from scratch (needs the dataset, and overwrites `cat_dog_resnet18.pth`):

```bash
python model.py
```

## Method

- **Model:** ResNet-18 with a new 2-class output layer. Only the last stage (`layer4`) and the new layer are trained.
- **Data split:** 80% of `train/` for training, 20% (111 images) for validation.
- **Augmentation:** random crop, flip, rotation, colour jitter and random erasing.
- **Training:** AdamW, learning rate 1e-5 with cosine annealing, batch size 16, 30 epochs. The epoch with the lowest validation loss is saved.

## Results

The included checkpoint (epoch 19) gets **98.6% accuracy on the test set** (138 of 140 images), which was not used for training or for choosing the checkpoint.

| Test images | Correct | Accuracy |
| --- | --- | --- |
| Cats | 68 / 70 | 97.1% |
| Dogs | 70 / 70 | 100% |
| **Total** | **138 / 140** | **98.6%** |

Both mistakes were cats labelled as dogs (`cat_113.jpg` and `cat_116.jpg`).

On the validation set it got 111/111 correct with a loss of 0.0256, but that set was also used to pick the checkpoint, so the test result is the fairer measure.

## References

- Dataset: Samuel Cortinhas, [Cats and Dogs image classification](https://www.kaggle.com/datasets/samuelcortinhas/cats-and-dogs-image-classification), Kaggle, 2022. License: CC0 (public domain).
- Tutorial: [Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html), PyTorch.
- Model: K. He, X. Zhang, S. Ren, J. Sun, [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), CVPR 2016.
- Pretrained weights: [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), trained on [ImageNet](https://www.image-net.org/).
