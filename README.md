# Transfer Learning for Car Model Classification

A computer vision project comparing how three training strategies affect learning on the Stanford Cars dataset. The task is fine-grained classification of 196 car model categories, using a common ResNet-18 architecture.

## Experiments

| Strategy | Initial weights | Trainable parameters |
| --- | --- | --- |
| From scratch | Random | All |
| Feature extraction | ImageNet | Classifier only |
| Fine-tuning | ImageNet | All |

I used an eight-epoch training budget, Adam, learning rate 0.001, batch size 16 and no additional augmentation. The dataset was split by class into approximately 80% training and 20% held-out evaluation images.

## Results

![Held-out accuracy comparison across eight epochs](accuracy_comparison.png)

| Strategy | Final held-out accuracy | Best held-out accuracy |
| --- | ---: | ---: |
| From scratch | 6.94% | 6.94% |
| Feature extraction | **73.99%** | **74.04%** |
| Fine-tuning | 31.80% | 31.80% |

Feature extraction achieved the highest accuracy within this specific budget. This is not a general claim that freezing the backbone is better than fine-tuning; the same learning rate and eight epochs may not be suitable for all strategies.

The original training script evaluates the held-out split each epoch and uses it to select the best checkpoint. Consequently, these are **held-out validation results**, not scores on an untouched final test set. Original batch-normalisation running statistics also update in training mode during feature extraction despite the frozen parameters.

The included JSON histories are from the original 2026 training runs. The models have not been retrained for this public repository.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python smoke_test.py
python plot_results.py
```

The smoke test checks all three model modes using synthetic images and random weights, without downloading a dataset or pretrained weights. The plot script can recreate the original aggregate learning curves from the included JSON histories.

For full training, acquire the Stanford Cars dataset separately under its applicable terms. The original source was [Stanford Cars on Kaggle](https://www.kaggle.com/datasets/eduardo4jesus/stanford-cars-dataset). The download helper prints its local path. Place the extracted archive in `archive/` with `car_devkit/devkit/cars_train_annos.mat` and `cars_train/cars_train/` present, or specify another path with `--archive`.

```bash
python prepare_dataset.py --archive archive
python run_experiments.py
python plot_results.py --results results
```

The preparation script defaults to all 196 classes and refuses to mix data with an existing nonempty output folder. For a smaller experiment, use `--max-classes 20` with a fresh output folder. After training, `predict_image_demo.py` can classify a local image using a trusted local checkpoint and the same class-folder mapping as training.

No dataset images, original annotations, trained weights or university submission files are included.
