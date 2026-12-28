# ASL Fingerspelling Classification

A comparative study of convolutional neural networks
for static American Sign Language (ASL) fingerspelling
recognition, focusing on dataset dependence,
cross-dataset generalization and predictive calibration.

## Research Questions

- How does architectural complexity affect recognition performance?
- Does ImageNet pretraining improve cross-dataset generalization?
- How reliable is evaluation on datasets containing visually similar
  and potentially dependent samples?
- Does predictive confidence remain informative under distribution shift?
- How sensitive are trained models to image preprocessing?

## Datasets

| Dataset | Evaluation classes | Available images used | Purpose |
|---|---:|---:|---|
| Sign Language MNIST | 24 | 34,627 | Training, validation and testing |
| ASL Alphabet Test | 24 | 720 | Cross-dataset evaluation |

The task is restricted to static fingerspelling.
Letters J and Z are excluded because they require movement.

### Data Sources

- [Sign Language MNIST](https://www.kaggle.com/datasets/datamunge/sign-language-mnist)
- [ASL Alphabet Test](https://www.kaggle.com/datasets/danrasband/asl-alphabet-test)

## Models

- **SmallVGG:** lightweight convolutional baseline trained from scratch.
- **ResNet18 Scratch:** randomly initialized residual network.
- **ResNet18 Transfer:** ImageNet-pretrained residual network
  with partial fine-tuning.

## Experimental Results

### Classification Performance

| Model | In-domain accuracy | Cross-dataset accuracy | Cross-dataset macro-F1 |
|---|---:|---:|---:|
| SmallVGG | 95.93% | 6.67% | 0.0535 |
| ResNet18 Scratch | 100% | 10.14% | 0.0835 |
| ResNet18 Transfer | 100% | 16.11% | 0.1455 |

![Generalization gap](results/figures/cross_dataset_generalization_gap.png)

### Main Findings

- Perceptual hash grouping prevents identical hash groups
  from crossing the training–validation boundary, but
  substantial visual similarity persists.
- Perfect in-domain classification does not translate
  into reliable recognition on another dataset.
- Transfer learning improves cross-dataset performance,
  although absolute recognition accuracy remains low.
- All models exhibit substantial overconfidence under
  distribution shift.
- Removing intermediate downsampling fails to restore
  recognition performance.
- Partial fine-tuning reduces training time relative
  to training ResNet18 from scratch.

### Predictive Calibration

| Model | In-domain ECE | Cross-dataset ECE |
|---|---:|---:|
| SmallVGG | 0.021925 | 0.777129 |
| ResNet18 Scratch | 0.000463 | 0.669212 |
| ResNet18 Transfer | 0.000339 | 0.395342 |

![Cross-dataset calibration](results/figures/cross_dataset_calibration.png)

### Preprocessing Sensitivity

| Model | Indirect resizing accuracy | Direct resizing accuracy |
|---|---:|---:|
| ResNet18 Scratch | 10.14% | 10.69% |
| ResNet18 Transfer | 16.11% | 13.47% |

Direct resizing preserves more spatial information
but changes the input representation relative to
the low-resolution images used during training.

![Preprocessing sensitivity](results/figures/cross_dataset_preprocessing_sensitivity.png)

## Notebook Workflow

| Notebook | Description |
|---|---|
| 00_project_setup | Project configuration |
| 01_data_exploration | Dataset exploration and integrity analysis |
| 02_data_preparation | Perceptual hash grouping and dataset partitioning |
| 03_smallvgg_baseline | Baseline CNN training and evaluation |
| 04_resnet18_from_scratch | Residual network training and evaluation |
| 05_resnet18_transfer_learning | Partial fine-tuning and evaluation |
| 06_model_comparison | Performance and computational cost comparison |
| 07_cross_dataset_generalization | Cross-dataset evaluation and preprocessing sensitivity |

## Project Structure

```text
asl-fingerspelling-classification/
├── 00_project_setup.ipynb
├── notebooks/
├── src/
├── data/
├── models/
├── results/
│   ├── figures/
│   └── tables/
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproducibility

The experiments were conducted using Python 3.11
and PyTorch on a CPU with eight computational threads
for the ResNet18 experiments.

Install the required dependencies:

```bash
pip install -r requirements.txt
```

A Jupyter environment is required to execute the notebooks.

Follow the notebook sequence, beginning with
project setup and dataset preparation.

Raw datasets, processed datasets and model checkpoints
are excluded from version control. Exported evaluation
tables and probability arrays support subsequent analysis
without repeating model inference.

## Limitations

The available data do not establish source-independent
or signer-independent partitioning.

Cross-dataset evaluation combines multiple sources of
distribution shift, including acquisition conditions,
background variability and image representation.

The experiments therefore cannot isolate the contribution
of each factor or establish which specific visual features
the models exploit.

The task is limited to static ASL fingerspelling and
does not address continuous sign language recognition,
temporal articulation or linguistic context.

## Future Directions

- Source-independent and signer-independent evaluation.
- Training on more diverse, higher-resolution photographs.
- Hand localization and background segmentation.
- Investigation of learned visual representations.
- Robust uncertainty estimation under distribution shift.

## License

- **Project code:** MIT License.
- **Sign Language MNIST:** CC0 1.0 Universal.
- **ASL Alphabet Test:** CC0 1.0 Universal.

The MIT License applies to the project code.
The original datasets retain their respective licenses.

Raw datasets and model checkpoints are not distributed
with this repository.

[CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)

## Academic Context

This project was developed as part of the Neural Networks
for Imaging course within the Second-Level Master's
programme in Data Analytics – AI and Social Data
at Roma Tre University (academic year 2026–2027).
