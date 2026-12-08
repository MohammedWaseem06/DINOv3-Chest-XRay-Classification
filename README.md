# DINOv3-Based Prototype-Assisted Semi-Supervised Learning for Multi-Class Chest X-Ray Classification

## Overview
This research project explores four-class chest X-ray image classification using a pretrained **DINOv3 ViT-Small Patch16** feature extractor and a prototype-assisted semi-supervised learning framework named **FAM_GALNet_V2**.

The four target classes are:
- COVID-19
- Normal
- Pneumonia
- Tuberculosis

> **Research-use notice:** This repository is an academic research prototype. It is not a medical device and must not be used to diagnose, screen, or make treatment decisions for patients. Predictions require validation by qualified medical professionals and independent clinical evaluation.

## Proposed Method
The notebook combines the following components:
- Pretrained DINOv3 ViT-Small Patch16 for feature extraction.
- A lightweight FAM_GALNet_V2 classifier.
- MLP classifier layers with LayerNorm, GELU, and Dropout.
- K-Means prototype learning (3 prototypes per class).
- EMA teacher-student semi-supervised learning.
- Confidence-based pseudo-labelling (configured threshold: 0.90).
- Feature-level consistency learning.

## Experimental Setup
The documented final experiment uses:
- 20% labelled training data.
- 80% unlabelled training data.
- 1,007 labelled training images.
- 4,030 unlabelled training images.
- 1,025 validation images.
- 1,030 test images.

The notebook also contains setup for a 30% labelled-data experiment.

## Reported Results
The notebook's research summary records these test results:

| Metric | Reported result |
|---|---:|
| Accuracy | 94.37% |
| Macro Precision | 93.71% |
| Macro Recall | 93.89% |
| Macro F1-score | 93.70% |
| Weighted F1-score | 94.44% |
| Macro ROC-AUC | 99.16% |

### Comparison recorded in the notebook

| Metric | Reference paper: FreeMatch (20%) | FAM_GALNet_V2 (20%) |
|---|---:|---:|
| Accuracy | 93.00% | 94.37% |
| Precision | 93.00% | 93.71% |
| Recall | 93.00% | 93.89% |
| F1-score | 92.00% | 93.70% |

These are the values recorded in the notebook. Differences in datasets, splits, and evaluation protocols mean that the comparison should not be interpreted as proof of general superiority.

## Repository Contents
- `DINOv3_Chest_XRay_Classification.ipynb` — original Google Colab notebook.
- `DINOv3_Chest_XRay_Classification.py` — Python export of the notebook cells.
- `project_summary.txt` — short plain-text project summary.
- `requirements.txt` — main Python dependencies.

## Dataset
The notebook downloads the dataset through `kagglehub` using the dataset identifier:

`jtiptj/chest-xray-pneumoniacovid19tuberculosis`

You may need to configure Kaggle access in your runtime. Follow the dataset provider's terms and conditions. Do not commit private, identifiable, or otherwise restricted medical data to this repository.

## Running the Notebook
1. Open the `.ipynb` file in Google Colab.
2. Configure access to Google Drive and Kaggle as required by the notebook.
3. Run the cells in order, from project setup through evaluation.
4. Ensure the expected dataset and output folders are available.
5. The final inference cell loads the trained checkpoint from Google Drive. Train the model first or update the checkpoint path to a checkpoint you are authorized to use.

The notebook currently contains Google Colab-specific paths and Drive mounting code. These paths may need adjustment outside Colab.

## Reproducibility and Limitations
- The notebook sets random seeds for Python, NumPy, and PyTorch.
- Patient-level separation is documented as verified only for the Pneumonia class; this limitation should be considered when interpreting results.
- External validation and multiple independent training runs are recommended.
- Reported metrics should be reproduced in a clean environment before being used in publications or presentations.

## License
No license has been specified yet. Add a suitable license only after confirming that you have the rights to distribute the code and any included materials.
