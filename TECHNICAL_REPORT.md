# RadiaSense – Technical Report

## Abstract
RadiaSense is an educational explainable-AI prototype for image-classification research using brain MRI and chest X-ray datasets. It combines deep-learning models with Grad-CAM visual explanations.

## Objectives
1. Classify brain MRI images into glioma, meningioma, no-tumor and pituitary dataset categories.
2. Provide CNN, ResNet18, VGG16 and Vision Transformer model options.
3. Support a separate multi-label chest X-ray pipeline using NIH ChestX-ray14 labels.
4. Evaluate models using test metrics and a confusion matrix / per-label AUC.
5. Generate Grad-CAM heatmaps to visualize influential image regions.

## Methodology
### MRI
Images are resized to 224x224, converted to tensors and normalized. Training and testing directories are loaded using ImageFolder. A selected architecture is trained with cross-entropy loss and Adam optimization. Test accuracy, classification report and confusion matrix are saved.

### Chest X-ray
NIH ChestX-ray14 is a multi-label dataset. The provided script maps the 14 finding labels to binary targets and trains a ResNet18 using binary cross-entropy. It uses a reproducible subset of up to 10,000 metadata rows for a manageable initial experiment. The corresponding image files are required.

### Explainability
Grad-CAM produces a heatmap showing regions that influenced a selected model output. It is an inspection aid, not lesion segmentation or proof of correctness.

## Evaluation
Actual MRI metrics are saved in `outputs/mri_metrics.json` and `outputs/mri_confusion_matrix.png`. Chest X-ray per-label AUC values are saved in `outputs/xray_auc.json`. No accuracy or AUC values are pre-filled; report only values produced by an actual run.

## Limitations and safety
Dataset labels may be noisy. Models trained on a limited dataset may not generalize to other hospitals, scanners or populations. Grad-CAM can be misleading. The MRI and X-ray pipelines are separate because their labels differ. This is not clinically validated and must never be used for patient care.

## Conclusion
RadiaSense demonstrates a reproducible educational workflow for medical image classification and visual explanation. Future work should include patient-level splits, external validation, clinician review, calibration and bias analysis.
