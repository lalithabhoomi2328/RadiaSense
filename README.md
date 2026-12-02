# RadiaSense
## Explainable Diagnostic Imaging Assistant for X-Ray & MRI

An educational research prototype for brain MRI classification and chest X-ray multi-label research. It includes CNN, ResNet18, VGG16, Vision Transformer (ViT-B/16), model evaluation, and Grad-CAM visual explanations.

**Medical safety:** This is not a medical device and must not be used to diagnose or treat patients. Predictions and heatmaps may be wrong.

### Repository structure
- `train_mri.py` — train/evaluate MRI classifier
- `train_xray.py` — train NIH ChestX-ray14 multi-label classifier
- `app.py` — Streamlit MRI upload and Grad-CAM demo
- `src/models.py` — CNN, ResNet18, VGG16, ViT models
- `src/data_utils.py` — MRI data loading and preprocessing
- `src/gradcam.py` — Grad-CAM visualization
- `TECHNICAL_REPORT.md` — methodology and limitations

### Brain MRI dataset
Download: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Extract to:
```
data/brain_mri/
  Training/{glioma,meningioma,notumor,pituitary}/
  Testing/{glioma,meningioma,notumor,pituitary}/
```
The dataset version used during development had 5,712 training and 1,311 testing images. Counts may vary by version.

### Chest X-ray dataset
NIH ChestX-ray14: https://nihcc.app.box.com/v/ChestXray-NIHCC
Download the image archives and `Data_Entry_2017.csv`. Put the CSV at `data/chest_xray/Data_Entry_2017.csv` and extracted images under `data/chest_xray/images/`. Dataset is not bundled because of its size and source terms.

### Install
```
pip install -r requirements.txt
```

### Train MRI
```
python train_mri.py --data_dir data/brain_mri --model cnn --epochs 5 --batch_size 16
```
Other supported choices: `resnet18`, `vgg16`, `vit_b_16`.
For faster training, use a GPU runtime when available. Pretrained torchvision weights may require an internet connection on first use.

### Train Chest X-ray
```
python train_xray.py --data_dir data/chest_xray --epochs 3 --batch_size 16
```
This is a separate 14-label multi-label model because NIH X-ray labels differ from the four MRI classes.

### Run demo
After training an MRI model:
```
streamlit run app.py
```

### Results
Actual metrics are saved under `outputs/`. Do not invent or copy accuracy values; report only results produced by your own run. Model weights and datasets are not included in the repository.
