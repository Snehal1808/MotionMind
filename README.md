# MotionMind — Video Action Recognition

MotionMind is a research-oriented video understanding project. The initial baseline samples a fixed number of frames from each video, extracts spatial features with a CNN, and models temporal order with an LSTM.

## Current scope
- UCF101-style folder dataset (`data/UCF-101/<class_name>/*.avi`)
- Reproducible train/validation/test split generation
- CNN-LSTM baseline (ResNet-18 frame encoder + LSTM)
- Clip-level evaluation: accuracy, macro F1, confusion matrix
- Streamlit video upload prototype

This is a starter implementation, not a claim of state-of-the-art performance. The initial random split is video-level and stratified by class. For research-quality reporting, also evaluate using official UCF101 splits and avoid leakage between related clips.

## 1. Environment
Python 3.10+ recommended. Install:
```bash
pip install -r requirements.txt
```

## 2. Dataset
Download UCF101 from the [official UCF101 page](https://www.crcv.ucf.edu/data/UCF101.php). Arrange videos as:
```
data/UCF-101/
  ApplyEyeMakeup/
    v_ApplyEyeMakeup_g01_c01.avi
  ...
```
Do not commit the dataset or trained weights to GitHub. The Colab notebook includes setup and dataset checks.

## 3. Train
Open `notebooks/01_motionmind_training.ipynb` in Google Colab, select a GPU runtime, mount Drive, set `DATA_ROOT`, and run all cells. The notebook creates `artifacts/best_model.pt`, `artifacts/labels.json`, and evaluation outputs.

## 4. Streamlit prototype
After copying the artifacts into `artifacts/`:
```bash
streamlit run app.py
```
Set `MODEL_PATH` and `LABELS_PATH` in the sidebar if your paths differ.

## Model
The baseline samples `NUM_FRAMES` frames uniformly from each video. A pretrained ResNet-18 encodes each frame; an LSTM aggregates the sequence; a linear head predicts the action class. The ResNet is initialized with ImageNet weights. For a fair benchmark, record the exact split, seed, frame count, resolution, backbone and training settings.

## Metrics
Report accuracy and macro F1. Also inspect per-class precision/recall and confusion matrix. For stronger evaluation, run multiple seeds and official UCF101 splits. A single clip-level test score is not sufficient to claim generalization to unseen actors/scenes.

## Limitations
- The prototype predicts one dominant action per uploaded video.
- It is not a multi-person tracker, temporal action detector, or safety-critical system.
- Very long videos are sampled down to a fixed number of frames.
