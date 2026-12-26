# MotionMind — Video Action Recognition

MotionMind is a video-understanding project for clip-level human action recognition. It samples a fixed number of frames from each video, extracts spatial features with a CNN, and models temporal order with an LSTM.

## Current scope

- UCF101-style class-folder video dataset
- No-download synthetic QUICK_DEMO for validating the training pipeline
- FULL_UCF101 training using the repository's ResNet-18 frame encoder + LSTM
- Video-level train/validation/test split generation
- Accuracy, macro F1, and per-class evaluation
- Streamlit video-upload prototype

The quick demo uses artificial moving shapes. It checks that video creation/decoding, frame sampling, model training, evaluation, and artifact export work. Its metrics are **not** human action-recognition results, and its checkpoint is not compatible with the Streamlit ResNet-18 model.

## Colab notebook

[Open MotionMind training notebook directly in Google Colab](https://colab.research.google.com/github/Snehal1808/MotionMind/blob/main/notebooks/01_motionmind_training.ipynb)

The notebook has two modes:

| Mode | Dataset download | Model | Intended use |
|---|---|---|---|
| QUICK_DEMO | Not required | Lightweight CNN-LSTM | Pipeline smoke test |
| FULL_UCF101 | UCF101 required | ResNet-18 + LSTM from motionmind/model.py | Real action-recognition training |

Start with QUICK_DEMO. When ready, place UCF101 in Google Drive at MyDrive/datasets/UCF-101, change RUN_MODE to FULL_UCF101, and run all cells. The full-training checkpoint uses the same model architecture and state-dict format expected by app.py.

## Environment

Python 3.10+ recommended.

```bash
pip install -r requirements.txt
```

## Dataset

Download UCF101 from the [official UCF101 page](https://www.crcv.ucf.edu/data/UCF101.php) and extract it with one folder per action class:

```
UCF-101/
  ApplyEyeMakeup/
    v_ApplyEyeMakeup_g01_c01.avi
  ...
```

Do not commit datasets or trained weights to GitHub.

## Streamlit prototype

After running FULL_UCF101, copy the contents of MyDrive/MotionMind_artifacts into the repository's artifacts/ directory, then run:

```bash
streamlit run app.py
```

The app accepts MP4, AVI, MOV, and MKV uploads and reports the top action predictions. Confidence scores are not calibrated probabilities.

## Model and evaluation

The full model samples 16 frames by default at 112×112 resolution. A ResNet-18 encodes each frame; an LSTM aggregates temporal features; a linear head predicts the action class.

The notebook's random per-class split is a development split, not the official UCF101 evaluation protocol. For research-quality claims, use official UCF101 split files, multiple seeds, per-class metrics, and checks for related-clip leakage.

## Limitations

- Predicts one dominant action for an uploaded clip.
- Not a multi-person tracker or temporal action detector.
- Long videos are uniformly sampled to a fixed number of frames.
- Synthetic QUICK_DEMO results must never be presented as real action-recognition performance.
