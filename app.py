import json
from pathlib import Path
import streamlit as st
import torch
import tempfile
from motionmind.data import sample_video_frames
from motionmind.model import CNNLSTM

st.set_page_config(page_title="MotionMind", page_icon="🎬", layout="wide")
st.title("MotionMind — Video Action Recognition")
st.caption("CNN-LSTM baseline for clip-level human action classification.")
artifact_dir=Path("artifacts")
model_path=artifact_dir/"best_model.pt"
labels_path=artifact_dir/"labels.json"

@st.cache_resource
def load_model(model_path_str, labels_path_str):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt=torch.load(model_path_str,map_location=device)
    labels=json.loads(Path(labels_path_str).read_text())
    model=CNNLSTM(len(labels),pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, labels, device, ckpt

if not model_path.exists() or not labels_path.exists():
    st.warning("Model artifacts not found. Train in Colab and place best_model.pt and labels.json inside ./artifacts/.")
    st.stop()

model, labels, device, ckpt=load_model(str(model_path),str(labels_path))
uploaded=st.file_uploader("Upload a video",type=["mp4","avi","mov","mkv"])
if uploaded:
    st.video(uploaded)
    if st.button("Analyze video",type="primary"):
        suffix=Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer()); video_path=tmp.name
        try:
            clip=sample_video_frames(video_path,ckpt["frames"],ckpt["size"]).unsqueeze(0).to(device)
            with torch.inference_mode():
                probs=torch.softmax(model(clip),dim=1)[0].cpu()
            values, indices=torch.topk(probs,min(5,len(labels)))
            st.subheader("Predicted actions")
            for value,index in zip(values.tolist(),indices.tolist()):
                st.write(f"**{labels[index]}** — {value*100:.2f}%")
                st.progress(float(value))
            st.caption("Scores are model confidence estimates, not calibrated probabilities.")
        except Exception as exc:
            st.error(f"Could not process video: {exc}")
