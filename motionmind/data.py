import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

def sample_video_frames(path, num_frames=16, size=112):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"No readable frames: {path}")
    indices = np.linspace(0, max(total - 1, 0), num_frames).astype(int)
    frames, last = [], None
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
            last = frame
        if last is None:
            last = np.zeros((size, size, 3), dtype=np.uint8)
        frames.append(last.copy())
    cap.release()
    arr = np.asarray(frames, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()

class VideoPathDataset(Dataset):
    def __init__(self, dataframe, num_frames=16, size=112):
        self.df = dataframe.reset_index(drop=True)
        self.num_frames, self.size = num_frames, size
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        clip = sample_video_frames(row.path, self.num_frames, self.size)
        return clip, int(row.label)
