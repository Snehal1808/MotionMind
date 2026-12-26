import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

class CNNLSTM(nn.Module):
    def __init__(self, num_classes, hidden_size=256, pretrained=True, freeze_backbone=False):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        self.frame_encoder = nn.Sequential(*list(backbone.children())[:-1])
        self.feature_dim = backbone.fc.in_features
        if freeze_backbone:
            for p in self.frame_encoder.parameters():
                p.requires_grad = False
        self.temporal = nn.LSTM(self.feature_dim, hidden_size, batch_first=True,
                                num_layers=1, bidirectional=False)
        self.dropout = nn.Dropout(0.35)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x: [batch, time, channels, height, width]
        b, t, c, h, w = x.shape
        x = x.reshape(b*t, c, h, w)
        feats = self.frame_encoder(x).flatten(1)
        feats = feats.reshape(b, t, self.feature_dim)
        seq, _ = self.temporal(feats)
        return self.classifier(self.dropout(seq[:, -1]))
