import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from PIL import Image

st.set_page_config(page_title="Industrial AI Quality Inspector", layout="centered")
st.title("Industrial AI Quality Inspector")
st.caption("ResNet18 Teacher-Student Anomaly Detection & Pixel-Level Localization")

device = torch.device("cpu")

class FeatureExtractor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3

    def forward(self, x):
        x = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        return [f1, f2, f3]

@st.cache_resource
def load_models():
    teacher = FeatureExtractor(pretrained=True).to(device).eval()
    student = FeatureExtractor(pretrained=False).to(device)
    student.load_state_dict(torch.load("student_bottle_ad.pth", map_location=device))
    student.eval()
    return teacher, student

teacher, student = load_models()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

uploaded = st.file_uploader("Upload Bottle Image", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    img_pil = Image.open(uploaded).convert("RGB")
    img_np = np.array(img_pil)
    img_t = tf(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        t_feats = teacher(img_t)
        s_feats = student(img_t)
        amap = torch.zeros((1, 1, 224, 224), device=device)
        for tf_m, sf_m in zip(t_feats, s_feats):
            tf_n = F.normalize(tf_m, p=2, dim=1)
            sf_n = F.normalize(sf_m, p=2, dim=1)
            diff = torch.sum((tf_n - sf_n) ** 2, dim=1, keepdim=True)
            amap += F.interpolate(diff, size=(224, 224), mode="bilinear", align_corners=False)

    amap = gaussian_filter(amap.squeeze().cpu().numpy(), sigma=4)
    score = float(amap.max())

    amap_norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
    heatmap = cv2.applyColorMap(np.uint8(255 * amap_norm), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    orig_resized = cv2.resize(img_np, (224, 224))
    overlay = cv2.addWeighted(orig_resized, 0.55, heatmap, 0.45, 0)

    col1, col2 = st.columns(2)
    col1.image(orig_resized, caption="Input (224x224)", use_container_width=True)
    col2.image(overlay, caption="Anomaly Heatmap", use_container_width=True)

    status = "DEFECTIVE" if score > 0.5 else "GOOD"
    st.subheader(f"Result: {status} (Score: {score:.4f})")
