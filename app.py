import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

teacher = FeatureExtractor(pretrained=True).to(device).eval()
student = FeatureExtractor(pretrained=False).to(device)
student.load_state_dict(torch.load("student_bottle_ad.pth", map_location=device))
student.eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def inspect_bottle(image):
    img_pil = Image.fromarray(image).convert("RGB")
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
    orig_resized = cv2.resize(image, (224, 224))
    overlay = cv2.addWeighted(orig_resized, 0.55, heatmap, 0.45, 0)

    status = f"Anomaly Score: {score:.4f} | " + ("DEFECTIVE" if score > 0.5 else "GOOD")
    return overlay, status

gr.Interface(
    fn=inspect_bottle,
    inputs=gr.Image(type="numpy", label="Upload Bottle Image"),
    outputs=[gr.Image(label="Anomaly Heatmap"), gr.Textbox(label="Inspection Result")],
    title="Industrial AI Quality Inspector (Teacher-Student CNN)"
).launch()
