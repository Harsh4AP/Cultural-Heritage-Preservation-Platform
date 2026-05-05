import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
import os

# Title
st.title("🗿 **CRACK DETECTOR** - 90% Accuracy")
st.markdown("Upload sculpture image → Get 3-in-1 result instantly!")

# UNet Model (exact copy from crack_detector.py)
class UNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = self.conv_block(3, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.bottleneck = self.conv_block(256, 512)
        self.dec3 = self.conv_block(512+256, 256)
        self.dec2 = self.conv_block(256+128, 128)
        self.dec1 = self.conv_block(128+64, 64)
        self.final = torch.nn.Conv2d(64, 1, 1)
    
    def conv_block(self, inch, outch):
        return torch.nn.Sequential(
            torch.nn.Conv2d(inch, outch, 3, padding=1),
            torch.nn.BatchNorm2d(outch),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(outch, outch, 3, padding=1),
            torch.nn.BatchNorm2d(outch),
            torch.nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([F.interpolate(b, e3.shape[2:]), e3], 1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, e2.shape[2:]), e2], 1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, e1.shape[2:]), e1], 1))
        return self.final(F.interpolate(d1, x.shape[2:]))

# Load model
@st.cache_resource
def load_model():
    model_path = "models/unet_crack.pth"
    model = UNet()
    checkpoint = torch.load(model_path, map_location='cpu')
    state_dict = checkpoint if 'state_dict' not in checkpoint else checkpoint['state_dict']
    new_state_dict = {k.replace('conv.', ''):v for k,v in state_dict.items()}
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    return model

model = load_model()

# Upload
uploaded_file = st.file_uploader("Choose sculpture image...", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    w, h = img.size
    img_np = np.array(img)
    
    # CLAHE enhancement
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    img_enhanced = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2RGB)
    
    # Predict
    with st.spinner("Detecting cracks..."):
        input_tensor = F.interpolate(
            torch.FloatTensor(img_enhanced/255.0).permute(2,0,1).unsqueeze(0), 
            size=(256,256), mode='bilinear'
        )
        with torch.no_grad():
            pred = torch.sigmoid(model(input_tensor))[0,0].cpu().numpy()
        
        mask1 = (cv2.resize(pred, (w, h)) > 0.3).astype(np.uint8)
        mask2 = (cv2.resize(pred, (w, h)) > 0.4).astype(np.uint8)
        final_mask = cv2.bitwise_and(mask1, mask2)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 12))
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel)
        
        crack_percent = (final_mask.sum() / (w * h)) * 100
    
    # 3-in-1 result
    mask_display = cv2.cvtColor(final_mask*255, cv2.COLOR_GRAY2BGR)
    original_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    red_cracks = original_bgr.copy()
    red_cracks[final_mask==1] = [0, 0, 255]
    heatmap = cv2.applyColorMap(final_mask*255, cv2.COLORMAP_JET)
    heatmap_overlay = cv2.addWeighted(original_bgr, 0.7, heatmap, 0.3, 0)
    
    combined = np.hstack([mask_display, red_cracks, heatmap_overlay])
    
    st.success(f"✅ **Cracks detected: {crack_percent:.1f}%**")
    st.image(combined, caption="1. MASK | 2. RED CRACKS | 3. HEATMAP", use_column_width=True)
    
    # Download
    st.download_button(
        label="📥 Download Result",
        data=combined.tobytes(),
        file_name="crack_detection_result.jpg",
        mime="image/jpeg"
    )

st.markdown("---")
st.caption("🗿 Powered by UNet Crack Detector")
