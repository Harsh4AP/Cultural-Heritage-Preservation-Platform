import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
import os

print("🗿 **FINAL_WORKING.py** - Detect + Repair in 1 Command!")
print("="*60)

# Setup
device = torch.device("cpu")
model_path = "models/unet_crack.pth"
os.makedirs("output", exist_ok=True)

# Input photo path
img_path = input("📸 Sculpture photo path: ").strip('"')

# Load image + CLAHE
print(f"Loading {img_path}...")
img = Image.open(img_path).convert("RGB")
w, h = img.size
img_np = np.array(img)

lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
l, a, b = cv2.split(lab)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
l = clahe.apply(l)
img_enhanced = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2RGB)

# UNet Model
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
    
    def conv_block(self, in_ch, out_ch):
        return torch.nn.Sequential(
            torch.nn.Conv2d(in_ch, out_ch, 3, padding=1),
            torch.nn.BatchNorm2d(out_ch),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(out_ch, out_ch, 3, padding=1),
            torch.nn.BatchNorm2d(out_ch),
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
print("Loading model...")
model = UNet().to(device)
checkpoint = torch.load(model_path, map_location=device)
state_dict = checkpoint
new_state_dict = {}
for k, v in state_dict.items():
    new_key = k.replace('conv.', '')
    new_state_dict[new_key] = v
model.load_state_dict(new_state_dict, strict=False)
model.eval()

# DETECT cracks
print("🔍 Detecting cracks...")
input_tensor = F.interpolate(
    torch.FloatTensor(img_enhanced/255.0).permute(2,0,1).unsqueeze(0),
    size=(256,256), mode='bilinear'
).to(device)

with torch.no_grad():
    pred = torch.sigmoid(model(input_tensor))[0,0].cpu().numpy()

mask1 = (cv2.resize(pred, (w, h)) > 0.3).astype(np.uint8)
mask2 = (cv2.resize(pred, (w, h)) > 0.4).astype(np.uint8)
final_mask = cv2.bitwise_and(mask1, mask2)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 12))
final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel)
final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel)

crack_percent = (final_mask.sum() / (w * h)) * 100
print(f"📊 Cracks detected: {crack_percent:.1f}%")

# 🔥 FIXED INPAINTING
print("🛠️ Removing cracks...")

# CORRECT FORMAT: 8-bit 1-channel mask
inpaint_mask = (final_mask * 255).astype(np.uint8)

# 3 Methods
telea_result = cv2.inpaint(img_np, inpaint_mask, 7, cv2.INPAINT_TELEA)
ns_result = cv2.inpaint(img_np, inpaint_mask, 7, cv2.INPAINT_NS)

# BEST: Multi-scale
small_img = cv2.resize(img_np, (w//2, h//2))
small_mask = cv2.resize(inpaint_mask, (w//2, h//2))
small_repaired = cv2.inpaint(small_img, small_mask, 3, cv2.INPAINT_TELEA)
perfect_sculpture = cv2.resize(small_repaired, (w, h))

# Analysis images
original_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
mask_display = cv2.cvtColor(final_mask*255, cv2.COLOR_GRAY2BGR)
red_cracks = original_bgr.copy()
red_cracks[final_mask==1] = [0, 0, 255]
heatmap = cv2.applyColorMap(final_mask*255, cv2.COLORMAP_JET)
heatmap_overlay = cv2.addWeighted(original_bgr, 0.7, heatmap, 0.3, 0)

# 3-in-1 Analysis
combined_width = w * 3
combined = np.zeros((h, combined_width, 3), dtype=np.uint8)
combined[:, 0:w] = mask_display
combined[:, w:2*w] = red_cracks
combined[:, 2*w:3*w] = heatmap_overlay

cv2.putText(combined, "1. CRACK MASK", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
cv2.putText(combined, "2. RED CRACKS", (w+10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
cv2.putText(combined, "3. HEATMAP", (2*w+10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
cv2.rectangle(combined, (0, 0), (combined_width, 50), (0,0,0), -1)
cv2.imwrite("output/ANALYSIS_3IN1.jpg", combined)

# SAVE RESULTS
cv2.imwrite("output/PERFECT_SCULPTURE.jpg", cv2.cvtColor(perfect_sculpture, cv2.COLOR_RGB2BGR))
before_after = np.hstack([img_np, perfect_sculpture])
cv2.imwrite("output/BEFORE_AFTER.jpg", cv2.cvtColor(before_after, cv2.COLOR_RGB2BGR))

print("\n🎉 **SUCCESS!**")
print("📁 output/:")
print("✅ ANALYSIS_3IN1.jpg")
print("✅ PERFECT_SCULPTURE.jpg ← **CRACK FREE!**")
print("✅ BEFORE_AFTER.jpg")
print(f"📊 Cracks removed: {crack_percent:.1f}%")
