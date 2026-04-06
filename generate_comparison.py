import os
import glob
import random
import numpy as np
from PIL import Image
from skimage import io
from skimage.exposure import match_histograms
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.utils as vutils
import matplotlib.pyplot as plt


class ResidualBlock(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
        )

    def forward(self, x):
        return x + self.block(x)


class ResNetGenerator(nn.Module):
    def __init__(self, input_channels=3, output_channels=3, num_residual_blocks=9):
        super().__init__()
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
        ]
        in_f = 64
        for _ in range(2):
            out_f = in_f * 2
            model += [nn.Conv2d(in_f, out_f, 3, stride=2, padding=1),
                      nn.InstanceNorm2d(out_f), nn.ReLU(inplace=True)]
            in_f = out_f
        for _ in range(num_residual_blocks):
            model += [ResidualBlock(in_f)]
        for _ in range(2):
            out_f = in_f // 2
            model += [nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                      nn.ReflectionPad2d(1), nn.Conv2d(in_f, out_f, 3),
                      nn.InstanceNorm2d(out_f), nn.ReLU(inplace=True)]
            in_f = out_f
        model += [nn.ReflectionPad2d(3), nn.Conv2d(64, output_channels, 7), nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


INPUT_DIR = 'test dataset'
MODEL_PATH = './final_results/G_AB_final.pth'
REF_DIR = os.path.join('final_dataset', 'trainB')
OUTPUT_DIR = './new_photo_results/comparisons_with_baseline'
IMG_SIZE = 256

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

generator = ResNetGenerator(num_residual_blocks=9).to(device)
generator.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
generator.eval()
print("CycleGAN model loaded.")

ref_files = [os.path.join(REF_DIR, f) for f in os.listdir(REF_DIR) if f.lower().endswith('.jpg')]
ref_images = [io.imread(f) for f in random.sample(ref_files, min(20, len(ref_files)))]
ref_stack = np.concatenate([img for img in ref_images], axis=0)
print(f"Loaded {len(ref_images)} reference film images for histogram matching.\n")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

image_files = sorted(glob.glob(os.path.join(INPUT_DIR, '*.jpg')),
                     key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))

print(f"Processing {len(image_files)} images...\n")

for idx, img_path in enumerate(image_files, 1):
    filename = os.path.basename(img_path)
    name = os.path.splitext(filename)[0]

    original_np = io.imread(img_path)

    baseline_np = match_histograms(original_np, ref_stack, channel_axis=-1)
    baseline_np = np.clip(baseline_np, 0, 255).astype(np.uint8)

    original_pil = Image.open(img_path).convert('RGB')
    input_tensor = transform(original_pil).unsqueeze(0).to(device)
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
        output_tensor = generator(input_tensor)
    cyclegan_np = output_tensor.squeeze(0).cpu().numpy()
    cyclegan_np = ((cyclegan_np * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    cyclegan_np = np.transpose(cyclegan_np, (1, 2, 0))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))

    axes[0].imshow(original_np)
    axes[0].set_title('Original Digital', fontsize=13, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(baseline_np)
    axes[1].set_title('Baseline\n(Histogram Matching)', fontsize=13, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(cyclegan_np)
    axes[2].set_title('CycleGAN\n(Ours)', fontsize=13, fontweight='bold', color='#2E86C1')
    axes[2].axis('off')

    plt.suptitle(f'Image {name}', fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, f'{name}_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
    plt.close()

    print(f"  [{idx:>2d}/{len(image_files)}] {filename} -> {name}_comparison.png")

print(f"\nDone! All comparisons saved to: {OUTPUT_DIR}/")
