import torch
import torch.nn as nn
import os
import glob
import argparse
import time
from PIL import Image
import torchvision.transforms as transforms
import torchvision.utils as vutils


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
            model += [
                nn.Conv2d(in_f, out_f, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_f),
                nn.ReLU(inplace=True),
            ]
            in_f = out_f

        for _ in range(num_residual_blocks):
            model += [ResidualBlock(in_f)]

        for _ in range(2):
            out_f = in_f // 2
            model += [
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.ReflectionPad2d(1),
                nn.Conv2d(in_f, out_f, 3),
                nn.InstanceNorm2d(out_f),
                nn.ReLU(inplace=True),
            ]
            in_f = out_f

        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_channels, 7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


def load_generator(model_path, device):
    generator = ResNetGenerator(num_residual_blocks=9).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    generator.load_state_dict(state_dict)
    generator.eval()
    print(f"Model loaded: {model_path}")
    print(f"Parameters: {sum(p.numel() for p in generator.parameters()):,}\n")
    return generator


def get_image_paths(input_dir):
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp', '*.tiff']
    paths = []
    for ext in extensions:
        paths.extend(glob.glob(os.path.join(input_dir, ext)))
        paths.extend(glob.glob(os.path.join(input_dir, ext.upper())))
    return sorted(set(paths))


def process_single_image(img_path, generator, transform, device):
    img = Image.open(img_path).convert('RGB')
    original_size = img.size

    input_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
        output_tensor = generator(input_tensor)

    input_vis  = torch.clamp((input_tensor  + 1.0) / 2.0, 0.0, 1.0)
    output_vis = torch.clamp((output_tensor + 1.0) / 2.0, 0.0, 1.0)

    return input_vis.cpu(), output_vis.cpu(), original_size


def main():
    parser = argparse.ArgumentParser(
        description='CycleGAN Inference: Digital to Kodak E100 Film'
    )
    parser.add_argument('--input_dir',   type=str, required=True,
                        help='Folder containing photos to convert')
    parser.add_argument('--model_path',  type=str,
                        default='./final_results/G_AB_final.pth',
                        help='Path to G_AB model weights (.pth)')
    parser.add_argument('--output_dir',  type=str, default='./new_photo_results',
                        help='Output directory')
    parser.add_argument('--img_size',    type=int, default=256,
                        help='Inference resolution (default: 256)')
    parser.add_argument('--save_comparison', action='store_true', default=True,
                        help='Save side-by-side comparison images')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    comparison_dir = os.path.join(args.output_dir, 'comparisons')
    converted_dir  = os.path.join(args.output_dir, 'converted')
    os.makedirs(comparison_dir, exist_ok=True)
    os.makedirs(converted_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    generator = load_generator(args.model_path, device)

    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), Image.Resampling.LANCZOS),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    image_paths = get_image_paths(args.input_dir)
    if not image_paths:
        print(f"No images found in {args.input_dir}")
        return

    print(f"Found {len(image_paths)} images, processing...\n")
    print(f"{'='*55}")

    total_time = 0.0
    for idx, img_path in enumerate(image_paths, 1):
        filename = os.path.basename(img_path)
        name, ext = os.path.splitext(filename)

        t_start = time.time()
        original, converted, orig_size = process_single_image(
            img_path, generator, transform, device
        )
        t_elapsed = time.time() - t_start
        total_time += t_elapsed

        converted_path = os.path.join(converted_dir, f"{name}_film{ext}")
        vutils.save_image(converted, converted_path)

        if args.save_comparison:
            comparison = torch.cat([original, converted], dim=-1)
            comparison_path = os.path.join(comparison_dir, f"{name}_compare{ext}")
            vutils.save_image(comparison, comparison_path)

        print(f"  [{idx:>3d}/{len(image_paths)}] {filename:<30s} "
              f"({orig_size[0]}x{orig_size[1]}) -> {t_elapsed:.2f}s")

    print(f"{'='*55}")
    print(f"\nDone!")
    print(f"Total time: {total_time:.1f}s  |  Average: {total_time/len(image_paths):.2f}s/image")
    print(f"Converted:    {converted_dir}/")
    print(f"Comparisons:  {comparison_dir}/")


if __name__ == '__main__':
    main()
