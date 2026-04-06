import os
import random
import numpy as np
import matplotlib.pyplot as plt
from skimage import io
from skimage.exposure import match_histograms

def calc_rgb_means(img):
    return np.mean(img[:, :, 0]), np.mean(img[:, :, 1]), np.mean(img[:, :, 2])

def main():
    source_dir = os.path.join('final_dataset', 'trainA')
    ref_dir = os.path.join('final_dataset', 'trainB')
    out_dir = 'baseline_results'

    os.makedirs(out_dir, exist_ok=True)

    try:
        source_files = [f for f in os.listdir(source_dir) if f.lower().endswith('.jpg')]
        reference_files = [f for f in os.listdir(ref_dir) if f.lower().endswith('.jpg')]
    except FileNotFoundError:
        print("Directories not found.")
        return

    if not source_files or not reference_files:
        print("No .jpg files found.")
        return

    src_path = os.path.join(source_dir, random.choice(source_files))
    ref_path = os.path.join(ref_dir, random.choice(reference_files))

    src_img = io.imread(src_path)
    ref_img = io.imread(ref_path)

    if src_img.shape[-1] != 3 or ref_img.shape[-1] != 3:
        print("Images must be 3-channel RGB.")
        return

    matched_img = match_histograms(src_img, ref_img, channel_axis=-1)

    src_m = calc_rgb_means(src_img)
    ref_m = calc_rgb_means(ref_img)
    match_m = calc_rgb_means(matched_img)

    mae = sum(abs(m - r) for m, r in zip(match_m, ref_m)) / 3.0

    print("--- Quantitative Results ---")
    print(f"Source Means:    R={src_m[0]:.2f}, G={src_m[1]:.2f}, B={src_m[2]:.2f}")
    print(f"Reference Means: R={ref_m[0]:.2f}, G={ref_m[1]:.2f}, B={ref_m[2]:.2f}")
    print(f"Matched Means:   R={match_m[0]:.2f}, G={match_m[1]:.2f}, B={match_m[2]:.2f}")
    print(f"MAE (Matched vs Ref): {mae:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(src_img)
    axes[0].set_title('Source (Digital)')
    axes[0].axis('off')

    axes[1].imshow(ref_img)
    axes[1].set_title('Reference (E100 Film)')
    axes[1].axis('off')

    axes[2].imshow(matched_img)
    axes[2].set_title('Matched Result')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'baseline_comparison.png'), dpi=300, bbox_inches='tight')

if __name__ == '__main__':
    main()
