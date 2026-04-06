from PIL import Image
import os
import glob

INPUT_DIR = 'test dataset'
OUTPUT_DIR = 'test dataset'
TARGET_SIZE = 256

image_files = sorted(glob.glob(os.path.join(INPUT_DIR, '*.*')))
image_files = [f for f in image_files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff'))]

print(f"Found {len(image_files)} images in '{INPUT_DIR}'")

for idx, img_path in enumerate(image_files, 1):
    img = Image.open(img_path).convert('RGB')
    w, h = img.size

    crop_size = min(w, h)
    left = (w - crop_size) // 2
    top  = (h - crop_size) // 2
    img_cropped = img.crop((left, top, left + crop_size, top + crop_size))

    img_resized = img_cropped.resize((TARGET_SIZE, TARGET_SIZE), Image.Resampling.LANCZOS)

    out_path = os.path.join(OUTPUT_DIR, f"{idx}.jpg")
    img_resized.save(out_path, quality=95)
    print(f"  [{idx:>2d}/50] {os.path.basename(img_path)} ({w}x{h}) -> {idx}.jpg (256x256)")

for old_file in image_files:
    basename = os.path.basename(old_file)
    if not basename.split('.')[0].isdigit():
        os.remove(old_file)

print(f"\nDone! {len(image_files)} images renamed to 1-{len(image_files)}.jpg and center-cropped to 256x256")
