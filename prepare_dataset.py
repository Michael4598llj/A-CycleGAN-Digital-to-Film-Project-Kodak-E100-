import os
import random
import shutil
from PIL import Image
from tqdm import tqdm

UNSPLASH_PATH = r"C:\Users\10446\Desktop\360 project\dataset_unsplash_raw" 

FILM_PATH = r"C:\Users\10446\Desktop\360 project\dataset_e100_film"

OUTPUT_ROOT = "final_dataset"

def make_dirs():
    for sub in ['trainA', 'trainB', 'testA', 'testB']:
        path = os.path.join(OUTPUT_ROOT, sub)
        if not os.path.exists(path):
            os.makedirs(path)

def process_image(src_path, dst_path):
    try:
        with Image.open(src_path) as img:
            img = img.convert('RGB')
            w, h = img.size
            
            new_size = min(w, h)
            left = (w - new_size) / 2
            top = (h - new_size) / 2
            right = (w + new_size) / 2
            bottom = (h + new_size) / 2
            
            img_crop = img.crop((left, top, right, bottom))

            img_final = img_crop.resize((256, 256), Image.Resampling.LANCZOS)
            
            img_final.save(dst_path, quality=95)
            return True
    except Exception as e:
        # print(f"Error processing {src_path}: {e}")
        return False

def run_pipeline():
    make_dirs()
    
    all_unsplash = [os.path.join(UNSPLASH_PATH, f) for f in os.listdir(UNSPLASH_PATH) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    random.shuffle(all_unsplash)
    selected_unsplash = all_unsplash[:1200] 
    
    count_a = 0
    for i, src in enumerate(tqdm(selected_unsplash)):
        fname = f"digital_{i}.jpg"
        if i < 1000:
            dst = os.path.join(OUTPUT_ROOT, 'trainA', fname)
        else:
            dst = os.path.join(OUTPUT_ROOT, 'testA', fname)
            
        if process_image(src, dst):
            count_a += 1

    all_film = [os.path.join(FILM_PATH, f) for f in os.listdir(FILM_PATH) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    random.shuffle(all_film)
    
    count_b = 0
    for i, src in enumerate(tqdm(all_film)):
        fname = f"film_{i}.jpg"

        split_idx = int(len(all_film) * 0.9)
        
        if i < split_idx:
            dst = os.path.join(OUTPUT_ROOT, 'trainB', fname)
        else:
            dst = os.path.join(OUTPUT_ROOT, 'testB', fname)
            
        if process_image(src, dst):
            count_b += 1

    print("\n" + "="*30)
    print(f"Done: {OUTPUT_ROOT}")
    print(f"Train A (Digital): {len(os.listdir(os.path.join(OUTPUT_ROOT, 'trainA')))}")
    print(f"Train B (Film)   : {len(os.listdir(os.path.join(OUTPUT_ROOT, 'trainB')))}")
    print("="*30)

if __name__ == "__main__":
    run_pipeline()