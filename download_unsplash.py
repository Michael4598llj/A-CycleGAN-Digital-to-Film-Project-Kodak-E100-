import pandas as pd
import requests
import os
from concurrent.futures import ThreadPoolExecutor

METADATA_FILE = r"C:\Users\10446\Desktop\360 project\unsplash-research-dataset-lite-latest\photos.csv000"

SAVE_DIR = "dataset_unsplash_raw"

TARGET_COUNT = 1000
# =======================================================

def download_image(args):

    url, index = args
    save_path = os.path.join(SAVE_DIR, f"unsplash_{index}.jpg")
    
    if os.path.exists(save_path):
        return True

    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            with open(save_path, "wb") as f:
                f.write(response.content)
            return True
    except Exception as e:
        pass
    return False

def main():

    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)
    
    try:
        df = pd.read_csv(METADATA_FILE, sep='\t', header=0, nrows=TARGET_COUNT * 2)
        
        url_col = 'photo_image_url'
        
        if url_col not in df.columns:
            print(f"Error, cannot find'{url_col}' column！")
            print("column", df.columns.tolist())
            return

        urls = df[url_col].dropna().tolist()

        tasks = []
        for i, url in enumerate(urls):
            if i >= TARGET_COUNT:
                break
            tasks.append((url, i))

        success_count = 0
        
        with ThreadPoolExecutor(max_workers=10) as executor:

            results = executor.map(download_image, tasks)
            
            for i, result in enumerate(results):
                if result:
                    success_count += 1
                
                if (i + 1) % 50 == 0:
                    print(f" {i + 1} Processed，Successful downloaded {success_count}")

        print("\n" + "="*30)
        print(f"Done!")
        print(f"Total {success_count} Downloaded")
        print(f"{os.path.abspath(SAVE_DIR)}")
        print("="*30)

    except FileNotFoundError:
        print(f"Error, can't find {METADATA_FILE}")
    except Exception as e:
        print(f"Error{e}")

if __name__ == "__main__":
    try:
        import pandas
    except ImportError:
        os.system("py -m pip install pandas")

    main()