import requests
from bs4 import BeautifulSoup
import os
import time
import random

SAVE_DIR = "dataset_e100_film"
TARGET_COUNT = 1000
START_PAGE = 1
BASE_URL = "https://www.lomography.com/films/871911977-kodak-ektachrome-e100/photos"

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

def download_images():
    count = 0
    page = START_PAGE
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": "https://www.lomography.com/",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1"
    }

    session = requests.Session()
    session.headers.update(headers)

    while count < TARGET_COUNT:
        print(f"Analyzing page {page}")
        
        try:
            url = f"{BASE_URL}?page={page}"
            response = session.get(url, timeout=15) 
            
            if response.status_code == 403:
                print(f"{page} page 403")
                print("Sleep for 5 seconds")
                time.sleep(5)
                response = session.get(url, timeout=15)
                if response.status_code == 403:
                    print("Stopped")
                    break

            if response.status_code != 200:
                print(f"Failed, {response.status_code}")
                break

            soup = BeautifulSoup(response.text, "html.parser")
            images = soup.find_all("img")
            
            photo_urls = []
            for img in images:
                src = img.get("src")
                if src and "assets.lomography.com" in src:
                    if "user_avatar" not in src and "static" not in src:
                        photo_urls.append(src)

            if not photo_urls:
                if page > 500: 
                    break

            for src in photo_urls:
                if count >= TARGET_COUNT:
                    break
                
                try:
                    img_data = session.get(src, timeout=10).content
                    
                    file_name = f"{SAVE_DIR}/e100_{count+1}.jpg"
                    with open(file_name, "wb") as f:
                        f.write(img_data)
                    
                    count += 1
                    if count % 10 == 0:
                        print(f"{count}/{TARGET_COUNT}")
                        
                except Exception as e:
                    pass

            page += 1
            time.sleep(random.uniform(2, 4))

        except Exception as e:
            print(f"Error: {e}")
            break

    print(f"Done! {count} photos downloaded")

if __name__ == "__main__":
    download_images()