import os
import time
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager

SAVE_DIR = "dataset_e100_film"
TARGET_COUNT = 1000
START_PAGE = 3 
BASE_URL = "https://www.lomography.com/films/871911977-kodak-ektachrome-e100/photos"

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

def download_images_attach():
    print("Connecting with Chrome")
    
    chrome_options = Options()
    chrome_options.add_experimental_option("debuggerAddress", "127.0.0.1:9222")

    try:
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=chrome_options)
        print("Successful")
    except Exception as e:
        print("\nConnection Failed：")
        return

    existing_files = len([name for name in os.listdir(SAVE_DIR) if os.path.isfile(os.path.join(SAVE_DIR, name))])
    count = existing_files
    print(f"Downloading... ( {count} )")

    page = START_PAGE

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    try:
        while count < TARGET_COUNT:
            print(f"Loading page {page}")
            url = f"{BASE_URL}?page={page}"

            driver.get(url)
            time.sleep(3) 

            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(3)

            images = driver.find_elements(By.TAG_NAME, "img")
            
            if len(images) < 5:
                print(f"CloudFlare, please click and enter")
                input() 
                images = driver.find_elements(By.TAG_NAME, "img")

            found_on_page = 0
            for img in images:
                if count >= TARGET_COUNT: break
                try:
                    src = img.get_attribute("src")
                    if src and "assets.lomography.com" in src and "user_avatar" not in src and "static" not in src:
                        try:

                            content = requests.get(src, headers=headers, timeout=5).content
                            with open(f"{SAVE_DIR}/e100_{count+1}.jpg", "wb") as f:
                                f.write(content)
                            count += 1
                            found_on_page += 1
                            if count % 10 == 0: print(f"{count}/{TARGET_COUNT}")
                        except: pass
                except: continue

            if found_on_page == 0:
                print("No images this page, try next...")
            else:
                print(f" {page} Page get {found_on_page} photos")

            page += 1
            time.sleep(3)

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    download_images_attach()