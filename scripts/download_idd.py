import kagglehub
import os
import shutil

def download_idd():
    print("--- Starting IDD Dataset Download (via kagglehub) ---")
    try:
        # 1. Download latest version
        path = kagglehub.dataset_download("redzapdos123/indian-driving-dataset-segmentations-yolov11-seg")
        print(f"[SUCCESS] Dataset downloaded to: {path}")
        
        # 2. Define Target Path
        target_dir = os.path.join(os.getcwd(), "data", "indian_traffic")
        if not os.path.exists(target_dir):
            os.makedirs(target_dir)
            
        print(f"[INFO] Moving files to {target_dir}...")
        
        # 3. Move contents
        for item in os.listdir(path):
            s = os.path.join(path, item)
            d = os.path.join(target_dir, item)
            if os.path.isdir(s):
                if os.path.exists(d):
                    shutil.rmtree(d)
                shutil.copytree(s, d)
            else:
                shutil.copy2(s, d)
                
        print("[SUCCESS] IDD Dataset is now ready in data/indian_traffic")
        
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")

if __name__ == "__main__":
    download_idd()
