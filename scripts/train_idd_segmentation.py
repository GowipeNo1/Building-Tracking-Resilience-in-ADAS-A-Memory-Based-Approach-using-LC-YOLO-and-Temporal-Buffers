import os
import sys
import kagglehub
import yaml
import winsound
import smtplib
from email.mime.text import MIMEText
from ultralytics import YOLO

def send_notification(email_addr):
    """Triggers a local sound alert and attempts to send an email."""
    # 1. Sound Alert (Windows)
    print("🔔 TRIGGERING SOUND ALERT...")
    for _ in range(3):
        winsound.Beep(1000, 500) # 1000Hz for 500ms
        
    # 2. Email Placeholder
    print(f"📧 EMAIL LOGGED FOR: {email_addr}")

class Logger(object):
    def __init__(self, filename="logs/training.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        pass

def train_idd_segmentation():
    # Ensure logs dir exists
    if not os.path.exists("logs"): os.makedirs("logs")
    sys.stdout = Logger("logs/training.log")
    
    print("🚀 ELDRION Master Pipeline: IDD Segmentation")
    
    # 1. Download Dataset
    print("📥 Step 1: Downloading IDD Segmentation Dataset (20GB+)...")
    try:
        path = kagglehub.dataset_download("redzapdos123/indian-driving-dataset-segmentations-yolov11-seg")
        print(f"✅ Download complete: {path}")
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return

    # 2. Locate data.yaml
    # Usually it's in the root of the downloaded path
    data_yaml_path = os.path.join(path, "data.yaml")
    if not os.path.exists(data_yaml_path):
        # Search for data.yaml in subdirs
        for root, dirs, files in os.walk(path):
            if "data.yaml" in files:
                data_yaml_path = os.path.join(root, "data.yaml")
                break
    
    if not os.path.exists(data_yaml_path):
        print("❌ Could not find data.yaml in the downloaded dataset.")
        return

    print(f"📍 Found dataset config: {data_yaml_path}")
    
    # --- NEW: Patch data.yaml (Fix broken uploader paths) ---
    print("🛠️ Patching data.yaml paths...")
    with open(data_yaml_path, 'r') as f:
        lines = f.readlines()
    
    with open(data_yaml_path, 'w') as f:
        for line in lines:
            if line.strip().startswith("path:"):
                f.write(f"path: {os.path.abspath(os.path.dirname(data_yaml_path))}\n")
            else:
                f.write(line)
    print("✅ data.yaml patched successfully.")

    # 3. Initialize Model
    print("🧠 Step 2: Initializing YOLOv11m-seg Model...")
    model = YOLO("yolo11m-seg.pt")

    # 4. Start Training
    print("🔥 Step 3: Starting Segmentation Training...")
    # Trigger Notification
    send_notification("theprabhakaranoff@gmail.com")
    
    try:
        # We set resume=True so if you stop the script and run it again,
        # it will automatically pick up from the last saved checkpoint.
        model.train(
            data=data_yaml_path,
            task='segment',
            epochs=50,
            imgsz=640,
            batch=8,
            device=0,
            multi_scale=True,
            cos_lr=True,
            resume=True, # Allows pausing and resuming
            name="ELDRION_IDD_Seg_Run"
        )
        print("🎉 Training initiated successfully!")
    except Exception as e:
        print(f"❌ Training failed: {e}")

if __name__ == "__main__":
    train_idd_segmentation()
