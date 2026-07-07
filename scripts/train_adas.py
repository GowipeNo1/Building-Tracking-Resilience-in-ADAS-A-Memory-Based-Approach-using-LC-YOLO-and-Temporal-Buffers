import os
from ultralytics import YOLO

def train_adas(config_name='dawn_training.yaml', task='detect'):
    # 1. Initialize Model based on task
    if task == 'segment':
        model_name = 'yolo11m-seg.pt'
    else:
        model_name = 'yolo11m.pt'
        
    print(f"--- Initializing {task.upper()} training with {model_name} ---")
    model = YOLO(model_name) 

    # 2. Dataset Configuration
    data_cfg = os.path.join(os.path.dirname(__file__), '..', 'configs', config_name)
    
    if not os.path.exists(data_cfg):
        print(f"[ERROR] Config not found: {data_cfg}")
        return

    print(f"--- Starting Training with: {config_name} ---")

    # 3. Training Execution
    try:
        model.train(
            data=data_cfg,
            task=task,
            epochs=50,
            imgsz=640,
            batch=8,
            device=0,          # Try CUDA 0
            name=f'LC_YOLO_{config_name.split(".")[0]}',
            augment=True,
            mosaic=1.0,
            mixup=0.2,
            patience=10,
            workers=2,
            multi_scale=True,  # Improves detection of small/distant objects
            cos_lr=True        # Better convergence
        )
    except Exception as e:
        print(f"[WARNING] CUDA training failed: {e}")
        print("--- Falling back to CPU training ---")
        model.train(
            data=data_cfg,
            epochs=50,
            imgsz=640,
            batch=4,           # Smaller batch for CPU
            device='cpu',
            name=f'LC_YOLO_{config_name.split(".")[0]}_cpu',
            augment=True,
            mosaic=1.0,
            mixup=0.2,
            patience=10
        )

    print("Training Complete. Model saved in runs/detect/LC_YOLO_IndianRoads/weights/best.pt")

if __name__ == "__main__":
    train_adas()
