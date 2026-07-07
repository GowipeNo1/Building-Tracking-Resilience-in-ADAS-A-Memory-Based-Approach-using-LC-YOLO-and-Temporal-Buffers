import os
import yaml
from ultralytics import YOLO

def find_latest_best_model():
    """
    Scans the runs/detect directory for the most recent best.pt weight file.
    """
    detect_dir = os.path.join('runs', 'detect')
    if not os.path.exists(detect_dir):
        return None
    
    runs = [d for d in os.listdir(detect_dir) if os.path.isdir(os.path.join(detect_dir, d))]
    runs.sort(key=lambda x: os.path.getmtime(os.path.join(detect_dir, x)), reverse=True)
    
    for run in runs:
        best_pt = os.path.join(detect_dir, run, 'weights', 'best.pt')
        if os.path.exists(best_pt):
            print(f"Found latest model in: {run}")
            return best_pt
    return None

def calculate_accuracy(model_path=None, data_cfg='configs/dawn_training.yaml'):
    """
    Runs validation on the specified model and data configuration.
    """
    if model_path is None:
        model_path = find_latest_best_model()
        if model_path is None:
            print("[ERROR] No trained weights found in runs/detect/. Using default yolo11n.pt")
            model_path = 'yolo11n.pt'
    
    print(f"--- Loading Model: {model_path} ---")
    model = YOLO(model_path)
    
    print(f"--- Validating on: {data_cfg} ---")
    try:
        results = model.val(data=data_cfg)
        
        # Extracting key metrics
        map50 = results.results_dict['metrics/mAP50(B)']
        map50_95 = results.results_dict['metrics/mAP50-95(B)']
        precision = results.results_dict['metrics/precision(B)']
        recall = results.results_dict['metrics/recall(B)']
        
        print("\n" + "="*30)
        print("    ACCURACY REPORT")
        print("="*30)
        print(f"Model: {model_path}")
        print(f"mAP@50: {map50:.4f}")
        print(f"mAP@50-95: {map50_95:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print("="*30)
        
        return results
    except Exception as e:
        print(f"[ERROR] Validation failed: {e}")
        return None

if __name__ == "__main__":
    calculate_accuracy()
