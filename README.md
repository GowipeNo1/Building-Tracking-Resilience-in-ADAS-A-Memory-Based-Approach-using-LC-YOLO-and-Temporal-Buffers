# Building Tracking Resilience in ADAS: A Memory-Based Approach using LC-YOLO and Temporal Buffers

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

A driver-assistance prototype in Python that keeps following a vehicle for a few frames after the detector loses it.

A detector that looks at each frame on its own forgets a vehicle as soon as it's hidden by glare, another car or a dropped frame. This project keeps a short history for every tracked object and uses it to estimate where the object is until it's seen again.

It accompanies a co-authored paper of the same name, accepted at ICICDA 2026. It runs on recorded video and has not been used in a vehicle.

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. See | YOLO detects and tracks objects. OpenCV finds lane lines with colour filtering, Canny edges and a Hough transform. YOLOPv2 can be used instead for objects, lane masks and drivable area | `src/perception/` |
| 2. Remember | Each track keeps its last 15 positions. If it disappears, a degree 2 polynomial fitted to them predicts the next position, for up to 5 frames | `src/temporal/temporal_engine.py`, `src/logic/path_predictor.py` |
| 3. Warn | Time to collision is estimated from how fast an object's box grows, with warnings under 2.5 s and critical alerts under 1.2 s. Lane drift is flagged beyond 60 pixels from the lane centre | `src/planning/planning_core.py` |
| 4. Show | Draws lanes, boxes, trails, a steering suggestion and a top-down view, and logs each warning | `src/main.py`, `src/logic/visualizer_3d.py` |

Predicted objects are drawn in magenta and labelled `[PREDICTED]`. To test the memory, `main.py` regularly blacks out the lower right of the frame for about 50 frames.

## Run it

You need Python 3.10 or newer. An NVIDIA GPU is faster.

```bash
git clone https://github.com/GowipeNo1/Building-Tracking-Resilience-in-ADAS-A-Memory-Based-Approach-using-LC-YOLO-and-Temporal-Buffers.git adas
cd adas
pip install -r requirements.txt
```

The default settings use weights that aren't in this repository. To run with the YOLO11n model that is included, change two lines in `configs/model_cfg.yaml`:

```yaml
models:
  obj_model_path: "models/yolo11n.pt"
  use_yolop: false
```

Then start it, and press `q` to stop:

```bash
python src/main.py
```

The annotated video, warning log and screenshots are saved in `logs/`.

The sample video is an empty road, so it shows the lane features only. To see tracking and prediction, set `camera.video_path` to a video with traffic.

## Known limits

- The YOLOPv2 mode needs `models/yolopv2.pt` and the `models/YOLOPv2-main` source, which you add yourself. Its detections carry no track IDs, so the memory step works only in YOLO mode.
- Object names follow the Indian traffic classes in `configs/indian_traffic.yaml`. The included YOLO11n model uses COCO classes, so its objects are tracked but shown with the wrong names.
- Time to collision and distance are rough estimates from a single camera.

## Training

| Script | Use |
|---|---|
| `scripts/train_adas.py` | Trains YOLO11m with mosaic and mixup augmentation. Uses the DAWN bad-weather config by default |
| `scripts/run_dawn_train.py` | Shortcut for the DAWN config |
| `scripts/download_idd.py` | Downloads an Indian Driving Dataset version from Kaggle |
| `scripts/train_idd_segmentation.py` | Trains a segmentation model on it. Windows only |
| `scripts/calculate_accuracy.py` | Reports mAP, precision and recall for the latest trained model |

Datasets aren't included. Set `path` in the config file to where yours is saved. The download and segmentation scripts also need `pip install kagglehub`.

## Folders

```text
src/perception/   detection, lanes, top-down view
src/temporal/     per-object memory
src/logic/        path prediction and drawing
src/planning/     warnings and steering suggestion
configs/          model, camera and dataset settings
scripts/          training and evaluation
models/           YOLO11n weights
assets/samples/   sample video
logs/             warning log
```

## License

Apache 2.0. See [LICENSE](LICENSE).
