# Edge AI Benchmark: Raspberry Pi 5 vs Desktop PC

Semester project for my B.Eng. in Electronic Engineering at Hochschule Hamm-Lippstadt.

The question: how well does a low-cost edge device handle AI object detection compared to a full desktop PC? I ran the same model on the same images on both and measured inference time, CPU load and memory use.

- **Model:** SSD MobileNet V2 (COCO, TensorFlow Object Detection model zoo, 2018_03_29)
- **Runtime:** OpenCV DNN module (`cv2.dnn.readNetFromTensorflow`)
- **Data:** 35 images from the COCO 2017 validation set
- **Monitoring:** `psutil` for CPU and RAM

## Results

| | Raspberry Pi 5 | Desktop PC |
|---|---|---|
| OS | Linux | Windows |
| CPU cores / RAM | 4 / 8.45 GB | 8 / 33.4 GB |
| Python / OpenCV | 3.13.5 / 4.10.0 | 3.11.0 / 4.13.0 |
| Avg inference time | **81.01 ms** | **16.16 ms** |
| Min / max inference time | 76.04 / 209.92 ms | 13.56 / 47.44 ms |
| Avg CPU usage | 92.2 % | 73.1 % |
| Avg RAM (process) | 363.6 MB | 248.5 MB |
| Objects detected (confidence 0.5 or higher) | 120 | 120 |

What stands out:

- The Pi 5 is about **5x slower** than the PC (81 ms vs 16 ms per image). That is roughly 12 images per second against 62.
- The Pi runs close to its limit, at about 92 % CPU for the whole run.
- Both devices produced the same number of detections (120), so the speed difference does not seem to cost detections here.
- The slowest Pi run was the very first image (209.9 ms), which looks like warm-up. Every other image took between 76 and 90 ms or so.

![Average inference time](graph_avg_inference.png)
![Inference time per image](graph_inference_per_image.png)
![CPU and RAM usage](graph_resources.png)
![Summary table](graph_summary_table.png)

### Example detections

| PC | Raspberry Pi 5 |
|---|---|
| ![PC bear](detection_output/detection_pc_bear.jpg) | ![Pi bear](detection_output_pi/detection_pi_bear.jpg) |

## How it works

`benchmark.py` loads the frozen graph, resizes each image to a 300x300 blob and times only the forward pass with `time.perf_counter()`. After each image it samples system CPU usage and the process memory. Detections below 0.5 confidence are dropped. The first five images with detections are saved with boxes, labels and timing drawn on them, and everything is written to `results_<platform>.json`.

## Run it yourself

```bash
pip install opencv-python numpy psutil matplotlib

python download_images.py     # fetches COCO val2017 sample images into dataset/
python benchmark.py           # writes results_<platform>.json and detection_output/
python generate_graphs.py     # needs results_linux.json and results_windows.json
```

The numbers above come from 35 images. `download_images.py` fetches a pool of 50, so a fresh run will give slightly different averages.

## Repository layout

| Path | What it is |
|---|---|
| `benchmark.py` | Runs the benchmark and writes the results JSON |
| `download_images.py` | Downloads the sample images from COCO |
| `generate_graphs.py` | Builds the four graphs from the two result files |
| `results_linux.json`, `results_windows.json` | Raw results for the Pi and the PC |
| `detection_output/`, `detection_output_pi/` | Annotated example detections |
| `ssd_mobilenet_v2_coco_2018_03_29/` | Model files |

## Limitations and next steps

- One run per device on 35 images, so treat the numbers as indicative.
- No accuracy evaluation (mAP). The comparison is about speed and resources only.
- No optimization was tried. Next candidates: ONNX Runtime, OpenVINO and INT8 quantization to see how much of the gap a Pi can close.

## Credits

Model from the [TensorFlow Object Detection model zoo](https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf1_detection_zoo.md). Images from the [COCO dataset](https://cocodataset.org).
