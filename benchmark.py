import cv2
import numpy as np
import time
import os
import psutil
import platform
import json

# ── CONFIG ────────────────────────────────────────────────────────────────────
FOLDER      = "ssd_mobilenet_v2_coco_2018_03_29"
MODEL_PATH  = f"{FOLDER}/frozen_inference_graph.pb"
CONFIG_PATH = "ssd_mobilenet_v2_coco_2018_03_29.pbtxt"
DATASET_DIR = "dataset"
CONFIDENCE_MIN = 0.5
SAVE_DETECTION_IMAGES = True
NUM_IMAGES_TO_SAVE    = 5
OUTPUT_DIR = "detection_output"
# ──────────────────────────────────────────────────────────────────────────────

# COCO class labels
COCO_LABELS = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe",
    27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase",
    34: "frisbee", 35: "skis", 36: "snowboard", 37: "sports ball", 38: "kite",
    39: "baseball bat", 40: "baseball glove", 41: "skateboard", 42: "surfboard",
    43: "tennis racket", 44: "bottle", 46: "wine glass", 47: "cup", 48: "fork",
    49: "knife", 50: "spoon", 51: "bowl", 52: "banana", 53: "apple",
    54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot", 58: "hot dog",
    59: "pizza", 60: "donut", 61: "cake", 62: "chair", 63: "couch",
    64: "potted plant", 65: "bed", 67: "dining table", 70: "toilet", 72: "tv",
    73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard", 77: "cell phone",
    78: "microwave", 79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator",
    84: "book", 85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear",
    89: "hair drier", 90: "toothbrush"
}

def get_system_info():
    return {
        "platform":    platform.system(),
        "processor":   platform.processor(),
        "python":      platform.python_version(),
        "opencv":      cv2.__version__,
        "cpu_cores":   psutil.cpu_count(logical=False),
        "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 2)
    }

def draw_detections(frame, detections, inference_ms):
    """Draw bounding boxes and labels on the image."""
    h, w = frame.shape[:2]
    output = frame.copy()

    for d in range(detections.shape[2]):
        confidence = float(detections[0, 0, d, 2])
        if confidence >= CONFIDENCE_MIN:
            class_id = int(detections[0, 0, d, 1])
            x1 = int(detections[0, 0, d, 3] * w)
            y1 = int(detections[0, 0, d, 4] * h)
            x2 = int(detections[0, 0, d, 5] * w)
            y2 = int(detections[0, 0, d, 6] * h)

            label_name = COCO_LABELS.get(class_id, f"class_{class_id}")
            label = f"{label_name}: {confidence:.0%}"

            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(output, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 255, 0), -1)

            cv2.putText(output, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    cv2.putText(output, f"Inference: {inference_ms:.1f} ms",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    return output

def run_benchmark():
    print("\n=== SYSTEM INFO ===")
    info = get_system_info()
    for k, v in info.items():
        print(f"  {k}: {v}")

    if SAVE_DETECTION_IMAGES:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print(f"\n  Detection images will be saved to: {OUTPUT_DIR}/")

    print("\n=== LOADING MODEL ===")
    net = cv2.dnn.readNetFromTensorflow(MODEL_PATH, CONFIG_PATH)
    print("  Model loaded successfully.")

    images = [f for f in os.listdir(DATASET_DIR) if f.endswith(".jpg")]
    print(f"\n=== RUNNING BENCHMARK ON {len(images)} IMAGES ===\n")

    inference_times = []
    cpu_usages      = []
    ram_usages      = []
    all_detections  = []
    images_saved    = 0

    process = psutil.Process(os.getpid())

    for i, img_file in enumerate(images):
        img_path = os.path.join(DATASET_DIR, img_file)
        frame    = cv2.imread(img_path)

        if frame is None:
            print(f"  [SKIP] Could not read {img_file}")
            continue

        blob = cv2.dnn.blobFromImage(frame, size=(300, 300), swapRB=True, crop=False)
        net.setInput(blob)

        start      = time.perf_counter()
        detections = net.forward()
        end        = time.perf_counter()

        inference_ms = (end - start) * 1000

        cpu_percent = psutil.cpu_percent(interval=None)
        ram_mb      = process.memory_info().rss / 1e6

        inference_times.append(inference_ms)
        cpu_usages.append(cpu_percent)
        ram_usages.append(ram_mb)

        image_detections = []
        h, w = frame.shape[:2]
        for d in range(detections.shape[2]):
            confidence = float(detections[0, 0, d, 2])
            if confidence >= CONFIDENCE_MIN:
                class_id = int(detections[0, 0, d, 1])
                box      = detections[0, 0, d, 3:7].tolist()
                image_detections.append({
                    "class_id":   class_id,
                    "confidence": round(confidence, 6),
                    "box":        [round(b, 6) for b in box]
                })

        all_detections.append({
            "image":        img_file,
            "inference_ms": round(inference_ms, 4),
            "detections":   image_detections
        })

        if (SAVE_DETECTION_IMAGES
                and images_saved < NUM_IMAGES_TO_SAVE
                and len(image_detections) > 0):

            output_img = draw_detections(frame, detections, inference_ms)
            save_name  = f"detection_{images_saved + 1}_{img_file}"
            save_path  = os.path.join(OUTPUT_DIR, save_name)
            cv2.imwrite(save_path, output_img)
            images_saved += 1
            print(f"  [{i+1}/{len(images)}] {img_file} | "
                  f"{inference_ms:.1f}ms | "
                  f"CPU: {cpu_percent:.1f}% | "
                  f"RAM: {ram_mb:.1f}MB | "
                  f"Objects found: {len(image_detections)} | SAVED")
        else:
            print(f"  [{i+1}/{len(images)}] {img_file} | "
                  f"{inference_ms:.1f}ms | "
                  f"CPU: {cpu_percent:.1f}% | "
                  f"RAM: {ram_mb:.1f}MB | "
                  f"Objects found: {len(image_detections)}")

    print("\n=== RESULTS SUMMARY ===")
    print(f"  Total images processed : {len(inference_times)}")
    print(f"  Avg inference time     : {np.mean(inference_times):.2f} ms")
    print(f"  Min inference time     : {np.min(inference_times):.2f} ms")
    print(f"  Max inference time     : {np.max(inference_times):.2f} ms")
    print(f"  Avg CPU usage          : {np.mean(cpu_usages):.2f} %")
    print(f"  Avg RAM usage          : {np.mean(ram_usages):.2f} MB")

    if SAVE_DETECTION_IMAGES:
        print(f"\n  Detection images saved : {images_saved} (in '{OUTPUT_DIR}/' folder)")

    results = {
        "system_info":    info,
        "summary": {
            "total_images":       len(inference_times),
            "avg_inference_ms":   round(float(np.mean(inference_times)), 4),
            "min_inference_ms":   round(float(np.min(inference_times)), 4),
            "max_inference_ms":   round(float(np.max(inference_times)), 4),
            "avg_cpu_percent":    round(float(np.mean(cpu_usages)), 4),
            "avg_ram_mb":         round(float(np.mean(ram_usages)), 4),
        },
        "per_image_results": all_detections
    }

    output_file = f"results_{platform.system().lower()}.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  Results saved to      : {output_file}")
    print("\n=== BENCHMARK COMPLETE ===\n")

if __name__ == "__main__":
    run_benchmark()
