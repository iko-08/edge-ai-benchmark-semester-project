import urllib.request
import os

# 50 sample images from COCO dataset (publicly hosted)
IMAGE_URLS = [
    "http://images.cocodataset.org/val2017/000000000139.jpg",
    "http://images.cocodataset.org/val2017/000000000285.jpg",
    "http://images.cocodataset.org/val2017/000000000632.jpg",
    "http://images.cocodataset.org/val2017/000000000724.jpg",
    "http://images.cocodataset.org/val2017/000000000776.jpg",
    "http://images.cocodataset.org/val2017/000000000785.jpg",
    "http://images.cocodataset.org/val2017/000000000802.jpg",
    "http://images.cocodataset.org/val2017/000000000872.jpg",
    "http://images.cocodataset.org/val2017/000000000885.jpg",
    "http://images.cocodataset.org/val2017/000000001000.jpg",
    "http://images.cocodataset.org/val2017/000000001268.jpg",
    "http://images.cocodataset.org/val2017/000000001296.jpg",
    "http://images.cocodataset.org/val2017/000000001353.jpg",
    "http://images.cocodataset.org/val2017/000000001425.jpg",
    "http://images.cocodataset.org/val2017/000000001490.jpg",
    "http://images.cocodataset.org/val2017/000000001503.jpg",
    "http://images.cocodataset.org/val2017/000000001532.jpg",
    "http://images.cocodataset.org/val2017/000000001669.jpg",
    "http://images.cocodataset.org/val2017/000000001692.jpg",
    "http://images.cocodataset.org/val2017/000000001761.jpg",
    "http://images.cocodataset.org/val2017/000000001818.jpg",
    "http://images.cocodataset.org/val2017/000000001993.jpg",
    "http://images.cocodataset.org/val2017/000000002006.jpg",
    "http://images.cocodataset.org/val2017/000000002149.jpg",
    "http://images.cocodataset.org/val2017/000000002153.jpg",
    "http://images.cocodataset.org/val2017/000000002157.jpg",
    "http://images.cocodataset.org/val2017/000000002261.jpg",
    "http://images.cocodataset.org/val2017/000000002299.jpg",
    "http://images.cocodataset.org/val2017/000000002431.jpg",
    "http://images.cocodataset.org/val2017/000000002473.jpg",
    "http://images.cocodataset.org/val2017/000000002532.jpg",
    "http://images.cocodataset.org/val2017/000000002685.jpg",
    "http://images.cocodataset.org/val2017/000000002756.jpg",
    "http://images.cocodataset.org/val2017/000000002761.jpg",
    "http://images.cocodataset.org/val2017/000000002884.jpg",
    "http://images.cocodataset.org/val2017/000000003006.jpg",
    "http://images.cocodataset.org/val2017/000000003107.jpg",
    "http://images.cocodataset.org/val2017/000000003139.jpg",
    "http://images.cocodataset.org/val2017/000000003173.jpg",
    "http://images.cocodataset.org/val2017/000000003255.jpg",
    "http://images.cocodataset.org/val2017/000000003287.jpg",
    "http://images.cocodataset.org/val2017/000000003393.jpg",
    "http://images.cocodataset.org/val2017/000000003400.jpg",
    "http://images.cocodataset.org/val2017/000000003661.jpg",
    "http://images.cocodataset.org/val2017/000000003717.jpg",
    "http://images.cocodataset.org/val2017/000000003763.jpg",
    "http://images.cocodataset.org/val2017/000000003845.jpg",
    "http://images.cocodataset.org/val2017/000000003957.jpg",
    "http://images.cocodataset.org/val2017/000000004134.jpg",
    "http://images.cocodataset.org/val2017/000000004395.jpg",
]

SAVE_DIR = "dataset"
os.makedirs(SAVE_DIR, exist_ok=True)

print(f"Downloading {len(IMAGE_URLS)} images...")

for i, url in enumerate(IMAGE_URLS):
    filename = os.path.join(SAVE_DIR, url.split("/")[-1])
    try:
        urllib.request.urlretrieve(url, filename)
        print(f"[{i+1}/{len(IMAGE_URLS)}] Downloaded: {filename}")
    except Exception as e:
        print(f"[{i+1}/{len(IMAGE_URLS)}] FAILED: {url} — {e}")

print("\nDone! All images saved to the 'dataset' folder.")
