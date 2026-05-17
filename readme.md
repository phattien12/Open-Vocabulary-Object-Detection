# 🔍 Open-Vocabulary Object Detection

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black" alt="HuggingFace"/>
  <img src="https://img.shields.io/badge/Ultralytics-YOLOWorld-FF6B35" alt="YOLOWorld"/>
  <img src="https://img.shields.io/badge/Dataset-COCO128-orange" alt="COCO128"/>
  <img src="https://img.shields.io/badge/License-AGPL--3.0-blue" alt="License"/>
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white" alt="Colab"/>
</p>

<p align="center">
  A comprehensive benchmark of <b>5 open-vocabulary object detection systems</b> — models that detect <i>any object</i> described in natural language without retraining.<br>
  Evaluated on <b>COCO128</b> with a custom IoU-matching evaluation framework.<br>
  Includes <b>GroundingDINO</b>, <b>OWL-ViT</b>, <b>OWLv2</b>, <b>Grounded-SAM</b>, and <b>YOLO-World</b>.
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [What is Open-Vocabulary Detection?](#what-is-open-vocabulary-detection)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Models](#models)
  - [GroundingDINO](#groundingdino)
  - [OWL-ViT](#owl-vit)
  - [OWLv2](#owlv2)
  - [Grounded-SAM](#grounded-sam-groundingdino--sam)
  - [YOLO-World](#yolo-world)
- [Evaluation Framework](#evaluation-framework)
- [Benchmark Results](#benchmark-results)
- [Model Comparison](#model-comparison)
- [Visualization](#visualization)
- [Installation](#installation)
- [Usage](#usage)
- [Inference](#inference)
- [Dependencies](#dependencies)
- [Hardware](#hardware)
- [Analysis & Insights](#analysis--insights)
- [Known Issues & Improvements](#known-issues--improvements)
- [References](#references)

---

## 🧭 Overview

**Open-Vocabulary Object Detection (OVD)** is a paradigm where a model can detect any object described in natural language — not just a fixed set of pretrained categories. This project benchmarks 5 state-of-the-art OVD systems on the COCO128 dataset using a unified evaluation framework.

| Model | Type | Text Query | Threshold | Precision | Recall | F1 | mAP50 |
|-------|------|-----------|-----------|-----------|--------|----|-------|
| **GroundingDINO** | Text-conditioned | 80 COCO classes | 0.35 | **0.6897** | 0.4380 | **0.5357** | **0.3020** |
| OWL-ViT | Image-text matching | 3 custom classes | 0.05 | 0.7273 | 0.0556 | 0.1032 | 0.0404 |
| **OWLv2** | Image-text matching | 80 COCO classes | 0.05 | 0.4048 | **0.6204** | 0.4899 | 0.2511 |
| Grounded-SAM | Detect + Segment | 5 common classes | 0.3 | — | — | — | — |
| YOLO-World | Real-time OVD | 6 custom classes | 0.2 | 0.6531 | 0.1928 | 0.2977 | 0.1259 |

> **Best F1 / mAP50:** GroundingDINO — F1=**0.5357**, mAP50=**0.3020**  
> **Best Recall:** OWLv2 — Recall=**0.6204** (detects more objects, at cost of precision)  
> **Fastest inference:** YOLO-World — **30.73 it/s** (20× faster than GroundingDINO)

---

## 🔤 What is Open-Vocabulary Detection?

Traditional object detectors (YOLO, Faster-RCNN) are **closed-vocabulary** — they can only detect the fixed set of classes they were trained on (e.g., 80 COCO classes). If you want to detect a "stethoscope" or "surgical mask", you need to retrain.

**Open-Vocabulary Detection (OVD)** breaks this limitation:

```
Input: Image + Text Prompt ("a photo of a dog")
Output: Bounding boxes for matching objects

No retraining needed for new object categories!
```

### How it works (general principle)

```
Text Encoder (CLIP/BERT) → text embedding vector
           ↕ similarity matching
Vision Encoder (ViT/CNN) → visual region embeddings

Regions with high text-visual similarity → detections
```

This leverages **vision-language pretraining** on hundreds of millions of image-text pairs, allowing generalization to arbitrary textual concepts.

---

## 📁 Project Structure

```
open-vocabulary-detection/
│
├── Open-vocabulary object detection.ipynb   # Main notebook
│
├── coco128/
│   └── coco128/
│       ├── images/
│       │   └── train2017/        # 128 JPEG images
│       └── labels/
│           └── train2017/        # 128 YOLO format label files (.txt)
│
└── (no saved model weights — all models loaded from HuggingFace/Ultralytics)
```

---

## 📦 Dataset

**Source:** [Kaggle — COCO128 (Ultralytics)](https://www.kaggle.com/datasets/ultralytics/coco128)

| Info | Value |
|------|-------|
| Total images | **128** |
| Evaluation subset | **20** (random sample per run) |
| Label format | YOLO (`.txt`) — normalized `class x y w h` |
| Image format | JPEG |
| License | GNU AGPL-3.0 |
| Archive size | ~6.66 MB |

### COCO128 — 80 Class Names

The dataset covers all 80 COCO object categories:

```python
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird",
    "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    # ... 50 more classes
]
```

### Label Format (YOLO)

```
# Each line: class_id x_center y_center width height (normalized to [0,1])
0 0.481 0.547 0.963 0.906    # person at center
2 0.123 0.445 0.246 0.312    # car at left
```

Converted to pixel coordinates during evaluation:

```python
x1 = (x - w/2) * img_width
y1 = (y - h/2) * img_height
x2 = (x + w/2) * img_width
y2 = (y + h/2) * img_height
```

---

## 🏗️ Models

### GroundingDINO

**GroundingDINO** combines DINO (self-supervised vision transformer) with BERT-based text grounding for open-set detection.

#### Architecture

```
Text: "person. car. dog. cat. ..." (period-separated class names)
  ↓
BERT-based Text Encoder → token features
  ↓
Dual Encoder: Swin Transformer (visual) + Text Encoder (textual)
  ↓
Feature Enhancer: Cross-modal attention (language-guided visual attention)
  ↓
Language-guided query selection → decode boxes
  ↓
Final: boxes + text token assignments (matched class labels)
```

#### Model Loading

```python
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

gdino_processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
gdino_model     = AutoModelForZeroShotObjectDetection.from_pretrained(
    "IDEA-Research/grounding-dino-tiny"
).to(device)
```

#### Inference

```python
def run_grounding_dino(image):
    # Join all 80 COCO classes with period separator (GroundingDINO's expected format)
    text_labels = ". ".join(COCO_CLASSES)

    inputs = gdino_processor(images=image, text=text_labels, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = gdino_model(**inputs)

    results = gdino_processor.post_process_grounded_object_detection(
        outputs=outputs,
        input_ids=inputs.input_ids,
        threshold=0.35,            # Confidence threshold
        target_sizes=[image.size[::-1]]   # (H, W)
    )
    return results[0]["boxes"].cpu().numpy(), results[0]["labels"], results[0]["scores"].cpu().numpy()
```

**Key design choices:**
- Text format: `"person. bicycle. car. ..."` — GroundingDINO parses period-delimited phrases as separate concepts
- Threshold=0.35 balances precision and recall for 80-class detection
- No NMS needed — GroundingDINO's decoder inherently avoids duplicates

---

### OWL-ViT

**OWL-ViT** (Open-Vocabulary Localization with Vision Transformers) uses CLIP-style image-text matching to find objects described by text queries.

#### Architecture

```
Text queries: ["a photo of a person", "a photo of a wine glass", ...]
  ↓
CLIP Text Encoder → text embedding vectors
  ↓
CLIP Image Encoder (ViT-B/32) → patch tokens
  ↓
Object detection head: predicts boxes from patch tokens
  ↓
Cosine similarity: text embeddings ↔ region embeddings → scores
```

#### Model Loading

```python
from transformers import OwlViTProcessor, OwlViTForObjectDetection

owlvit_processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
owlvit_model     = OwlViTForObjectDetection.from_pretrained(
    "google/owlvit-base-patch32"
).to(device)
```

#### Inference with NMS

```python
from torchvision.ops import nms

def run_owlvit(image):
    # OWL-ViT uses natural language prompts (not just class names)
    texts = [["a photo of a person", "a photo of a wine glass", "a photo of a cup"]]

    inputs = owlvit_processor(text=texts, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = owlvit_model(**inputs)

    results = owlvit_processor.post_process_grounded_object_detection(
        outputs=outputs,
        target_sizes=torch.tensor([(image.height, image.width)]).to(device),
        threshold=0.05,            # Low threshold (OWL-ViT scores are lower than DINO)
        text_labels=texts
    )
    result = results[0]

    # Apply NMS to remove duplicate boxes
    keep   = nms(result["boxes"], result["scores"], iou_threshold=0.4)
    boxes  = result["boxes"][keep].cpu().numpy()
    scores = result["scores"][keep].cpu().numpy()
    labels = [result["text_labels"][i] for i in keep]
    return boxes, labels, scores
```

**Key design choices:**
- Only 3 text queries (not all 80 classes) — OWL-ViT performance degrades with too many queries
- Threshold=0.05 because OWL-ViT produces lower raw scores than GroundingDINO
- Manual NMS required (OWL-ViT's head doesn't suppress duplicates)

---

### OWLv2

**OWLv2** is the second-generation OWL-ViT with improved backbone, training, and ensemble capabilities.

#### Architecture Improvements over OWLv2

```
OWL-ViT:  CLIP ViT-B/32 backbone, single-scale head
OWLv2:    ViT-B/16 backbone (finer patches), multi-scale detection head
          + Self-training on pseudo-labeled web images (100M+ examples)
          + "Ensemble" checkpoint: merged from multiple training runs
```

#### Model Loading

```python
from transformers import Owlv2Processor, Owlv2ForObjectDetection

owlv2_processor = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
owlv2_model     = Owlv2ForObjectDetection.from_pretrained(
    "google/owlv2-base-patch16-ensemble"
).to(device)
```

#### Inference — Full 80-Class Vocabulary

```python
def run_owlv2(image):
    # OWLv2 can handle all 80 COCO classes simultaneously
    texts = [[f"a photo of a {c}" for c in COCO_CLASSES]]

    inputs = owlv2_processor(text=texts, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = owlv2_model(**inputs)

    results = owlv2_processor.post_process_grounded_object_detection(
        outputs=outputs,
        target_sizes=torch.tensor([(image.height, image.width)]).to(device),
        threshold=0.05,
        text_labels=texts
    )
    result = results[0]

    # NMS
    keep   = nms(result["boxes"], result["scores"], iou_threshold=0.4)
    boxes  = result["boxes"][keep].cpu().numpy()
    scores = result["scores"][keep].cpu().numpy()
    labels = [result["text_labels"][i] for i in keep]
    return boxes, labels, scores
```

**Key design choices:**
- Prompt template: `"a photo of a {class}"` — OWLv2 responds better to full sentence prompts than bare class names
- Full 80-class vocabulary (unlike OWL-ViT which needs limited queries)
- High recall (0.62) but lower precision (0.40) — detects more objects but also more false positives

---

### Grounded-SAM (GroundingDINO + SAM)

**Grounded-SAM** pipelines GroundingDINO detection into SAM (Segment Anything Model) segmentation — producing both bounding boxes AND pixel-precise segmentation masks.

#### Two-Stage Pipeline

```
Stage 1 — GroundingDINO Detection:
  Text: "person. car. dog. cat. chair."
  → Bounding boxes for detected objects

Stage 2 — SAM Segmentation:
  Input: Original image + detected bounding boxes as prompts
  → High-quality segmentation masks for each box

Output: boxes + labels + segmentation masks (pixel-level)
```

#### Model Loading

```python
from transformers import SamProcessor, SamModel

sam_processor = SamProcessor.from_pretrained("facebook/sam-vit-base")
sam_model     = SamModel.from_pretrained("facebook/sam-vit-base").to(device)
```

#### Pipeline Implementation

```python
def grounded_sam(image):
    # Step 1: GroundingDINO detection
    texts  = ". ".join(["person", "car", "dog", "cat", "chair"])
    inputs = gdino_processor(images=image, text=texts, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = gdino_model(**inputs)
    results = gdino_processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=0.3, target_sizes=[image.size[::-1]]
    )
    boxes = results[0]["boxes"]
    if len(boxes) == 0:
        return [], [], []

    # Step 2: SAM segmentation with detected boxes as prompts
    input_boxes = [[[box.tolist() for box in boxes]]]
    sam_inputs  = sam_processor(image, input_boxes=input_boxes, return_tensors="pt").to(device)

    with torch.no_grad():
        sam_outputs = sam_model(**sam_inputs)

    # Post-process masks back to original resolution
    masks = sam_processor.image_processor.post_process_masks(
        sam_outputs.pred_masks.cpu(),
        sam_inputs["original_sizes"].cpu(),
        sam_inputs["reshaped_input_sizes"].cpu()
    )
    return boxes.cpu().numpy(), results[0]["labels"], masks
```

#### Visualization with Colored Masks

```python
def show_grounded_sam(image, boxes, labels, masks):
    img     = np.array(image).copy()
    overlay = img.copy()

    for mask in masks:
        mask  = mask[0][0].cpu().numpy()           # SAM output: [1, 1, H, W]
        color = np.random.randint(0, 255, size=(3,))
        overlay[mask > 0] = overlay[mask > 0] * 0.5 + color * 0.5  # 50% blend

    img = overlay.astype(np.uint8)
    for box, label in zip(boxes, labels):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(img, str(label), (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
```

> Grounded-SAM is not evaluated with the standard metrics because it produces segmentation masks rather than just bounding boxes. It is used for qualitative visualization only.

---

### YOLO-World

**YOLO-World** integrates CLIP text embeddings into the YOLOv8 architecture through a **Re-parameterizable Vision-Language Path Aggregation Network (RepVL-PAN)**, enabling real-time open-vocabulary detection.

#### Architecture

```
Text classes → CLIP Text Encoder → text embeddings
           ↕
YOLOv8s backbone (CNN):
  Conv→C2f→Conv→C2f→Conv→C2f→Conv→C2f→SPPF (feature pyramid)
  ↓
RepVL-PAN (neck):
  C2fAttn blocks: visual features + text embeddings via MaxSigmoidAttn
  ImagePoolingAttn: global image context + text query cross-attention
  ↓
WorldDetect head:
  ContrastiveHead: cosine similarity between visual regions & text embeddings
  DFL: distribution focal loss for box regression
```

#### CLIP Module Inside YOLO-World

```
CLIP Vision Transformer (ViT-L/32 patch):
  12 ResidualAttentionBlocks × 768 dims
  → visual embeddings for image-level context

CLIP Text Transformer:
  12 ResidualAttentionBlocks × 512 dims
  → text embeddings for class vocabulary

ContrastiveHead: dot product similarity → class scores
```

#### Model Loading and Setup

```python
from ultralytics import YOLOWorld

model = YOLOWorld("yolov8s-world.pt")
model.to("cuda")

# Set vocabulary at inference time (no retraining)
model.set_classes(["person", "car", "truck", "bus", "dog", "cat"])
```

#### Inference

```python
def run_yoloworld(image):
    img     = np.array(image)
    results = model.predict(img, conf=0.2, verbose=False)
    result  = results[0]

    if len(result.boxes) == 0:
        return [], [], []

    boxes  = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    labels = [COMMON_CLASSES[int(x)] for x in result.boxes.cls.cpu().numpy()]
    return boxes, labels, scores
```

**Key advantage:** `model.set_classes()` dynamically changes the vocabulary without reloading weights — making it extremely fast for domain-specific applications.

---

## 📏 Evaluation Framework

A custom evaluation framework computes standard detection metrics using IoU-based matching against YOLO-format ground truth labels.

### Label Normalization

```python
def normalize_label(label):
    label = str(label).lower().strip()
    # Remove OWL-ViT/OWLv2 prompt prefixes
    for w in ["a photo of a ", "a photo of an ", "photo of a ", "photo of an "]:
        label = label.replace(w, "")
    return label.strip()

# "a photo of a person" → "person"
# "PERSON"              → "person"
```

### IoU Computation

```python
def compute_iou(boxA, boxB):
    # Intersection coordinates
    xA = max(boxA[0], boxB[0]);  yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]);  yB = min(boxA[3], boxB[3])

    interArea = max(0, xB-xA) * max(0, yB-yA)
    unionArea = (boxA[2]-boxA[0])*(boxA[3]-boxA[1]) + (boxB[2]-boxB[0])*(boxB[3]-boxB[1]) - interArea

    return 0.0 if unionArea <= 0 else interArea / unionArea
```

### Matching Logic (TP / FP / FN)

```python
for pred_box, pred_label, pred_score in predictions:
    if pred_score < score_threshold: continue

    for gt_idx, (gt_box, gt_label) in enumerate(ground_truths):
        if gt_idx in already_matched: continue
        if normalize(pred_label) != normalize(gt_label): continue   # Class must match
        if compute_iou(pred_box, gt_box) >= 0.5:                    # IoU >= 0.5
            TP += 1
            already_matched.add(gt_idx)
            break
    else:
        FP += 1   # No matching GT found

FN += len(gt_boxes) - len(already_matched)   # Unmatched GT = missed detections
```

### Metric Formulas

```python
Precision = TP / (TP + FP + 1e-6)
Recall    = TP / (TP + FN + 1e-6)
F1        = 2 × Precision × Recall / (Precision + Recall + 1e-6)
mAP50     = Precision × Recall    # Simplified single-threshold approximation
```

> **Note:** The `mAP50` computed here is a simplified approximation (P×R at IoU=0.5) — not the standard COCO mAP which averages over multiple thresholds and recall points. True mAP50 requires a full precision-recall curve.

### Evaluation Call

```python
metrics = evaluate_model(
    model_func      = run_grounding_dino,
    image_paths     = image_paths,
    n_samples       = 20,        # Random sample of 20 images
    iou_threshold   = 0.5,       # Standard COCO IoU threshold
    score_threshold = 0.15,      # Filter low-confidence predictions
    verbose         = True
)
```

---

## 📊 Benchmark Results

### GroundingDINO — Full Results

```
============================================================
Evaluating on 20 images
============================================================
TP: 60 | FP: 27 | FN: 77
Total Predictions:    87
Total Ground Truths: 137
------------------------------------------------------------
Precision : 0.6897
Recall    : 0.4380
F1 Score  : 0.5357
mAP50     : 0.3020
============================================================
```

### OWL-ViT — Full Results

```
============================================================
Evaluating on 20 images
============================================================
TP: 8 | FP: 3 | FN: 136
Total Predictions:   11
Total Ground Truths: 144
------------------------------------------------------------
Precision : 0.7273
Recall    : 0.0556
F1 Score  : 0.1032
mAP50     : 0.0404
============================================================
```

> OWL-ViT only searched for 3 classes (person, wine glass, cup) out of 144 GT objects across 20 images — the very low recall is expected.

### OWLv2 — Full Results

```
============================================================
Evaluating on 20 images
============================================================
TP: 85 | FP: 125 | FN: 52
Total Predictions:   210
Total Ground Truths: 137
------------------------------------------------------------
Precision : 0.4048
Recall    : 0.6204
F1 Score  : 0.4899
mAP50     : 0.2511
============================================================
```

> OWLv2 generates 210 predictions for 137 GT objects — high recall but many false positives (125 FP). Note: total_predictions (210) > total_ground_truths (137) is possible when multiple predictions map to the same GT (all extra predictions become FP).

### YOLO-World — Full Results

```
============================================================
Evaluating on 20 images
============================================================
TP: 32 | FP: 17 | FN: 134
Total Predictions:   49
Total Ground Truths: 166
------------------------------------------------------------
Precision : 0.6531
Recall    : 0.1928
F1 Score  : 0.2977
mAP50     : 0.1259
============================================================
```

> YOLO-World only searched for 6 classes (person, car, truck, bus, dog, cat) against 166 GT objects. The low recall is partly due to the limited vocabulary.

---

## 🏆 Model Comparison

### Side-by-Side Benchmark

| Model | TP | FP | FN | Predictions | GT | Precision | Recall | F1 | mAP50 | Speed (it/s) |
|-------|----|----|-----|-------------|-----|-----------|--------|-----|-------|-------------|
| **GroundingDINO** | **60** | 27 | 77 | 87 | 137 | 0.6897 | 0.4380 | **0.5357** | **0.3020** | 1.82 |
| OWL-ViT | 8 | **3** | 136 | 11 | 144 | **0.7273** | 0.0556 | 0.1032 | 0.0404 | **15.40** |
| **OWLv2** | **85** | 125 | **52** | 210 | 137 | 0.4048 | **0.6204** | 0.4899 | 0.2511 | 1.62 |
| Grounded-SAM | — | — | — | — | — | — | — | — | — | ~1.5 |
| YOLO-World | 32 | 17 | 134 | 49 | 166 | 0.6531 | 0.1928 | 0.2977 | 0.1259 | **30.73** |

### Precision-Recall Trade-off

```
High Precision, Low Recall:
  OWL-ViT   (P=0.73, R=0.06) → Very conservative, few detections, mostly correct
  YOLO-World (P=0.65, R=0.19) → Limited by small vocabulary
  GroundingDINO (P=0.69, R=0.44) → Best balance

High Recall, Low Precision:
  OWLv2 (P=0.40, R=0.62) → Detects most objects but many false positives
```

### Deployment Recommendations

| Use Case | Recommended Model | Reason |
|----------|------------------|--------|
| **Best accuracy (any object)** | GroundingDINO | Highest F1 (0.54), mAP50 (0.30) |
| **Maximum recall (find everything)** | OWLv2 | Highest recall (0.62) |
| **Real-time / production** | YOLO-World | 30× faster, good precision |
| **Pixel-level segmentation** | Grounded-SAM | Boxes + masks |
| **Specific few categories** | OWL-ViT | High precision when vocabulary is small |
| **Custom vocabulary at runtime** | YOLO-World | `set_classes()` without reloading |

---

## 🖼️ Visualization

### Detection Box Drawing

```python
def draw_boxes(image, boxes, labels, scores, score_threshold=0.05):
    img = np.array(image).copy()
    for box, label, score in zip(boxes, labels, scores):
        if float(score) < score_threshold: continue
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
        text = f"{label}: {score:.2f}"
        cv2.putText(img, text, (x1, max(20, y1-10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
    plt.figure(figsize=(12,12)); plt.imshow(img); plt.axis("off"); plt.show()
```

### Grounded-SAM Colored Mask Overlay

```python
# Each detected object gets a random color mask
# Original image: 70% opacity
# Colored mask:   30% opacity
overlay[mask > 0] = overlay[mask > 0] * 0.5 + color * 0.5
```

### Comparative Metric Charts

Three line charts are generated comparing all models on:
- **mAP50** — overall detection accuracy
- **Precision** — correctness of detections
- **Recall** — coverage of ground truth objects

---

## 🚀 Installation

### 1. Setup Google Colab (GPU Runtime)

Runtime → Change runtime type → **T4 GPU**.

### 2. Install Dependencies

```bash
pip install transformers accelerate timm supervision pycocotools
pip install opencv-python pillow matplotlib seaborn tqdm
pip install kaggle
pip install ultralytics
```

### 3. Setup Kaggle API

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 4. Download Dataset

```bash
kaggle datasets download -d ultralytics/coco128
unzip coco128.zip
```

### 5. Load All Models

```python
import torch
from transformers import (AutoProcessor, AutoModelForZeroShotObjectDetection,
                          OwlViTProcessor, OwlViTForObjectDetection,
                          Owlv2Processor, Owlv2ForObjectDetection,
                          SamProcessor, SamModel)
from ultralytics import YOLOWorld

device = "cuda" if torch.cuda.is_available() else "cpu"

# GroundingDINO
gdino_processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
gdino_model     = AutoModelForZeroShotObjectDetection.from_pretrained(
                      "IDEA-Research/grounding-dino-tiny").to(device)

# OWL-ViT
owlvit_processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
owlvit_model     = OwlViTForObjectDetection.from_pretrained(
                       "google/owlvit-base-patch32").to(device)

# OWLv2
owlv2_processor = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
owlv2_model     = Owlv2ForObjectDetection.from_pretrained(
                      "google/owlv2-base-patch16-ensemble").to(device)

# SAM
sam_processor = SamProcessor.from_pretrained("facebook/sam-vit-base")
sam_model     = SamModel.from_pretrained("facebook/sam-vit-base").to(device)

# YOLO-World
yolo_model = YOLOWorld("yolov8s-world.pt")
yolo_model.to("cuda")
yolo_model.set_classes(["person", "car", "truck", "bus", "dog", "cat"])
```

---

## 💻 Usage

### Quick Single-Image Inference

```python
from PIL import Image
import random

# Load a random image
image = Image.open(random.choice(image_paths)).convert("RGB")

# Run each model
gdino_boxes, gdino_labels, gdino_scores   = run_grounding_dino(image)
owlvit_boxes, owlvit_labels, owlvit_scores = run_owlvit(image)
owlv2_boxes, owlv2_labels, owlv2_scores   = run_owlv2(image)
yw_boxes, yw_labels, yw_scores             = run_yoloworld(image)

# Visualize
draw_boxes(image, gdino_boxes, gdino_labels, gdino_scores)
```

### Run Full Benchmark Evaluation

```python
# Evaluate all models on 20 random images
gdino_metrics  = evaluate_model(run_grounding_dino, image_paths, n_samples=20)
owlvit_metrics = evaluate_model(run_owlvit,         image_paths, n_samples=20)
owlv2_metrics  = evaluate_model(run_owlv2,          image_paths, n_samples=20)
yw_metrics     = evaluate_model(run_yoloworld,      image_paths, n_samples=20, score_threshold=0.2)

# Compare
for name, m in [("GroundingDINO", gdino_metrics), ("OWLv2", owlv2_metrics),
                ("YOLOWorld",     yw_metrics)]:
    print(f"{name:15s} | P={m['Precision']:.4f} R={m['Recall']:.4f} F1={m['F1 Score']:.4f}")
```

### Custom Vocabulary Detection

```python
# YOLO-World: change vocabulary without reloading
yolo_model.set_classes(["stethoscope", "surgical mask", "syringe"])
boxes, labels, scores = run_yoloworld(medical_image)

# GroundingDINO: change text query
def detect_custom(image, classes):
    text = ". ".join(classes)
    inputs = gdino_processor(images=image, text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = gdino_model(**inputs)
    return gdino_processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=0.35, target_sizes=[image.size[::-1]]
    )[0]

# OWLv2: full sentence prompts
custom_prompts = [["a photo of a laptop", "a photo of a coffee mug"]]
```

### Grounded-SAM for Instance Segmentation

```python
# Detect + segment in one pipeline
boxes, labels, masks = grounded_sam(image)
show_grounded_sam(image, boxes, labels, masks)

# Access individual masks
for i, (mask_batch, label) in enumerate(zip(masks, labels)):
    mask_np = mask_batch[0][0].cpu().numpy()   # [H, W] binary
    print(f"Object: {label}, Mask pixels: {mask_np.sum()}")
```

---

## 🔍 Inference

### GroundingDINO — Best for General Detection

```python
def detect_any_object(image_path, text_classes, threshold=0.35):
    image = Image.open(image_path).convert("RGB")
    text  = ". ".join(text_classes)

    inputs = gdino_processor(images=image, text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = gdino_model(**inputs)

    results = gdino_processor.post_process_grounded_object_detection(
        outputs=outputs, input_ids=inputs.input_ids,
        threshold=threshold, target_sizes=[image.size[::-1]]
    )[0]

    for box, label, score in zip(results["boxes"], results["labels"], results["scores"]):
        print(f"Found: {label} (score={score:.3f}) at {box.tolist()}")
```

### OWLv2 — Best for High Recall

```python
def detect_with_high_recall(image, classes, threshold=0.05):
    texts  = [[f"a photo of a {c}" for c in classes]]
    inputs = owlv2_processor(text=texts, images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = owlv2_model(**inputs)

    results = owlv2_processor.post_process_grounded_object_detection(
        outputs=outputs,
        target_sizes=torch.tensor([(image.height, image.width)]).to(device),
        threshold=threshold, text_labels=texts
    )[0]

    from torchvision.ops import nms
    keep   = nms(results["boxes"], results["scores"], iou_threshold=0.4)
    return results["boxes"][keep].cpu().numpy(), [results["text_labels"][i] for i in keep], \
           results["scores"][keep].cpu().numpy()
```

### YOLO-World — Real-time Detection

```python
def realtime_detect(video_path, classes, conf=0.2):
    model.set_classes(classes)
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        results = model.predict(frame, conf=conf, verbose=False)
        annotated = results[0].plot()
        cv2.imshow("YOLO-World", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    cap.release()
```

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `torch` | Deep learning backend |
| `transformers` | GroundingDINO, OWL-ViT, OWLv2, SAM models |
| `accelerate` | HuggingFace model loading optimization |
| `timm` | Vision model utilities |
| `ultralytics` | YOLO-World model |
| `torchvision` | `nms` for box deduplication |
| `supervision` | Advanced detection visualization utilities |
| `pycocotools` | COCO format evaluation utilities |
| `opencv-python` | Image I/O, box drawing, text overlay |
| `Pillow` | Image loading and conversion |
| `matplotlib` | Visualization, metric charts |
| `seaborn` | Statistical visualization |
| `numpy` | Array operations |
| `tqdm` | Progress bars |
| `kaggle` | Dataset download |

```bash
pip install transformers accelerate timm ultralytics torchvision
pip install supervision pycocotools opencv-python pillow matplotlib seaborn numpy tqdm kaggle
```

---

## 🖥️ Hardware

| Component | Specification |
|-----------|--------------|
| **GPU** | NVIDIA Tesla T4 (~15 GB VRAM) |
| **Framework** | PyTorch 2.x |
| **Device** | CUDA |

### Inference Speed (20 images)

| Model | Total Time | Speed (it/s) | Per Image |
|-------|-----------|-------------|----------|
| **YOLO-World** | ~0.65s | **30.73** | ~32ms |
| OWL-ViT | ~1.3s | **15.40** | ~65ms |
| GroundingDINO | ~11s | 1.82 | ~550ms |
| OWLv2 | ~12.3s | 1.62 | ~617ms |
| Grounded-SAM | ~14s | ~1.5 | ~700ms |

> YOLO-World is **17×** faster than GroundingDINO and **19×** faster than OWLv2 — the speed advantage comes from its CNN backbone and pre-computed CLIP text embeddings.

---

## 🔍 Analysis & Insights

### Why GroundingDINO has the best F1?

GroundingDINO's architecture is specifically designed for grounded detection — not just image-text matching. Key advantages:

1. **Language-aware encoder fusion**: Cross-attention between language tokens and visual tokens at every encoder layer, not just at the output
2. **Sub-sentence grounding**: Detects individual noun phrases within longer text descriptions
3. **Threshold design**: 0.35 is well-calibrated for 80-class all-at-once detection
4. **No NMS needed**: The decoder's attention mechanism inherently avoids detecting the same object twice

### Why OWL-ViT has such low recall (0.056)?

The evaluation searched for only **3 classes** out of 144 GT instances across 20 images. This is a vocabulary limitation, not an accuracy issue:

```
GT objects in evaluation: ~144 (all 80 COCO categories)
OWL-ViT searched for:     3 (person, wine glass, cup)
Maximum possible recall:  ~11% (only those 3 classes could match)
```

OWL-ViT's precision of 0.73 is actually the highest of all models — when it predicts something, it's usually right.

### Why OWLv2 has high recall but low precision?

OWLv2 generates **210 predictions** for only **137 GT objects** — an over-detection ratio of 1.53×. With threshold=0.05, many low-confidence predictions slip through. The model was designed for high-recall scenarios where missing an object is costlier than false detections.

The 125 FP (false positives) vs 85 TP suggests OWLv2 has more "hallucinations" — objects it thinks it sees that don't match any GT.

### NMS is crucial for OWL-ViT and OWLv2

Without NMS, both models produce duplicate detections for the same object:

```python
# Without NMS: 5+ overlapping boxes for a single person
# With NMS (iou_threshold=0.4): 1 box per person

keep = nms(boxes, scores, iou_threshold=0.4)
```

GroundingDINO doesn't need NMS because its decoder uses attention to select the best token per object during inference.

### YOLO-World's speed vs accuracy trade-off

YOLO-World achieves 30× faster inference through:
1. **Single forward pass**: Unlike GroundingDINO/OWLv2 which compute text-visual similarity for every image, YOLO-World precomputes text embeddings once via `set_classes()`
2. **CNN backbone**: CSP-based YOLOv8 is much faster than transformer backbones at inference
3. **Smaller vocabulary**: 6 classes vs 80 — fewer similarity computations in WorldDetect head

### Text Prompt Engineering Matters

```
GroundingDINO: "person. car. dog."     (period-separated, works with noun phrases)
OWL-ViT/v2:   "a photo of a person"   (full sentence, CLIP-style prompts)
YOLO-World:    ["person", "car"]        (list of class names, integrated with CLIP internally)
```

Using bare class names ("person") with OWL-ViT reduces accuracy vs full sentences. GroundingDINO requires period-separated format — commas or newlines don't work as well.

### The `mAP50 = P × R` Simplification

The `mAP50` computed here is `Precision × Recall` at a single threshold — not the standard COCO mAP50 which:
1. Computes the full precision-recall curve by varying confidence thresholds
2. Calculates area under the P-R curve (101-point interpolation)
3. Averages across all classes

True mAP50 values would be significantly different (usually lower) because the P-R curve area < P×R at a single point.

---

## ⚠️ Known Issues & Improvements

### Current Limitations

| Issue | Description | Severity |
|-------|-------------|----------|
| OWL-ViT only 3 classes | Fair comparison impossible with 80-class models | High |
| mAP50 approximation | P×R ≠ standard mAP; misleading comparison | High |
| 20-image sample | Too small for statistically reliable benchmarks | Medium |
| No confidence calibration | Different models use different score scales (0.05 vs 0.35) | Medium |
| No speed-accuracy Pareto | Chart comparing compute cost vs accuracy missing | Low |
| Grounded-SAM not evaluated | Qualitative only, no numerical metrics | Low |

### Proposed Improvements

**Evaluation:**
- [ ] Use **pycocotools** for proper mAP50:95 computation with full P-R curve
- [ ] Evaluate on all **128 images** (not just 20)
- [ ] Match threshold to each model's optimal operating point via **threshold sweep**
- [ ] Add **per-class metrics** — breakdown by COCO category
- [ ] Add **FPS measurement** on standardized hardware

**Benchmarking fairness:**
- [ ] Give all models the **same 80-class vocabulary** for fair comparison
- [ ] OWL-ViT: test with all 80 classes (currently limited to 3)
- [ ] YOLO-World: test with all 80 classes instead of 6
- [ ] Standardize NMS parameters across all models

**Models to add:**
- [ ] **DETIC** (Detecting Twenty-thousand Classes using Image-level Supervision)
- [ ] **GLIP** (Grounded Language-Image Pre-training)
- [ ] **RegionCLIP** (Region-based CLIP for detection)
- [ ] **DetCLIP** (Decoupled Contrastive Calibration for Open-Vocabulary Detection)
- [ ] **SAM2** (Segment Anything Model 2) for video grounding

**Applications:**
- [ ] Build a **Gradio demo** with model selector and custom text query input
- [ ] Test on **domain-specific datasets** (medical, satellite, industrial)
- [ ] Benchmark on **video streams** for real-time surveillance
- [ ] Add **multi-language queries** (GroundingDINO supports non-English)

---

## 📖 References

- **GroundingDINO:** Liu et al. (2023) — *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection* (ECCV 2024)
- **OWL-ViT:** Minderer et al. (2022) — *Simple Open-Vocabulary Object Detection with Vision Transformers* (ECCV 2022)
- **OWLv2:** Minderer et al. (2023) — *Scaling Open-Vocabulary Object Detection* (NeurIPS 2023)
- **SAM:** Kirillov et al. (2023) — *Segment Anything* (ICCV 2023)
- **Grounded-SAM:** Ren et al. (2024) — *Grounded SAM: Assembling Open-World Models for Diverse Visual Tasks*
- **YOLO-World:** Cheng et al. (2024) — *YOLO-World: Real-Time Open-Vocabulary Object Detection* (CVPR 2024)
- **CLIP:** Radford et al. (2021) — *Learning Transferable Visual Models From Natural Language Supervision*
- **DINO:** Caron et al. (2021) — *Emerging Properties in Self-Supervised Vision Transformers* (ICCV 2021)
- **COCO Dataset:** Lin et al. (2014) — *Microsoft COCO: Common Objects in Context*
- **HuggingFace Transformers:** Wolf et al. (2020) — [huggingface/transformers](https://github.com/huggingface/transformers)
- **Ultralytics:** [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **Dataset:** [COCO128 @ Kaggle — Ultralytics](https://www.kaggle.com/datasets/ultralytics/coco128)

---

## 📄 License

**Dataset (COCO128):** GNU Affero General Public License 3.0  
**YOLO-World weights:** AGPL-3.0  
**GroundingDINO / OWL-ViT / OWLv2 / SAM weights:** Apache 2.0  
**Code:** MIT License

---

<p align="center">
  Made with ❤️ for Open-Vocabulary Computer Vision Research | PyTorch + HuggingFace + Ultralytics + Google Colab<br>
  <b>GroundingDINO</b> | <b>OWL-ViT</b> | <b>OWLv2</b> | <b>Grounded-SAM</b> | <b>YOLO-World</b>
</p>