# Vehicle Detection Pipeline

An end-to-end computer vision pipeline designed to pseudo-label unlabeled traffic video streams using **RF-DETR**, refine annotations via geometric ROI filtering and trajectory tracking, and train an ultra-lightweight **YOLO11-micro** detector (`< 500k` parameters) optimized for real-time vehicle detection across near (`0–200 m`) and far (`200–400 m`) distance ranges.

Executed on **Google Colab** using an **NVIDIA Tesla T4 GPU**.

---

## Project Structure

```text
cv_test_task/
├── dataset/                    # Raw downloaded Pexels video clips
├── filters/                    # Reference frames with allowed Region of Interest (ROI) masks
├── eval_report_far/            # Evaluation outputs (comparison frames, video) on train_A (0–400 m)
├── eval_report_near/           # Evaluation outputs (comparison frames, video) on eval (0–200 m)
├── weights/                    # Trained model weights (best.pt)
├── combined_eval_report.csv    # Summary metrics table across distance bands
├── yolo11_micro.yaml           # Custom scaled YOLO11-micro architecture config
└── README.md

```

---

## Dataset & Preprocessing

The dataset consists of **five unlabeled Pexels traffic video clips** (4 for training, 1 for evaluation) featuring diverse camera angles, motion dynamics, vehicle densities, and viewing distances:

* **`train_A`** — Highway interchange (distant traffic, small object scales)
* **`train_B`** — Rural highway with light traffic
* **`train_C`** — Top-down view of a straight highway
* **`train_D`** — Urban intersection
* **`eval`** — Daytime city highway

**Preprocessing:** Video frames were extracted and resized to **`800 × 600`** resolution to fit Colab T4 memory constraints while preserving sufficient spatial detail for distant vehicles.

---

## Pseudo-Labeling & Annotation Refinement

Initial bounding boxes were generated using a pretrained **RF-DETR** model, retaining three relevant COCO vehicle classes (`car`, `truck`, `motorcycle`). The raw detections were then refined in three stages:

1. **ROI Spatial Filtering:** Removed bounding boxes outside active road lanes by keeping only detections intersecting predefined highway Regions of Interest (ROIs).
2. **Tracklet Interpolation & Extrapolation:** Associated detections across consecutive frames into object trajectories to recover missed frames (via spline/linear interpolation) and extend short track edges under stable motion.
3. **Class Consolidation:** Merged `car`, `truck`, and `motorcycle` into a single unified class (`vehicle`) and exported the dataset into COCO JSON and YOLO formats alongside annotated preview videos.

> **Note on `train_A`:** Because vehicles on the highway interchange appear at extreme distances (`200–400 m`), the RF-DETR confidence threshold was lowered to **`0.1`** (compared to the default **`0.3`** used for other clips) to capture small-scale targets.

---

## Model Architecture & Training

To meet the strict **`< 500k` parameters** constraint, the standard **YOLO11** architecture was scaled down (`scales: [0.1, 0.05, 1024]`) into **`YOLO11_micro`** (`nc: 1`):

* **Architecture Summary:** `181` layers | **`306,923` parameters** | `1.3` GFLOPs
* **Training Hyperparameters:**
* **Image Size:** `608 × 800` (`rect=True`)
* **Epochs:** `70` (with `patience=15` early stopping)
* **Batch Size:** `32`
* **Optimizer & LR:** `AdamW`, `lr0=0.002`, `warmup_epochs=5`
* **Augmentations:** `mosaic=0.8`, `close_mosaic=15`



Training stopped early at **epoch 45**, with the best validation checkpoint saved at **epoch 30**.

---

## Evaluation Setup

Detector performance is evaluated across two physical distance ranges (**`0–200 m`** and **`200–400 m`**), estimated via pinhole camera projection geometry based on bounding box dimensions:

* **`eval` (`conf=0.3`):** Evaluates generalization on unseen daytime highway footage (`0–200 m`).
* **`train_A` (`conf=0.1`):** Used as a supplementary benchmark for long-range detection (`200–400 m`), as the `eval` clip lacks distant vehicles.

**Tracked Metrics:**

* **Detection Rate (Recall):** $\frac{TP}{TP + FN}$
* **Precision:** $\frac{TP}{TP + FP}$
* **False Alarms / min:** $\frac{FP \times 60}{N_{\text{frames}}}$
* **Time to First Detection (s):** Elapsed video time until the first true positive in each range
* **mAP@0.5** and **mAP@0.5:0.95**

---

## Results

| Dataset | Range | Detection Rate | Precision | False Alarms / min | Time to First Det (s) | mAP@0.5 | mAP@0.5:0.95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`eval_data` (`conf=0.3`)** | `0–200 m` | **0.5509** | **0.7003** | 56.80 | 0.0000 | **0.5303** | **0.3200** |
| **`train_A` (`conf=0.1`)** | `0–200 m` | 0.0363 | 0.4270 | 16.77 | 4.5000 | 0.0274 | 0.0046 |
| **`train_A` (`conf=0.1`)** | `200–400 m` | 0.0567 | 0.2077 | 258.75 | 0.0833 | 0.0301 | 0.0112 |

### Key Takeaways & Error Analysis

* **Near-Range Performance (`0–200 m`):** On the unseen `eval` clip, the `307k`-parameter model achieves **`0.5303` mAP@0.5** and **`0.7003` Precision**, demonstrating solid baseline localization on larger objects. However, visual inspection reveals recurring false positives on background structures with rectangular geometry (e.g., road signs).
* **Long-Range Bottleneck (`200–400 m`):** Detection rate and mAP drop below `6%` on `train_A`. This is driven by two primary factors:
1. **Spatial Downsampling:** At `300–400 m`, vehicles span roughly `8–15 px`, losing critical feature representation by the `P3/8` detection head.
2. **Pseudo-Label Noise:** Lowering the RF-DETR teacher threshold to `0.1` introduced false positives and missed detections in the ground-truth labels, degrading supervision quality.



---

## Future Improvements

1. **Architecture Enhancements for Small Objects:** Add a high-resolution **`P2/4`** detection head (while adjusting channel widths to stay under the `500k` parameter budget) or use `SAHI` (Slicing Aided Hyper Inference) for distant road segments.
2. **Higher-Quality Pseudo-Labeling:** Replace low-threshold raw predictions with a larger teacher model (e.g., `RF-DETR-Large` at higher input resolution) combined with manual verification on difficult far-range clips.
3. **Hard Negative Mining:** Include background crops containing road signs, guardrails, and streetlights without vehicles to reduce false alarm rates.

---

## Acknowledgments

* AI tools were utilized for template code generation, model architecture exploration, and documentation structuring.