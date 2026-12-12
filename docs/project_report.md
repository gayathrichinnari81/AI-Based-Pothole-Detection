# AI-Based Pothole Detection Using YOLOv8

**Problem:** Potholes cause accidents and vehicle damage, and manual road inspection is slow.

**Objective:** Detect potholes in road images and videos automatically.

**Dataset:** Annotated pothole images (Kaggle `andrewmvd/pothole-detection`), one class.

**Preprocessing:** Check images, drop invalid boxes and unknown classes, convert Pascal VOC to YOLO, split 70/20/10 (seed 42).

**Model:** YOLOv8n with pretrained weights, fine-tuned on Google Colab.

**Evaluation:** Precision, recall, F1, mAP50, mAP50-95 and confusion matrix on the test split.

**Results:** See `results/metrics.json` after training.

**Limitations:** Small dataset; night, rain, shadows and water-filled potholes may be missed; no depth or severity estimate.

**Future work:** More Indian road data, severity levels, GPS tagging, mobile app.
