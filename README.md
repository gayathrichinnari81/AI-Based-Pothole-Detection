# AI-Based Pothole Detection Using YOLOv8

Detects potholes in road images and videos to help find road damage and reduce accident risk.

## Problem and objectives
Manual road inspection is slow. Goals: train a pothole detector, measure it honestly, and offer a simple web app.

## Method and architecture
Dataset → validation and YOLO conversion → YOLOv8n training → test evaluation → OpenCV inference → Streamlit app

## Dataset and licence
[Pothole Detection on Kaggle](https://www.kaggle.com/datasets/andrewmvd/pothole-detection): 665 images, Pascal VOC boxes, listed as DbCL v1.0. Credit: MakeML. A Roboflow copy credits Atikur Rahman Chitholian and lists ODbL, so check the licence before reuse beyond study. The dataset is not stored in this repository.

## Installation
    pip install -r requirements.txt

## Training (Google Colab GPU)
Open `notebooks/Pothole_Detection_Training.ipynb`, or run:

    python src/preprocessing.py
    python train.py --epochs 50
    python train.py --resume   # only after an interruption

## Testing
    python -m src.evaluation
    python predict.py sample_images/road.jpg

## Web app
    streamlit run app.py
Requires `weights/best.pt`.

## Evaluation metrics
Precision, recall, F1, mAP50, mAP50-95, confusion matrix. Values appear in `results/` after you run the evaluation.

## Screenshots
Add after running the app.

## Limitations and future work
See [the project report](docs/project_report.md).

## References
- [Ultralytics YOLOv8 docs](https://docs.ultralytics.com) (Ultralytics is AGPL-3.0)
- [Streamlit docs](https://docs.streamlit.io)
