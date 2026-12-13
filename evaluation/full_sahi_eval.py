import cv2
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import sahi
import ultralytics
from sahi.predict import get_sliced_prediction
import time

# Configurations
WEIGHTS = Path("runs/detect/ML3_constellation_project/runs/yolov8x_constellation_augment_w2-2/weights/best.pt") # fill with path to best.pt
IMAGE_DIR = Path("constellation_scenarios/balanced/images/day") #Path("configs/constellation_dataset_clean/images/test_split_cleaned") # fill with path to images
GROUND_TRUTH_JSON = Path("configs/annotations/instances_day.json") # fill with path to ground truth annotations
OUTPUT_DIR = Path("full_sahi_evaluation/augmented_day2") # fill with path to where you want eval metrics to be saved
# Make directory for output if doesn't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def get_images(ground_truth_json_path):
    # Load image ids and paths from the COCO ground truth json file
    with open(ground_truth_json_path, 'r') as f:
        data = json.load(f)
    return [(img["id"], IMAGE_DIR / img["file_name"]) for img in data["images"]]

def calculate_iou(box1, box2):
    # Calculates IoU (how much the two bounding boxes overlap)
    
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    inter_area = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    return inter_area / union_area

def plot_coco_confusion_matrix(gt_json_path, dt_json_path, title_suffix="", iou_threshold=0.5, conf_threshold=0.15):
    # Computes, plots, saves confusion matrix matching predictions to ground truth
    
    # Get ground truth path and categories
    coco_gt = COCO(gt_json_path)
    categories = coco_gt.loadCats(coco_gt.getCatIds())
    
    print(categories)
    assert coco_gt.getCatIds() == [0, 1]
    
    cat_id_map = {cat['id']: idx for idx, cat in enumerate(categories)}
    class_names = [cat['name'] for cat in categories] + ['Background']
    num_classes = len(categories)
    
    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)
    
    # Load image predictions
    with open(dt_json_path, 'r') as f:
        all_preds = json.load(f)
        
    all_preds = [p for p in all_preds if p.get('score', 1.0) >= conf_threshold]
    
    img_ids = coco_gt.getImgIds()
    for img_id in img_ids:
        gt_ann_ids = coco_gt.getAnnIds(imgIds=img_id)
        gts = coco_gt.loadAnns(gt_ann_ids)
        preds = [p for p in all_preds if p['image_id'] == img_id]
        
        matched_gts = set()
        preds = sorted(preds, key=lambda x: x.get('score', 0.0), reverse=True)
        
        # Check predicted bounding boxes vs ground truth bounding boxes
        # Keep track of matches/misses for confusion matrix metrics
        for pred in preds:
            pred_box = pred['bbox']
            pred_cat = pred['category_id']
            pred_idx = cat_id_map.get(pred_cat, num_classes)
            
            best_iou = 0.0
            best_gt_idx = -1
            best_gt_ann_id = -1
            
            for gt in gts:
                if gt['id'] in matched_gts:
                    continue
                
                iou = calculate_iou(pred_box, gt['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = cat_id_map.get(gt['category_id'])
                    best_gt_ann_id = gt['id']
            
            if best_iou >= iou_threshold and best_gt_idx != -1:
                cm[best_gt_idx, pred_idx] += 1
                matched_gts.add(best_gt_ann_id)
            else:
                cm[num_classes, pred_idx] += 1
                
        for gt in gts:
            if gt['id'] not in matched_gts:
                gt_idx = cat_id_map.get(gt['category_id'])
                if gt_idx is not None:
                    cm[gt_idx, num_classes] += 1
    
    # Create plot 
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    # Set labels
    plt.title(f'(Day) Augmented Confusion Matrix - {title_suffix} @ IoU {iou_threshold} (Conf >= {conf_threshold})')
    plt.ylabel('Ground Truth')
    plt.xlabel('Predicted')
    
    # Save plot to output folder
    safe_suffix = title_suffix.lower().replace(" ", "_")
    save_path = OUTPUT_DIR / f"confusion_matrix_{safe_suffix}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved confusion matrix plot to: {save_path}")
    plt.close()

def predict_full_frame(images, conf=0.05):
    # Run standard full frame YOLO inference
    model = ultralytics.YOLO(WEIGHTS)
    preds = []
    latencies = []

    for img_id, img_path in images:
      # If image path doesn't exist, skip
        if not img_path.exists():
            continue
        
        start_time = time.perf_counter()
        results = model.predict(str(img_path), conf=conf, imgsz=832, verbose=False, device = "cuda:0")[0]
        end_time = time.perf_counter()
        latencies.append(end_time - start_time)

        if results.boxes is None:
            continue

        # Ensures preds are stored in correct COCO reading format
        for (x1, y1, x2, y2), score, cls in zip(results.boxes.xyxy.tolist(), results.boxes.conf.tolist(), results.boxes.cls.tolist()):
            preds.append({
                "image_id": img_id,
                "category_id": int(cls),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(score)
            })
    return preds, latencies

def predict_sahi(images, conf=0.05, slice_size=800, overlap=0.20):
    # Run SAHI inference
    
    category_mapping = {
        '0': 'vehicle',
        '1': 'pedestrian'}
        
    model = sahi.AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(WEIGHTS),
        confidence_threshold=conf,
        image_size=832,
        category_mapping = category_mapping,
        device = "cuda:0"
    )

    preds = []
    latencies = []

    for img_id, img_path in images:
      # If image path does not exist, skip
        if not img_path.exists():
            continue
        # Ensure images are in RGB format for SAHI
        img_rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)

        start_time = time.perf_counter()
        result = get_sliced_prediction(
            image=img_rgb,
            detection_model=model,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            perform_standard_pred=True,
            postprocess_type="NMS",
            postprocess_match_metric="IOU",
            postprocess_match_threshold=0.50,
            verbose=False
        )
        end_time = time.perf_counter()
        latencies.append(end_time - start_time)

        for obj in result.object_prediction_list:
            b = obj.bbox
            # Ensure preds are in COCO format
            preds.append({
                "image_id": img_id,
                "category_id": int(obj.category.id),
                "bbox": [float(b.minx), float(b.miny), float(b.maxx - b.minx), float(b.maxy - b.miny)],
                "score": float(obj.score.value)
            })
    return preds, latencies

def evaluate(detections_json_path):
    # Score prediction json with pycocotools
    with open(detections_json_path, 'r') as f:
        preds = json.load(f)

    if not preds:
        print(f"No predictions found in {detections_json_path}. Cannot evaluate.")
        return None

    coco_ground_truth = COCO(GROUND_TRUTH_JSON)
    coco_detections = coco_ground_truth.loadRes(preds)

    # All classes
    print("All class evaluation")
    evaluator = COCOeval(coco_ground_truth, coco_detections, iouType="bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    overall_eval = evaluator.stats[0]
    overall_ap50 = evaluator.stats[1]

    # Vehicle evaluation
    print("\nVehicle evaluation")
    evaluator_vehicle = COCOeval(coco_ground_truth, coco_detections, iouType="bbox")
    evaluator_vehicle.params.catIds = [0]
    evaluator_vehicle.evaluate()
    evaluator_vehicle.accumulate()
    evaluator_vehicle.summarize()

    vehicle_eval = evaluator_vehicle.stats[0]
    vehicle_ap50 = evaluator_vehicle.stats[1]

    # Pedestrian evaluation
    print("\nPedestrian evaluation")
    evaluator_pedestrian = COCOeval(coco_ground_truth, coco_detections, iouType="bbox")
    evaluator_pedestrian.params.catIds = [1]
    evaluator_pedestrian.evaluate()
    evaluator_pedestrian.accumulate()
    evaluator_pedestrian.summarize()

    pedestrian_eval = evaluator_pedestrian.stats[0]
    pedestrian_ap50 = evaluator_pedestrian.stats[1]

    return overall_eval, overall_ap50, vehicle_eval, vehicle_ap50, pedestrian_eval, pedestrian_ap50

if __name__ == "__main__":
  # Ensure correct paths exists before running
    if WEIGHTS and IMAGE_DIR.exists() and Path(GROUND_TRUTH_JSON).exists():
        images = get_images(GROUND_TRUTH_JSON)

        # Run full frame inference
        full_path = OUTPUT_DIR / "full_frame.json"
        full_preds, full_latencies = predict_full_frame(images)
        full_path.write_text(json.dumps(full_preds))
        print("Full Frame Results")
        evaluate(full_path)
        plot_coco_confusion_matrix(GROUND_TRUTH_JSON, full_path, title_suffix="Full Frame")
        avg_full_latency = np.mean(full_latencies)
        print(f'Full Frame Avg Latency: {avg_full_latency*1000:.2f} ms per image')

        # Run sahi inference
        #sahi_path = OUTPUT_DIR / "sahi.json"
        #sahi_preds, sahi_latencies = predict_sahi(images)
        #sahi_path.write_text(json.dumps(sahi_preds))
        #print("\nSAHI EVAL RESULTS")
        #evaluate(sahi_path)
        #plot_coco_confusion_matrix(GROUND_TRUTH_JSON, sahi_path, title_suffix="SAHI")
        #avg_sahi_latency = np.mean(sahi_latencies)
        #print(f'SAHI Avg Latency: {avg_sahi_latency*1000:.2f} ms per image')
        
    else:
        print("WEIGHTS, IMAGE_DIR, and GROUND_TRUTH_JSON paths do not exist")