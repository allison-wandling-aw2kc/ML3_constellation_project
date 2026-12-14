from ultralytics import YOLO
import numpy as np
import wandb
import os
import albumentations as A

BATCH_SIZE = 3
PROJECT_DIR = './ML3_constellation_project/runs'
DEVICE = 'cuda:0'
N_WORKERS = 8

models_to_train = [
    {
        'dataset': './configs/constellation.yaml',
        'model': './pretraining/yolov8x_visdrone.pt',
        'epochs': 40,
        'run_name': 'yolov8x_constellation_augment_w2-2'
    }
]

# Ultralytics built in augmentations
BASE_AUG = dict(
    mosaic=1.0, close_mosaic=10, mixup=0.0,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    fliplr=0.5, flipud=0.0, degrees=0.0, shear=0.0, perspective=0.0,
    translate=0.1, scale=0.2, bgr=0.5
)

# Original study's albumentations
custom_augmentations = [
    A.RandomResizedCrop(
        size=(832, 832),
        scale=(0.8, 1.0),
        ratio=(0.9, 1.1),
        p=0.2,
    ),
    A.Blur(blur_limit=(3, 9), p=0.1),
    A.MotionBlur(blur_limit=(3, 11), allow_shifted=True, p=0.15),
    A.RandomBrightnessContrast(
        brightness_limit=(-0.3, 0.3),
        contrast_limit=(-0.2, 0.2),
        brightness_by_max=True,
        p=0.2,
    ),
    A.RandomShadow(
        shadow_roi=(0.2, 0, 1, 1),
        num_shadows_range=(2, 4),
        shadow_dimension=3,
        p=0.2,
    ),
    A.RandomRain(
        slant_range=(-10, 10),
        drop_length=35,
        drop_width=1,
        drop_color=(200, 200, 200),
        blur_value=3,
        brightness_coefficient=0.8,
        rain_type="default",
        p=0.15,
    ),
    A.ToGray(p=0.01),
]

# Load a model
def main():
    for model_to_train in models_to_train:
        print(f"[DEBUG] Current working directory: {os.getcwd()}", flush=True)
        
        model = YOLO(model_to_train['model'])  # build a new model from YAML
        config = {
                "EPOCHS": model_to_train['epochs'],
                "BATCH": BATCH_SIZE
            }
        with wandb.init(project='constellation', config=config, name=model_to_train['run_name']) as run:
            model.train(
                data=model_to_train['dataset'], 
                epochs=model_to_train['epochs'], 
                imgsz=832,
                batch=BATCH_SIZE, 
                patience=10,
                project = PROJECT_DIR,
                pretrained=model_to_train.get("pretrained", True),
                cache=False, 
                name = model_to_train['run_name'], 
                device=DEVICE,
                workers=N_WORKERS,
                augmentations=custom_augmentations,
                **BASE_AUG,)

if __name__ == '__main__':
    main()