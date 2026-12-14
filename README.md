# Constellation Object Detection

Research code for preparing Constellation dataset splits and training and evaluating object detectors for two classes: **vehicle** and **pedestrian**. The main workflow uses Ultralytics YOLO. The repository also contains SAHI sliced-inference experiments and a CFINet Faster R-CNN configuration.

The data used for model training, validation, and testing is located in the configs dataset. We had to split the data from the original study (https://huggingface.co/datasets/mehmetkeremturkcan/constellation_urban_intersection_dataset) to create a validation set. This was done through the configs/split_data.py file and the output in the configs/constellation_dataset_clean. 

The model pipeline goes through training, validation, and then testing. The models are trained with the training/ultralytics/train_script.py. This produces the best weights and parameters for the model over multiple epochs of training. These runs are saved in the runs folder. Then the model is evaluated with the evaluation/full_sahi_eval.py script. This produces results in the full_sahi_evaluation folder. 

After this the model is then tested on the specialized weather conditions located in the configs/scenarios_data. The evaluation/full_sahi_eval.py script was used with the scenarios_data path specified. This produced results in the full_sahi_evaluation folder. 

For the models that we trained and evaluated the training/ultralytics folder contains a train_script.py and train_script_augmented.py. The train_script.py was used for the baseline model, while the train_script_augmented.py was used for the augmented_w2-2 model. The best.pt files could not be uploaded to GitHub due to file size restrictions. In order to recreate these files locally, run each version of the file before the evaulation files. 


## Repository layout

- `constellation_scenarios/` — match image/label pairs and create balanced samples across conditions.
- `configs/` — dataset configuration, annotations, class names, and a train/validation split utility.
- `training/ultralytics/` — YOLO training script.
- `training/cfinet/` — CFINet configuration and setup instructions.
- `evaluation/` — Ultralytics validation and COCO/SAHI evaluation code.
- `pretrained/` — pretrained model files used by scripts.
- `runs/`, `full_sahi_evaluation/`, `wandb/` — experiment outputs, plots, and logs.

## Dataset preparation

### Match images and labels

The matching utility expects `images/<condition>/` and `labels/<condition>/` directories under its root. It matches files by stem, writes `matched_pairs.csv`, and copies matched pairs into `clean/`.

From the repository root:

```bash
python constellation_scenarios/match_and_clean.py --root constellation_scenarios
```

To write the CSV without copying files:

```bash
python constellation_scenarios/match_and_clean.py \
  --root constellation_scenarios \
  --no-copy
```

The output directory must not already exist. Use `--out` to select a different output directory.

### Create a balanced sample

After matching, sample the same number of pairs per condition. By default, the script uses the size of the smallest condition and a fixed seed of 42.

```bash
python constellation_scenarios/sample_balanced.py \
  --root constellation_scenarios \
  --src clean
```

To set the sample size and seed:

```bash
python constellation_scenarios/sample_balanced.py \
  --root constellation_scenarios \
  --src clean \
  --n 300 \
  --seed 7
```

Use `--no-copy` to write the balanced CSV without copying image and label files. The output directory must not already exist.

### Create a validation split

`configs/split_data.py` moves a seeded portion of the training images and matching YOLO-format labels into validation directories. It expects data under `configs/constellation_dataset/`.

```bash
python configs/split_data.py
```

This operation **moves files** out of the training split. Check the dataset and back it up before running.

## Training

The YOLO dataset configuration is `configs/constellation.yaml`. It defines train, validation, and test image paths and the two class names. Its paths are machine-specific and must be updated for your environment.

`training/ultralytics/train_script.py` contains editable model, dataset, and training settings. Its paths are also machine-specific; update them before running:

```bash
python training/ultralytics/train_script.py
```

YOLO training requires PyTorch and Ultralytics. The script also uses Weights & Biases (`wandb`) for experiment logging. See `runs/yolov8x_constellation_augment_w2-2/args.yaml` for a recorded training configuration.

After the training file is finished, it uploads files to the runs folder. The best.pt file is used later in the evaluation pipeline when comparing the different models. 

## Evaluation

`evaluation/full_sahi_eval.py` evaluates YOLO predictions against COCO-format annotations. Update the weights, image directory, annotation JSON, and output directory paths in the script before running:

```bash
python evaluation/full_sahi_eval.py
```

Full-frame inference is enabled by default. SAHI sliced-prediction functions are included, but the SAHI execution block in `main` is commented out. The script reports COCO metrics and can save a confusion-matrix plot.

`evaluation/ultralytics/evaluation.py` runs Ultralytics validation for each model file in its configured weights directory. Update the model directory and dataset paths before running it.

For a small SAHI smoke test, `test_sahi.py` downloads a demo image and YOLOv8n weights, runs sliced inference, and exports visual results:

```bash
python test_sahi.py
```

The smoke test requires network access for its downloads. See [SahiREADME.md](SahiREADME.md) for the documented GPU environment setup.

## CFINet

The repository includes a CFINet Faster R-CNN configuration at `training/cfinet/faster_rcnn_r50_fpn_cfinet_1x_cosmos.py`. It expects the external CFINet/MMDetection project and a COCO-format dataset. See [training/cfinet/README.md](training/cfinet/README.md) for setup and training instructions.

## Dependencies and data

Install the project packages with:

```bash
python -m pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with your CUDA environment. CFINet uses a separate environment; see its setup instructions below.

Dataset files, pretrained weights, and experiment outputs can be large. Use Git LFS or external storage for large model and data files, and check storage quotas before uploading them.
