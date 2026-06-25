## Installation Instruction
We use Python 3.10, PyTorch 1.11.0 (CUDA 11.8 build).
The codebase is built on [Detectron2](https://github.com/facebookresearch/detectron2).

```angular2
conda create -n cta_od python=3.10
conda activate cta_od
bash install_deps.sh
```
## Dataset Preparation

Please follow dataset structure below.

1. Coco & coco-corruption
    ```
    - coco
        - train2017
        - val2017
        - val2017-snow
        - val2017-frost
        ...
    ```

## Model Checkpoints and Feature Statistics

You can download the following assets via [Link](https://drive.google.com/drive/folders/1CrsCu2eJ0ShuVgWsiFYYIyaG9-AE0qu8?usp=drive_link).
- Source Model checkpoints
- Feature Statistics
- Dataset (COCO-Corrupted, 15 corruption type)

## Run Test-Time Adaptation
```angular2
# coco -> coco-corrupted
bash scripts/coco_adapt.sh

```