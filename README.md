# Industrial AI Quality Inspector

CNN-based visual anomaly detection and pixel-level defect localization on MVTec AD (`bottle`).

## Model Benchmark Comparison

| Model                   |   Params |   Train Time (s) | Val Acc   |   Img AUROC |   Img AP | Px AUROC   | Px AP   | Dice   | IoU    |   Latency (ms) |   Mem (MB) |
|:------------------------|---------:|-----------------:|:----------|------------:|---------:|:-----------|:--------|:-------|:-------|---------------:|-----------:|
| BaselineCNN (Scratch)   |    23714 |            25.57 | 0.2381    |      0.4875 |   0.7803 | -          | -       | -      | -      |          23.92 |     118.15 |
| DeepCNN (BN+Drop)       |   405474 |            37.8  | 0.8095    |      0.9094 |   0.9737 | -          | -       | -      | -      |          24.37 |     278.57 |
| ResNet18 (Frozen)       |     1026 |            22.41 | 0.881     |      0.9875 |   0.9963 | -          | -       | -      | -      |          25.23 |     191.28 |
| ResNet18 (Fine-Tune)    | 11177538 |            23.1  | 0.9048    |      1      |   1      | -          | -       | -      | -      |          24.76 |     366.64 |
| EfficientNet-B0 (FT)    |  4010110 |            27.68 | 0.8571    |      0.9906 |   0.9973 | -          | -       | -      | -      |          25.8  |     395.56 |
| PatchCore (Unsup)       |        0 |            10.5  | -         |      1      |   1      | 0.9785     | 0.6594  | 0.6768 | 0.5115 |          27.95 |    1139.33 |
| Teacher-Student (Unsup) |  2782784 |            98.49 | -         |      1      |   1      | 0.985      | 0.763   | 0.7421 | 0.5899 |          26.03 |     490.41 |

## Visual Anomaly Localization

![Localization Results](localization_results.png)

## Key Highlights
- **Best Unsupervised Model:** `ResNet18` Teacher-Student Distillation (`1.0000` Image AUROC, `0.9850` Pixel AUROC, `0.7421` Dice).
- **Efficiency:** 57% lower peak VRAM (`490.41 MB` vs `1139.33 MB` for `PatchCore`) at `27.11 ms/img` on Tesla T4.
- **Deployment:** Gradio web interface (`app.py`) + exported weights (`student_bottle_ad.pth`, `10.66 MB`).
