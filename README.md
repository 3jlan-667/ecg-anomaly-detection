# Latent Size and Generalization in Autoencoder-Based ECG Heartbeat Anomaly Detection

Course project, ARTI 402 Deep Learning, Imam Abdulrahman Bin Faisal University.
Team: Mohammed Sameer Alajlan, Faisal Abdullah Alshehri, Saad Abdulaziz Alshehri, Nawaf Rabee Shahbal, Abbas Abdulaziz Al Thunayan, Mohammed Nasser Al-Marhoon. Paper: [add link or PDF].

A one-dimensional convolutional autoencoder is trained on **normal heartbeats only**
(MIT-BIH part of the Kaggle *ECG Heartbeat Categorization Dataset*). Reconstruction error is the anomaly score.
It is compared with Isolation Forest and One-Class SVM, the latent size is varied (4 to 64), and
generalization is tested on PTB Diagnostic beats.

## Results (reported in the paper)
| Model | MIT-BIH AUC | PTB AUC |
|---|---|---|
| Isolation Forest (tuned) | 0.799 | 0.550 |
| One-Class SVM (tuned) | 0.685 | 0.646 |
| Autoencoder, latent size 8 (5 seeds) | 0.899 ± 0.007 | 0.623 ± 0.012 |
| Autoencoder, latent size 24 (5 seeds) | 0.875 ± 0.007 | 0.711 ± 0.008 |

## Data (not included)
Download the dataset from Kaggle: (https://www.kaggle.com/datasets/shayanfazeli/heartbeat). You need `mitbih_train.csv`, `mitbih_test.csv`,
`ptbdb_normal.csv`, `ptbdb_abnormal.csv` (the notebook accepts them as `.zip` files too).

## Run in Google Colab
1. Open `ECG_Anomaly_Detection.ipynb` in Colab. Runtime > Change runtime type > GPU.
2. Upload the four Kaggle files to `/content`.
3. In the first code cell set `REPO_URL` to this repository's URL (this loads the trained models from `models/`).
4. Runtime > Run all. With the default switches it takes about 10 minutes.

| Switch | Default | Effect |
|---|---|---|
| `RETRAIN_FINAL` | False | True retrains the 10 final models (about 20 min on a T4 GPU) |
| `RUN_LATENT_STUDY` | False | True reruns the latent-size study (about 45 min); False reads `models/experiments_log.csv` |
| `RUN_NO_BOTTLENECK` | True | Trains the single reference model without a bottleneck |

## Reproducibility notes
- Global seed 42. GPU training is not fully deterministic: the same seed can differ by about 0.01 AUC,
  so the repository ships the trained models and results are recomputed from them.
- The "no bottleneck" reference is a single run and varies between runs.
- Tested on Google Colab with TensorFlow [version printed by the first cell] and scikit-learn [version].

## Limitations
The Kaggle version has no patient identifiers (possible train/test leakage), PTB tests healthy versus
diseased beats (a different task from MIT-BIH), and results are not clinical validation.
