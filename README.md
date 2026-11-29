# 🧠 TriModalGait: Vision-Based Frailty & Fall Risk Assessment via Multimodal Gait Fusion

## 1) Project Description

In this project, a non-invasive, sensor-free computer vision and machine learning framework (**TriModalGait**) was developed to assess geriatric **frailty status** (Robust vs. Non-Robust) and **fall risk level** (Low vs. Elevated) from dual-view RGB walking videos. Conventional clinical assessments (such as Fried's Phenotype, FRAIL scale, JHFRAT, and Timed Up and Go) rely on manual observation by specialists or wearable sensors, which can be time-consuming, costly, and subjective.

This project utilizes a self-collected clinical dataset (**DuViewGait**) comprising **105 participants** aged 40 to 87 in Malaysia, recorded simultaneously from **front (frontal plane)** and **side (sagittal plane)** smartphone cameras (30 FPS) during a 3-meter Timed Up and Go (TUG) walking test. 

* **Frailty Distribution:** 36 Robust, 69 Non-Robust (Pre-frail + Frail)
* **Fall Risk Distribution:** 50 Low-Risk, 55 Elevated-Risk (Moderate + High)

*(Note: raw participant videos and survey records are kept private. An sample feature schema is provided in `/sample_data` to demonstrate the extracted feature structure.)*

![TUG Setup](assets/TUG_test.png)

---

## 2) System Architecture & Methodology

**Project Type:** Individual Final Year Project (Bachelor of Computer Science (Hons) in Artificial Intelligence, Multimedia University)

I architected and implemented the end-to-end pipeline from raw video preprocessing to multimodal decision fusion:

1. **Pose Estimation & Signal Preprocessing:** Extracted 17 keypoints per frame using **AlphaPose (Halpe-26)**, corrected left-right limb flipping and missing detections via temporal interpolation, smoothed trajectories, and segmented signals into 3-second sliding windows (50% overlap) capturing $\ge 2$ complete gait cycles.
2. **Tri-Modal Feature Engineering:**
   * **Kinematic Modality (Spatial Biomechanics):** Extracted 44 frontal features (trunk sway, trunk lean, trunk velocity, pelvic obliquity, hip sway, step width, knee valgus, arm swing symmetry) and 23 sagittal features (knee flexion, hip flexion, step length, angular velocities).
   * **Signal Statistics Modality (Temporal Rhythm):** Extracted 12 statistical descriptors per ankle (step height peak amplitude mean, std, CV, skewness, kurtosis, and inter-peak step timing intervals).
   * **Topological Data Analysis (TDA) Modality (Nonlinear Phase Geometry):** Reconstructed 1D ankle trajectories into 3D phase space via Takens' delay embedding ($\tau = 5, d = 3$) using **Giotto-TDA**, extracting 402-dimensional vector persistence landscapes, Betti curves, and persistence entropy ($H_0, H_1$).
3. **Leakage-Free Validation & Confidence-Aware Late Fusion:** Enforced strict **80/20 stratified subject-level 5-fold cross-validation**. Combined Out-of-Fold (OOF) branch probabilities using **7 late-fusion strategies** (including domain-specific **NF-Pull / Low-Pull Heuristics**, **$\text{AUC}^2$-weighted averaging**, and **Logistic Regression meta-learners**).

**Architecture of TriModalGait**
![TriModalGait Architecture](assets/framework.png)

---

## 3) Language & Tools
Mainly using **Python**, alongside **AlphaPose** for 2D pose estimation and **MATLAB** (`gait_features_from_pose`) for trajectory smoothing.

---

## 4) Results & Explainability Analysis

### Benchmark Comparison (Strict Subject-Level 5-Fold CV)
TriModalGait was benchmarked against a sequential **LSTM** baseline and three state-of-the-art skeleton Graph Convolutional Networks (**ST-GCN**, **2S-AGCN**, **CTR-GCN**) on the exact same 17 keypoints (self-collected small dataset) and cross-validation folds:

| Model | Front Frailty Acc | Side Frailty Acc | Front Fall Risk Acc | Side Fall Risk Acc |
| :--- | :---: | :---: | :---: | :---: |
| LSTM (Baseline) | 61.9% | 59.0% | 50.5% | 54.3% |
| ST-GCN | 61.9% | 67.6% | 50.5% | 41.0% |
| 2S-AGCN | 69.5% | 72.4% | 63.8% | 66.7% |
| CTR-GCN | 72.4% | 70.5% | 68.6% | **71.4%** |
| **TriModalGait (Ours)** | **81.0%** | **79.0%** | **74.3%** | 70.5% |

![Fall risk benchmarking](assets/Fall%20risk%20benchmarking.png)
![Frailty benchmarking](assets/Frailty%20benchmarking.png)

### Topological & SHAP Feature Importance Insights
* **Frontal vs. Sagittal Viewpoint:** The **front view** achieved the highest accuracy across both tasks (**81.0%** frailty, **74.3%** fall risk) because frontal-plane lateral stability markers (**trunk sway**, **pelvic obliquity**, **knee separation**, and **arm swing symmetry**) are invisible from the side view.
* **Topological Loop Stability ($H_1$):** In 3D phase space, robust individuals form compact, repeatable cyclic loops with a single dominant $H_1$ point far from the persistence diagram diagonal, whereas non-robust/elevated-risk individuals show diffuse trajectories and fragmented loops due to stride-to-stride instability.

![Phase Space & Persistence Diagram](assets/TDA%20Phase%20space.png)
![Fall Risk SHAP Feature Importance](assets/Fall%20risk%20SHAP.png)
![Frailty SHAP Feature Importance](assets/Frailty%20SHAP.png)
