# Federated Learning-Based Prediction of Natural Calamities Using Distributed Sensor Networks

## Author

**D Kanisha**  
B.Tech Artificial Intelligence  
VIT Chennai

---

## Overview

This project implements a Federated Learning-based framework for predicting natural disasters such as floods and earthquakes using distributed sensor network data.

The system trains local machine learning models independently and combines model parameters using the Federated Averaging (FedAvg) algorithm without sharing raw data, thereby ensuring privacy and scalability.

---

## Objectives

- Predict flood occurrence using environmental parameters.
- Predict earthquake events using seismic parameters.
- Simulate Federated Learning using multiple clients.
- Compare Baseline and Federated Learning models.
- Visualize performance through various graphs.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn

---

## Dataset Information

### Flood Dataset

Records: 10,000

Features:

- Latitude
- Longitude
- Rainfall
- Temperature
- Humidity
- River Discharge
- Water Level
- Elevation
- Land Cover
- Soil Type
- Population Density
- Infrastructure
- Historical Floods

Target:

- Flood Occurred

### Earthquake Dataset

Records: 2,719

Features:

- Origin Time
- Latitude
- Longitude
- Depth
- Magnitude
- Location

Target:

- Earthquake Classification

---

## Methodology

### Data Preprocessing

- Missing Value Analysis
- One-Hot Encoding
- Feature Scaling using StandardScaler
- Train-Test Split

### Baseline Model

- Logistic Regression

### Federated Learning Simulation

- Dataset divided into 4 clients
- Local model training
- FedAvg aggregation
- Global model evaluation

---

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve

---

# Flood Dataset Results

## Baseline vs Federated Model Comparison

![Flood Bar Chart](flood_bar_chart.png)

---

## Performance Trend Comparison

![Flood Trend](flood_trend_graph.png)

---

## Performance Heatmap

![Flood Heatmap](flood_heatmap.png)

---

## Confusion Matrix

![Flood Confusion Matrix](flood_confusion_matrix.png)

---

## ROC Curve

![Flood ROC Curve](flood_roc_curve.png)

---

## Precision Recall Curve

![Flood Precision Recall](flood_precision_recall.png)

---

## Feature Importance

![Flood Feature Importance](flood_feature_importance.png)

---

# Earthquake Dataset Results

## Earthquake Model Comparison

![Earthquake Comparison](earthquake_bar_chart.png)

---

## Earthquake Performance Trend

![Earthquake Trend](earthquake_trend_graph.png)

---

## Earthquake Heatmap

![Earthquake Heatmap](earthquake_heatmap.png)

---

## Performance Difference

![Earthquake Difference](earthquake_performance_difference.png)

---

## Results Summary

### Flood Dataset

| Metric | Baseline | Federated |
|----------|----------|----------|
| Accuracy | 0.499 | 0.503 |
| Precision | 0.515 | 0.518 |
| Recall | 0.545 | 0.555 |
| F1 Score | 0.530 | 0.536 |

### Earthquake Dataset

| Metric | Value |
|----------|----------|
| Accuracy | 0.829 |
| Precision | 0.841 |
| Recall | 0.983 |
| F1 Score | 0.907 |

---

## Project Structure

```text
disaster_kani/
│
├── main.py
├── flood.csv
├── earthquake.csv
│
├── flood_bar_chart.png
├── flood_trend_graph.png
├── flood_heatmap.png
├── flood_confusion_matrix.png
├── flood_roc_curve.png
├── flood_precision_recall.png
├── flood_feature_importance.png
│
├── earthquake_bar_chart.png
├── earthquake_trend_graph.png
├── earthquake_heatmap.png
├── earthquake_performance_difference.png
│
└── README.md
```

---

## Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## Run Project

```bash
python main.py
```

---

## Conclusion

The Federated Learning model achieved slightly better performance than the baseline model while maintaining data privacy by sharing model parameters instead of raw data. This demonstrates the potential of Federated Learning for large-scale disaster prediction systems.