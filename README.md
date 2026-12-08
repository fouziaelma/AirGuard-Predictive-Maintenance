
# AirGuard — AI-Powered Predictive Maintenance

## Project Overview

AirGuard is an intelligent predictive maintenance platform designed for industrial air compressors. It combines industrial time-series analysis, Deep Learning, and web technologies to identify abnormal equipment behavior and support proactive maintenance decisions.

Developed as part of my Master's degree in Intelligent Systems and Data Science (SID).

## Project Objectives

- Identify abnormal industrial equipment behavior.
- Anticipate potential equipment failures.
- Support maintenance decision-making.
- Improve equipment reliability.
- Transform industrial data into actionable insights.

## Technical Approach

AirGuard integrates two complementary monitoring approaches:

### Threshold-Based Monitoring

- Configurable monitoring thresholds.
- Industrial sensor data analysis.
- Detection of abnormal threshold violations.

### Deep Learning-Based Anomaly Detection

- Temporal Convolutional Network (TCN Autoencoder).
- Time-series preprocessing and feature engineering.
- Anomaly score computation.
- Detection and identification of abnormal episodes.

## Key Features

- Interactive monitoring dashboard.
- Industrial CSV data ingestion.
- Sensor column recognition.
- Time-series visualization.
- Equipment and alert management.
- Automated email notifications.
- Historical analysis tracking.
- CSV, JSON and PDF report export.
- Role-Based Access Control (RBAC).
- Administrator and technician workspaces.
- Audit logging.
- Light and dark interface modes.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch, TCN Autoencoder |
| Backend | FastAPI, REST API |
| Database | SQLite |
| Frontend | HTML, CSS, JavaScript |
| Dataset | MetroPT-3 |


## System Architecture

AirGuard follows a modular architecture integrating industrial data processing, anomaly detection, backend services, database management and interactive visualization.

![AirGuard System Architecture](docs/architecture.png)


## Dataset

The project uses the MetroPT-3 industrial dataset, containing historical sensor measurements from an air compressor system.


## Application Screenshots

### 1. Monitoring Dashboard

Centralized supervision of equipment, alerts and historical analyses.

![Dashboard](docs/dashboard.png)

### 2. Analysis Methods

Two complementary approaches: threshold-based monitoring and Deep Learning-based anomaly detection.

![Analysis Methods](docs/analysis_methods.png)

### 3. Industrial Sensor Mapping

Recognition and mapping of industrial sensor variables from CSV files.

![Sensor Mapping](docs/sensor_mapping.png)

### 4. Threshold-Based Monitoring

Interactive visualization of industrial time series and configurable thresholds.

![Threshold Monitoring](docs/threshold_monitoring.png)

### 5. TCN Autoencoder Configuration

Configuration of the Deep Learning anomaly detection engine.

![TCN Configuration](docs/tcn_configuration.png)

### 6. Anomaly Detection

Visualization of anomaly scores and detected abnormal episodes.

![Anomaly Detection](docs/anomaly_detection.png)

### 7. Alert Management

Alert filtering, monitoring and export functionality.

![Alert Management](docs/alert_management.png)


## Model Performance and Evaluation

AirGuard integrates the pre-trained MetroGuard TCN
Autoencoder engine, evaluated on the MetroPT-3
industrial dataset.

### Evaluation Protocol

- Training windows: 5,033
- Calibration windows: 1,739
- Testing windows: 40,763
- Training epochs: 30
- Random seed: 42

### TCN Autoencoder Performance

| Metric | Result |
|---|---:|
| Early Event Recall | 75% (3/4) |
| Median Lead Time | 15.58 hours |
| Minimum Lead Time | 8.08 hours |
| Maximum Lead Time | 17.75 hours |
| ROC-AUC | 96.18% |
| PR-AUC | 24.19% |
| Alarm Precision | 3.06% |
| False Alarms per Day | 1.26 |
| Time in Alert | 18.15% |
| Anomaly Threshold | 8.425 |

### Model Comparison

| Model | Early Recall | ROC-AUC |
|---|---:|---:|
| Robust Z-Score | 100% | 92.81% |
| PCA | 25% | 96.47% |
| Isolation Forest | 100% | 98.32% |
| TCN Autoencoder | 75% | 96.18% |

### Evaluation Source and Limitations

These benchmark results originate from the
MetroGuard ML v1.0.0 evaluation report and are
not independent AirGuard evaluation results.

The evaluation covers four consolidated air-leak
events from a single industrial air production unit.

The model is intended for research and academic
demonstration. It has not been validated for
production or safety-critical applications.

It does not estimate remaining useful life
or establish the root cause of failures.

## Project Status

Academic project — Functional web application.

## Repository Scope

This repository presents the project architecture, technical documentation, selected source code and application demonstrations.

Certain internal components and confidential files are not included. 


This repository is a technical portfolio showcasing
selected AirGuard components, architecture,
documentation and evaluation results.

It is not a standalone deployment package.
Some application modules, trained model weights
and runtime dependencies are intentionally excluded.

The original MetroGuard engine is available at:
https://github.com/firathdr/metroguard-ml


## Acknowledgments and Third-Party Components

AirGuard integrates the MetroGuard anomaly detection
engine developed by Fırat Yavaş, distributed under
the MIT License.

The AirGuard project focuses on the integration of
the anomaly detection engine into an industrial
maintenance platform, including:

- Industrial data processing and sensor mapping.
- Configurable threshold-based monitoring.
- Backend integration and API services.
- Equipment and alert management.
- Automated email notifications.
- Role-based access control and audit logging.
- Interactive web interface and data visualization.

The original MetroGuard copyright and MIT License
are preserved in the repository.

## Author

**Fouzia El Machichi**

Master's Student — Intelligent Systems and Data Science

Interests: Data Engineering, Artificial Intelligence, Machine Learning and Industrial Analytics.
