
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

## Project Status

Academic project — Functional web application.

## Repository Scope

This repository presents the project architecture, technical documentation, selected source code and application demonstrations.

Certain internal components and confidential files are not included.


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
