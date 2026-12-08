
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

The platform follows a modular architecture integrating data preprocessing, anomaly detection, backend services, database management and interactive visualization.

## Dataset

The project uses the MetroPT-3 industrial dataset, containing historical sensor measurements from an air compressor system.

## Project Status

Academic project — Functional web application.

## Repository Scope

This repository presents the project architecture, technical documentation, selected source code and application demonstrations.

Certain internal components and confidential files are not included.

## Author

**Fouzia El Machichi**

Master's Student — Intelligent Systems and Data Science

Interests: Data Engineering, Artificial Intelligence, Machine Learning and Industrial Analytics.
