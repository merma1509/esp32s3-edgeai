# TinyML on ESP32S3 MCU

TinyML-based environmental anomaly detection system for climate early warning applications on resource-constrained IoT devices.

## Overview

This project explores the deployment of lightweight machine learning models on ESP32-S3 microcontrollers to detect environmental risks directly on-device. The system uses sensor data such as temperature, humidity, pressure, rainfall, and soil moisture to perform real-time inference without relying on cloud connectivity.

## Technologies

* Python
* Scikit-Learn
* PyTorch
* TensorFlow Lite
* ESP32-S3
* TinyML

## Results

* Random Forest: 96% accuracy
* PyTorch Model: 88% accuracy
* Quantized TFLite Model: 37–45% accuracy
* Inference Latency: ~40 ms
* Model Size: ~21 KB

