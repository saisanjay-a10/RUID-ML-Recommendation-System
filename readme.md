# RUID – Temporal-Aware E-Commerce Recommendation System

## Project Overview

RUID (Recurrent User Interest Drift) is a temporal-aware e-commerce recommendation system designed to predict users' future shopping interests from anonymous browsing sessions.

The system analyses user interaction patterns and predicts category-wise shopping interests to generate adaptive product recommendations.

## Problem Statement

Traditional recommendation systems may not effectively capture changes in user interests over time. RUID aims to address this challenge through sequential learning and temporal behavioural analysis.

## Dataset

- Dataset: Retailrocket E-commerce Dataset
- Data: User interactions, product IDs, timestamps, events and category IDs.

## Methodology

1. Data collection and preprocessing
2. Session-based feature engineering
3. Category-wise RIPS score calculation
4. Sequential dataset preparation
5. LSTM model development
6. Time-Aware LSTM experimentation
7. Model evaluation and baseline comparison
8. Adaptive product recommendation

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Deep Learning
- LSTM
- Time-Aware LSTM
- FastAPI
- HTML,CSS and Java Script

## Model Evaluation

The project evaluates standard LSTM and Time-Aware LSTM approaches against baseline methods using metrics such as MAE, RMSE and HitRate.

Detailed experimental results will be documented here.

## Project Structure

- `frontend/`: User interface
- `backend/`: Backend implementation
- `datasets/`: Datasets used
- `ml_model/`: Trained models

## Future Enhancements

- Improve recommendation accuracy.
- Explore advanced sequential learning architectures.
- Enhance real-time recommendation capabilities.

## Author

Sai Sanjay