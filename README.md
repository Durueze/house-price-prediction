# House Price Prediction

## Project Overview
This project uses Machine Learning to predict house values based on housing characteristics.

## Dataset
California Housing Dataset.

- Records: 20,640
- Features: 8
- Target: Median House Value

## Machine Learning Models
1. Linear Regression
2. Random Forest Regressor

## Model Performance

| Model | MAE | R² |
|---|---:|---:|
| Linear Regression | 0.5332 | 0.5758 |
| Random Forest | 0.3267 | 0.8058 |

Random Forest achieved better performance on the test dataset.

## Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit

## Run Locally

Install dependencies:

`pip install -r requirements.txt`

Train the model:

`python train_model.py`

Launch the application:

`streamlit run streamlit_app.py`

## Application
A Streamlit application for interactive house price prediction.
