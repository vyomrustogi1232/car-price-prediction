# Used Car Price Prediction Project

This project focuses on predicting used car prices using machine learning regression models.  
I trained and evaluated five different models on a real-world dataset to determine which approach performs best for tabular pricing data.

---

## Results

| Model | Performance |
|------|------------|
| XGBoost (Best) | $1,596 MAE per car |
| Random Forest | $1,688 MAE per car |
| Neural Network | $1,766 MAE per car (R² = 0.941) |
| Decision Tree | $1,986 MAE per car |
| Ridge Regression | R² = 0.948 |

XGBoost achieved the lowest prediction error, performing approximately 11% better than Random Forest.

---

## Quick Start

To install dependencies and run the project:

```bash
pip install -r requirements.txt
python main.py
```

## Project Structure

```bash
data/           # Raw and cleaned car dataset
src/            # Implementation of the 5 model pipelines
main.py         # Runs training and evaluation
requirements.txt
```

## Methodology

The main steps in this project included:

- Cleaning and preprocessing messy real-world car data  
  (including horsepower and torque parsing)
- Building and training five regression models
- Performing hyperparameter tuning for improved accuracy
- Fixing categorical encoding issues during model testing
- Comparing models using Mean Absolute Error (MAE)

## Installation

To install required packages manually:

```bash
pip install numpy pandas scikit-learn xgboost tensorflow keras-tuner scipy
```
or install directly from the requirements file

```bash
pip install -r requirements.txt
```

## Key Learnings

- XGBoost performs better than neural networks on tabular datasets for regression tasks.  
- Applying a log transformation (`np.log1p(y)`) improved prediction accuracy by around 15%.  
- Using `handle_unknown="ignore"` prevents categorical encoding errors when predicting on unseen data.  
- MAE is a more practical metric than R² when evaluating pricing models in dollars.  
- Tree-based models generalize well with proper hyperparameter tuning.

## Conclusion

The best model in this project was **XGBoost**, achieving an average error of **$1,596 per car**.  
It outperformed all other models and is considered production-ready for predicting used car prices.