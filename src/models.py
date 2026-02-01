from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from src.utils import get_features, get_params
import tensorflow as tf
from tensorflow.keras.models import Sequential #type: ignore
from tensorflow.keras.layers import Dense #type: ignore
from tensorflow.keras.regularizers import l2 #type: ignore
from tensorflow.keras.optimizers import Adam #type: ignore

def create_ridge_regression_pipeline(poly=False):

    # Make and return the pipeline
    if poly:
        return Pipeline([
            ('poly', PolynomialFeatures(include_bias=False)),
            ('ridge', Ridge(random_state=42))
        ])
    else:
        return Pipeline([
            ('ridge', Ridge(random_state=42))
        ])   

def create_decision_tree_pipeline(random_state=42):

    # Make the pipeline
    pipeline = Pipeline([
        ('tree', DecisionTreeRegressor(random_state=random_state))
    ])

    # Return the pipeline
    return pipeline

def create_random_forest_pipeline(random_state=42):
    
    # Make the pipeline
    pipeline = Pipeline([
        ('rf', RandomForestRegressor(random_state=random_state))
    ])

    # Return the pipeline 
    return pipeline 

def create_xgboost_pipeline(random_state=42):
    
    # Create the xgb object
    xgb = XGBRegressor(
        objective='reg:squarederror',
        eval_metric='mae',
        random_state=random_state,
        n_jobs=-1
    )

    # Make the pipeline
    pipeline = Pipeline([
        ('xgb', xgb)
    ])

    # Return the pipeline
    return pipeline

def create_neural_network(hp):

    # Get the parameters
    L2_LAMBDA, RANDOM_SEED = get_params()

    # Make the random seed
    tf.random.set_seed(RANDOM_SEED)

    # Make the model
    model = Sequential()

    # Choose the number of hidden layers
    n_layers = hp.Int("n_layers", min_value=1, max_value=5, step=1)

    # Input layer + hidden layers (ReLU stays the same)
    for i in range(n_layers):
        units = hp.Int(f"units_{i}", min_value=32, max_value=512, step=32) 
        model.add(
            Dense(
                units=units,
                activation='relu',  
                kernel_regularizer=l2(L2_LAMBDA)
            )
        )
    
    # Output layer for REGRESSION 
    model.add(Dense(1))

    # Learning rate for regression
    learning_rate = hp.Float("learning_rate", 1e-4, 1e-2, sampling="log")

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='mse', 
        metrics=['mae'] 
    )

    # Return the model
    return model
