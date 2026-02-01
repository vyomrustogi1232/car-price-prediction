from src.data_preprocessing import load_data_preprocessed
from src.models import create_ridge_regression_pipeline, create_decision_tree_pipeline, create_random_forest_pipeline, create_xgboost_pipeline, create_neural_network
from src.utils import get_params
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import randint
from tensorflow.keras.callbacks import EarlyStopping #type: ignore
import keras_tuner as kt #type:ignore
import numpy as np
import warnings

def ridge_regression():
    
    # Load the data
    X_train, X_test, y_train, y_test = load_data_preprocessed(encoding=True, test_size=0.20, subset_size=10000)

    # Create the pipeline
    pipeline = create_ridge_regression_pipeline(poly=True)

    # Define the hyperparameter grid
    param_grid = {
        'poly__degree': [1, 2],
        'ridge__max_iter': [1000, 900, 800, 700, 600, 500, 400, 300, 200 ,100],
        'ridge__alpha': [0.001, 0.01, 0.1, 1, 10, 100, 1000]
    }

    # Grid search
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    # Train
    grid.fit(X_train, y_train)

    # Find the best model
    best_model = grid.best_estimator_

    # Print the best model
    print("Best parameters:", grid.best_params_)
    print("Best CV accuracy:", grid.best_score_)

    # Test evaluation
    test_pred = best_model.predict(X_test)
    test_acc = r2_score(y_test, test_pred)

    # Train evaluation
    train_pred = best_model.predict(X_train)
    train_acc = r2_score(y_train, train_pred)

    # Print the train accuracy
    print(f"Train accuracy: {train_acc}")

    # Print the test score
    print("Test accuracy:", test_acc)

    # Returning the values
    return best_model, test_acc, train_acc

def decision_tree_regressor():
    
    # Load the data
    X_train, X_test, y_train, y_test = load_data_preprocessed(encoding=True, encoding_type='label_encoding', test_size=0.20, subset_size=10000)

    # Make the pipeline
    pipeline = create_decision_tree_pipeline()

    # Define the hyperparameter grid
    param_grid = {
        'tree__max_depth': np.arange(1, 16),
        'tree__min_samples_split': np.arange(2, 11),
        'tree__min_samples_leaf': np.arange(1, 6),
        'tree__criterion': ['squared_error', 'absolute_error']
    }

    # Grid search
    grid = GridSearchCV(
        estimator=pipeline,
        cv=5,
        n_jobs=-1,
        scoring="neg_mean_absolute_error",
        param_grid=param_grid
    )

    # Train
    grid.fit(X_train, y_train)

    # Find the best model
    best_model = grid.best_estimator_

    # Print the best model
    print(f"Best model params: {grid.best_params_}")
    print(f"Best CV MAE: {grid.best_score_}")

    # Evaluate the train set
    train_pred = best_model.predict(X_train)
    train_acc = mean_absolute_error(y_train, train_pred)

    # Evaluate the test set
    test_pred = best_model.predict(X_test)
    test_acc = mean_absolute_error(y_test, test_pred)

    # Print the accuracies
    print(f"Train MAE: {train_acc}")
    print(f"Test MAE: {test_acc}")

    return best_model, test_acc, train_acc

def random_forest():

    # Load the data
    X_train, X_test, y_train, y_test = load_data_preprocessed(encoding=True, encoding_type='label_encoding', test_size=0.20, subset_size=10000)
    
    # Make the pipeline
    pipeline = create_random_forest_pipeline()

    # Make the hyperparameter grid for tuning
    param_grid = {
        'rf__n_estimators': randint(100, 500), 
        'rf__max_depth': [10, 20, 30, None],  
        'rf__min_samples_split': randint(10, 50), 
        'rf__min_samples_leaf': randint(5, 20),  
        'rf__max_features': ['sqrt', 'log2', 0.3], 
        'rf__bootstrap': [True] 
    }

    # Make the grid
    grid = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=50,
        cv=5,
        n_jobs=-1,
        scoring='neg_mean_absolute_error',
        random_state=42,
    )

    # Train
    grid.fit(X_train, y_train)

    # Find the best model
    best_model = grid.best_estimator_

    # Print the best model
    print(f"Best model params: {grid.best_params_}")
    print(f"Best CV MAE: {grid.best_score_}")

    # Evaluate the train set
    train_pred = best_model.predict(X_train)
    train_acc = mean_absolute_error(y_train, train_pred)

    # Evaluate the test set
    test_pred = best_model.predict(X_test)
    test_acc = mean_absolute_error(y_test, test_pred)

    # Print the accuracies
    print(f"Train MAE: {train_acc}")
    print(f"Test MAE: {test_acc}")

    return best_model, test_acc, train_acc

def xgboost():
    
    # Load the data
    X_train, X_test, y_train, y_test = load_data_preprocessed(encoding=True, encoding_type='label_encoding', test_size=0.20, subset_size=10000)

    # Make the pipeline
    pipeline = create_xgboost_pipeline()

    # Make the hyperparameter grid for tuning
    param_grid = {
        "xgb__n_estimators": np.arange(50, 301, 50),        # 50, 100, 150, 200, 250, 300
        "xgb__max_depth": np.arange(2, 10),                 # 2,3,...,9
        "xgb__learning_rate": np.linspace(0.01, 0.3, 5),   # 0.01, 0.08, 0.15, 0.22, 0.3
        "xgb__subsample": np.linspace(0.7, 1.0, 4),        # 0.7, 0.8, 0.9, 1.0
        "xgb__colsample_bytree": np.linspace(0.7, 1.0, 4), # 0.7, 0.8, 0.9, 1.0
        "xgb__gamma": [0, 1, 2],                            # small set of options
        "xgb__min_child_weight": [1, 3, 5],
        "xgb__reg_alpha": [0, 0.5, 1],
        "xgb__reg_lambda": [1, 1.5, 2]
    }

    # Make the grid
    grid = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_jobs=-1,
        random_state=42,
        cv=5,
        n_iter=50,
        scoring='neg_mean_absolute_error'
    )

    # Train
    grid.fit(X_train, y_train)

    # Find the best model
    best_model = grid.best_estimator_

    # Print the best model
    print(f"Best model params: {grid.best_params_}")
    print(f"Best CV MAE: {grid.best_score_}")

    # Evaluate the train set
    train_pred = best_model.predict(X_train)
    train_acc = mean_absolute_error(y_train, train_pred)

    # Evaluate the test set
    test_pred = best_model.predict(X_test)
    test_acc = mean_absolute_error(y_test, test_pred)

    # Print the accuracies
    print(f"Train MAE: {train_acc}")
    print(f"Test MAE: {test_acc}")

    return best_model, test_acc, train_acc

def neural_network():
    
    # Load the data
    X_train_scaled, X_cv_scaled, X_test_scaled, y_train, y_cv, y_test = load_data_preprocessed(encoding=True, cv=True, subset_size=10000)
    L2_LAMBDA, RANDOM_SEED = get_params()

    # Log transform target
    y_train_log = np.log1p(y_train)
    y_cv_log = np.log1p(y_cv) 
    y_test_log = np.log1p(y_test)

    # Setup the tuner
    tuner = kt.RandomSearch(
        create_neural_network, 
        objective='val_mae',   
        max_trials=50,
        executions_per_trial=3,
        directory='keras_tuner_dir',
        project_name='car_price_regression_tuning',  
        overwrite=True,
        seed=RANDOM_SEED
    )

    # Setup early stopping
    early_stop = EarlyStopping(
        monitor='val_mae',       
        patience=50,
        restore_best_weights=True,
        verbose=1,
        mode='min'
    )

    # Run hyperparameter search
    tuner.search(
        X_train_scaled, y_train_log, 
        epochs=200,                  
        validation_data=(X_cv_scaled, y_cv_log),
        callbacks=[early_stop],
        batch_size=128    
    )

    # Get best model & hyperparameters
    best_model = tuner.get_best_models(num_models=1)[0]
    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]

    # Print hyperparameters
    print("Best hyperparameters for Car Price Prediction:")
    print(f"Number of layers: {best_hp.get('n_layers')}")
    for i in range(best_hp.get('n_layers')):
        print(f"Units in layer {i}: {best_hp.get(f'units_{i}')}")
    print(f"Learning rate: {best_hp.get('learning_rate')}")

    # Evaluate on test set
    y_pred_log = best_model.predict(X_test_scaled).flatten()

    # Transform predictions and true values back from log scale
    y_pred = np.expm1(y_pred_log) 
    y_test_original = np.expm1(y_test_log) 

    # Calculate regression metrics (MAE to match XGBoost)
    test_mae = mean_absolute_error(y_test_original, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test_original, y_pred))
    test_r2 = r2_score(y_test_original, y_pred)

    # Print results
    print(f"\nNeural Network Results (vs XGBoost Test MAE=1596):")
    print(f"Test MAE:  {test_mae:.0f} $ per car")
    print(f"Test RMSE: {test_rmse:.0f}")
    print(f"Test R²:   {test_r2:.3f}")

    # Return model, hyperparameters, and metrics
    return best_model, best_hp, test_mae

if __name__ == "__main__":
    best_model, test_acc, train_acc = xgboost()
