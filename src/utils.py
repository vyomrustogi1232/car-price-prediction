import pandas as pd

def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

def get_features():

    # Make lists containing the name of the features
    numerical_features = [
        'back_legroom',
        'city_fuel_economy',
        'daysonmarket',
        'engine_displacement',
        'front_legroom',
        'fuel_tank_volume',
        'height',
        'highway_fuel_economy',
        'horsepower',
        'length',
        'maximum_seating',
        'mileage',
        'owner_count',
        'savings_amount',
        'wheelbase',
        'width',
        'year',
        'torque_lbs',
        'torque_rpm',
        'power_hp',
        'power_rpm'
    ]

    categorical_features = [
        'body_type',
        'engine_cylinders',
        'franchise_make',
        'fuel_type',
        'listing_color',
        'transmission',
        'wheel_system'
    ]

    # Return the lists
    return numerical_features, categorical_features

def get_params():
    L2_LAMBDA = 0.01
    RANDOM_SEED = 42

    return L2_LAMBDA, RANDOM_SEED