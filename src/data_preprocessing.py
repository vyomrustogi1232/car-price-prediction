from src.utils import load_data, get_features
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer

def load_data_preprocessed(random_state=42, encoding=False, encoding_type='one_hot_encoding', cv=False, test_size=0.40, cv_test_size=0.50, subset_size=1000):
    
    # Load the data
    df = load_data(r'data/processed/used_cars_cleaned.csv')

    # Seperate the target
    X = df.drop('price', axis=1)
    y = df['price']

    # Take the subset of the data
    X = X.sample(n=subset_size, random_state=random_state)
    y = y.sample(n=subset_size, random_state=random_state)

    # Split the dataset into train/test/dev datasets
    if cv:

        # Split the dataset into train and test sets
        X_train, x, y_train, y = train_test_split(X, y, test_size=test_size, random_state=random_state)

        # Split dev set
        X_cv,  X_test, y_cv, y_test = train_test_split(x, y, test_size=cv_test_size, random_state=random_state)

        # Delete the temporary variables
        del X, x, y

        data = [X_train, X_cv, X_test, y_train, y_cv, y_test]

    else:

        # Split the data into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

        # Delete the temporary data
        del X, y

        # Make the data list
        data = [X_train, X_test, y_train, y_test]

    # Manage encoding
    if encoding:
        data = encode(data, encoding_type, cv)

    return data
    
def encode(data, encoding_type, cv):
    
    # Split the data
    if len(data) == 4:
        X_train, X_test, y_train, y_test = data
    else:
        X_train, X_cv, X_test, y_train, y_cv, y_test = data

    # Get the feature names
    numerical_features, categorical_features = get_features()

    # Make the transformers
    numerical_transformer = StandardScaler()

    if encoding_type == 'one_hot_encoding':
        categorical_transformer = OneHotEncoder(drop='first', handle_unknown='ignore')
    else:
        categorical_transformer = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)

    # Make the processor
    processor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features),
        ]
    )

    # Transform the features
    if len(data) == 4:
        X_train_transformed = processor.fit_transform(X_train)
        X_test_transformed = processor.transform(X_test)
        datasets = [X_train_transformed, X_test_transformed, y_train, y_test]
    else:
        X_train_scaled = processor.fit_transform(X_train)
        X_cv_scaled = processor.transform(X_cv)
        X_test_scaled = processor.transform(X_test)
        datasets_cv = [X_train_scaled, X_cv_scaled, X_test_scaled, y_train, y_cv, y_test]
    
    # Return the data
    if cv:
        return datasets_cv
    return datasets