import os
import pandas as pd
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

def main():
    # Inside MLProject, the data is expected to be in breast_cancer_preprocessing
    data_path = os.path.join('breast_cancer_preprocessing', 'data_processed.csv')
    
    # Load data
    print(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    X = df.drop(columns=['target'])
    y = df['target']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Enable MLflow autolog
    mlflow.sklearn.autolog()
    
    with mlflow.start_run(run_name="ci_pipeline_rf_model"):
        # Train model
        print("Training model...")
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate
        score = model.score(X_test, y_test)
        print(f"Model accuracy: {score:.4f}")

if __name__ == "__main__":
    main()
