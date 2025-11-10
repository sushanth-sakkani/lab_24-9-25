import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

import lime
import lime.lime_tabular

def load_dataset(file_path):
    df = pd.read_csv(file_path)
    return df

def preprocess_and_split(df, target_col="Call_Type"):
    df = df.dropna(subset=[target_col])

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Encode target if it is categorical (avoid single-class issues)
    if y.nunique() > 1:
        y = LabelEncoder().fit_transform(y)
    else:
        raise ValueError("Target column contains only one class, cannot perform classification.")

    numeric_features = X.select_dtypes(include=[np.number]).columns
    categorical_features = X.select_dtypes(exclude=[np.number]).columns

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return preprocessor, X_train, X_test, y_train, y_test

def build_stacking_classifier(preprocessor):
    base_estimators = [
        ("rf", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("svc", SVC(probability=True, kernel="rbf", random_state=42)),
        ("gb", GradientBoostingClassifier(random_state=42))
    ]

    final_estimator = LogisticRegression(max_iter=1000)

    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", StackingClassifier(
            estimators=base_estimators,
            final_estimator=final_estimator,
            cv=5
        ))
    ])

    return clf

def train_and_evaluate(clf, X_train, X_test, y_train, y_test):
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    return acc, report, clf

def explain_with_lime(clf, X_train, X_test, sample_index=0):
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=X_train.columns,
        class_names=[str(cls) for cls in np.unique(clf.named_steps['classifier'].classes_)],
        mode="classification"
    )

    exp = explainer.explain_instance(
        data_row=X_test.iloc[sample_index],
        predict_fn=clf.predict_proba
    )

    return exp

if __name__ == "__main__":
    file_path = "20231225_dfall_obs_data_and_spectral_features_revision1_n469.csv"

    df = load_dataset(file_path)
    preprocessor, X_train, X_test, y_train, y_test = preprocess_and_split(df)

    clf = build_stacking_classifier(preprocessor)

    accuracy, report, trained_clf = train_and_evaluate(clf, X_train, X_test, y_train, y_test)

    print("\n===== MODEL PERFORMANCE =====")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:\n", report)

    print("\n===== LIME EXPLANATION (SAMPLE 0) =====")
    lime_exp = explain_with_lime(trained_clf, X_train, X_test, sample_index=0)
    lime_exp.save_to_file("lime_explanation_sample0.html")
    print("LIME explanation saved to lime_explanation_sample0.html")

