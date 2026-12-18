# Lab 02: Classical Machine Learning Pipeline

**Problem:** Predict whether a student will Dropout, remain Enrolled, or Graduate using the Student Dropout and Academic Success dataset.

**Author:** Roasa, Andrei Joaquin

**Goal:** Build supervised machine learning pipelines without data leakage and compare Logistic Regression and Random Forest using accuracy, precision, recall, and F1-score.

## Leakage Prevention Rules

1. Split the dataset into training, validation, and testing sets before fitting the models.
2. Apply preprocessing inside the scikit-learn pipeline to prevent data leakage.
3. Use the training set to train the models and the validation set to compare hyperparameter settings.
4. Keep the testing set separate and use it only for the final model evaluation.
5. Use stratified splitting to maintain similar class proportions across the datasets.

## 1. Load and Explore the Dataset

```python
from ucimlrepo import fetch_ucirepo
import pandas as pd

# Load the UCI Student Dropout dataset
ds = fetch_ucirepo(id=697)

# Separate features and target
X = ds.data.features
y = ds.data.targets.iloc[:, 0]

# Explore the dataset
print("Dataset shape:", X.shape)
print("\nClass distribution:")
print(y.value_counts(normalize=True).round(3))

print("\nColumn data types:")
print(X.dtypes.value_counts())
```

**Dataset shape:** 4,424 records and 36 features.

### Class Distribution

| Class | Percentage |
|---|---:|
| Graduate | 49.9% |
| Dropout | 32.1% |
| Enrolled | 17.9% |

The dataset is imbalanced because the three classes have different proportions. The Dropout class is especially important for an early-warning system because identifying students at risk of leaving school allows institutions to provide early support and intervention.

## 2. Dataset Splitting

The dataset was divided into training, validation, and testing sets using stratified splitting.

```python
from sklearn.model_selection import train_test_split

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40,
    stratify=y, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,
    stratify=y_temp, random_state=42
)
```

### Dataset Split Results

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 2,654 | 60% |
| Validation | 885 | 20% |
| Testing | 885 | 20% |
| **Total** | **4,424** | **100%** |

## 3. Build Machine Learning Pipelines

Preprocessing was placed inside the pipeline to prevent data leakage.

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

numeric_cols = X.select_dtypes(include="number").columns

pre = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols)
])

models = {
    "logreg": Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(
            max_iter=3000,
            class_weight="balanced"
        ))
    ]),

    "forest": Pipeline([
        ("pre", pre),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42
        ))
    ])
}
```

## 4. Hyperparameter Tuning

Both models were evaluated using the validation set. Macro-averaged precision, recall, and F1-score were used to compare their performance across the three classes.

### Logistic Regression Results

| C | Accuracy | Precision | Recall | F1-score |
|---:|---:|---:|---:|---:|
| 0.1 | 0.7458 | 0.7196 | 0.7233 | 0.7102 |
| 1 | 0.7469 | 0.7211 | 0.7254 | 0.7116 |
| 10 | 0.7480 | 0.7208 | 0.7252 | 0.7118 |

### Random Forest Results

| max_depth | Accuracy | Precision | Recall | F1-score |
|---:|---:|---:|---:|---:|
| None | 0.7661 | 0.7093 | 0.6696 | 0.6781 |
| 10 | 0.7718 | 0.7308 | 0.7259 | 0.7257 |
| 20 | 0.7729 | 0.7216 | 0.6785 | 0.6888 |

### Selected Model

Random Forest with `max_depth=10` was selected because it achieved the highest validation macro F1-score of 0.7257 among the tested configurations.

## 5. Final Model Evaluation

The selected Random Forest model was trained using the combined training and validation sets and evaluated on the testing set.

### Final Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Dropout | 0.86 | 0.73 | 0.79 | 284 |
| Enrolled | 0.50 | 0.56 | 0.53 | 159 |
| Graduate | 0.83 | 0.87 | 0.85 | 442 |
| Macro Average | 0.73 | 0.72 | 0.72 | 885 |
| Weighted Average | 0.78 | 0.77 | 0.77 | 885 |

**Overall Accuracy: 77%**

### Confusion Matrix

```text
[[208  43  33]
 [ 23  89  47]
 [ 11  47 384]]
```

| Actual / Predicted | Dropout | Enrolled | Graduate |
|---|---:|---:|---:|
| Dropout | 208 | 43 | 33 |
| Enrolled | 23 | 89 | 47 |
| Graduate | 11 | 47 | 384 |

## 6. Interpretation

The Random Forest model achieved an overall accuracy of 77% on the test dataset. It performed best in identifying Graduate students, with an F1-score of 0.85, while the Enrolled class had the lowest F1-score of 0.53. For the early-warning system, the model achieved a recall of 0.73 for Dropout students, correctly identifying 208 out of 284 actual dropout cases, although some at-risk students were still missed.

## 7. Conclusion

Based on the validation results, Random Forest with a maximum depth of 10 provided the best macro F1-score among the tested models. The final evaluation showed that the model can identify Dropout and Graduate students reasonably well, but its performance in identifying Enrolled students still needs improvement. Future improvements could focus on reducing misclassification between the Enrolled class and the other student outcomes.