
# Decision Trees and Random Forests

This demonstrates how to build and evaluate **tree-based machine learning models** using scikit-learn.  
It uses the **Iris dataset** (a classic dataset of flower measurements).

---

## 📂 Structure
- `dataset/iris.csv` : CSV version of the Iris dataset.
- `src/main.py` : Source code that trains and evaluates Decision Tree and Random Forest models.
- `output/` : Contains results, plots, and saved models.
- `requirements.txt` : Python dependencies.
- `README.md` : Project documentation.

---

## 🚀 What the Source Code Does

### 1. Load Dataset
- Reads the **Iris dataset** with 150 samples and 4 features (sepal length, sepal width, petal length, petal width).
- Target variable = flower species (setosa, versicolor, virginica).

### 2. Train–Test Split
- Splits the dataset into **80% training** and **20% testing** subsets.

### 3. Decision Tree Classifier
- Trains a **Decision Tree** with `max_depth=3` to avoid overfitting.
- Evaluates the model on the test set.
- Saves:
  - Accuracy, classification report, and confusion matrix (`metrics_decision_tree.txt`).
  - A visualization of the tree (`tree_plot.png`).
  - A Graphviz `.dot` file (`tree.dot`).

### 4. Overfitting Analysis
- Trains another tree with no depth limit (`max_depth=None`).
- Compares **training accuracy** vs **testing accuracy**.
- Saves results in `overfitting_analysis.txt`.

### 5. Random Forest Classifier
- Trains a **Random Forest** with 100 trees.
- Evaluates on the test set.
- Saves accuracy, classification report, and confusion matrix (`metrics_random_forest.txt`).

### 6. Feature Importances
- Extracts **feature importance scores** from both Decision Tree and Random Forest.
- Saves them in `feature_importances.txt`.
- Creates a **bar chart of feature importances** (`feature_importances_rf.png`).

### 7. Cross-Validation
- Runs **5-fold Stratified Cross-Validation** for both models.
- Saves results (mean accuracy and standard deviation) in `cross_validation.txt`.

### 8. Save Models
- Saves trained models as `.pkl` files:
  - `decision_tree_model.pkl`
  - `random_forest_model.pkl`

---

## 📊 Key Learnings
- Decision Trees can overfit if tree depth is not controlled.
- Random Forests usually perform better by averaging many trees.
- Feature importance shows which input variables influence predictions the most.
- Cross-validation provides a more reliable estimate of model performance.

---

## ▶️ How to Run
1. Create a virtual environment (optional).
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the script:
   ```bash
   python src/main.py
   ```

Results will be saved inside the `output/` folder.

