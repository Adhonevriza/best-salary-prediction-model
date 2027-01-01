# Salary Prediction Model Comparison

A supervised machine learning project completed during **Data Series Fair 16.0 — AI & Machine Learning** by Dibimbing.id (January 7–10, 2025). This project predicts employee salary from years of experience by comparing **Linear Regression**, **Decision Tree**, and **Random Forest** regressors on accuracy and train–test generalization.

## Repository Contents

| File | Description |
| :--- | :--- |
| `salary_prediction.ipynb` | End-to-end Python notebook covering EDA, duplicate checking, train–test split, model training, visualization, and MSE/$R^2$ evaluation. |
| `salary_data.csv` | Workshop dataset (`100` rows × `3` columns: `employee_id`, `experience_years`, `salary`) loaded directly by the notebook. |
| `aiml-summary-salary-prediction-analysis.pdf` | Presentation slides summarizing AI/ML concepts, underfitting vs. overfitting, and model comparison results. |

## Dataset & Preprocessing

- **Features:** `experience_years` (numeric predictor, 0–20 years) and `salary` (numeric target), with `employee_id` excluded from modeling.
- **Data Cleaning:** Started with `100` rows × `3` columns, found **0 missing values**, and removed **1 duplicate row** (`99` unique records retained).
- **Train–Test Split:** `75%` training / `25%` testing (`train_size=0.75`, `random_state=42`).

## Methodology & Metrics

- **Mean Squared Error (MSE):** Average squared difference between predicted and actual salaries; lower values indicate smaller prediction errors.
- **Coefficient of Determination ($R^2$):** Proportion of variance in the **dependent variable** (`salary`) explained by the **independent variable** (`experience_years`).
- **Models Evaluated:**
  - `LinearRegression()` — fitted equation: $\hat{y} = 1641.366 + 103.197x$
  - `DecisionTreeRegressor(random_state=42)`
  - `RandomForestRegressor(random_state=42)`

## Model Performance Comparison

| Model | Train MSE | Test MSE | MSE Gap (`\|Train − Test\|`) | Train $R^2$ | Test $R^2$ | Fit Diagnosis |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Linear Regression | 107,699.85 | 128,111.12 | 20,411.27 | 0.77 | 0.63 | Underfitting (non-linear trend) |
| Decision Tree | **88.12** | 23,627.99 | 23,539.87 | **1.00** | 0.93 | Overfitting (largest gap) |
| **Random Forest** | 3,737.44 | **21,744.73** | **18,007.29** | 0.99 | **0.94** | **Best of the three** |

## Key Findings

- Because salary grows non-linearly and plateaus at higher experience levels, **Linear Regression** underfits the data (Test $R^2 = 0.63$, Test MSE $= 128,111.12$).
- **Decision Tree** memorizes the training set (Train MSE $= 88.12$, Train $R^2 = 1.00$), leading to the largest train–test MSE gap (`23,539.87`).
- **Random Forest** performed best of the three models on this single split, with the lowest **Test MSE (`21,744.73`)**, highest **Test $R^2$ (`0.94`)**, and smallest **train–test MSE gap (`18,007.29`)**.
- **Baseline check:** a simple quadratic regression performs on par with Random Forest under repeated 5-fold cross-validation (mean $R^2$ = `0.952` vs. `0.940`). With one predictor and 99 unique rows, the simpler model is the more practical choice.

## How to Run

1. Open `salary_prediction.ipynb` in Jupyter Notebook or Google Colab.
2. Install required libraries (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`).
3. Run all cells sequentially—the notebook loads `salary_data.csv` directly from this repository.

## Data Availability

The included `salary_data.csv` (`100` rows, synthetic/workshop format with `employee_id` entries `EM_101`–`EM_200`) is provided for Data Series Fair 16.0 coursework reproducibility.

## Author

**Evriza Ramadhan Maulana**  
Statistics Undergraduate, Institut Teknologi Sepuluh Nopember (ITS)  
[GitHub](https://github.com/Adhonevriza) · [LinkedIn](https://www.linkedin.com/in/evriza-ramadhan-maulana)
