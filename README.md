# TCS Stock Data Analysis and Price Prediction


## 📌 Project Overview
This project focuses on analyzing the historical trading data of Tata Consultancy Services (TCS) to gain insights into stock behavior, identify momentum trends, and forecast future stock prices. Predicting stock market movements requires handling complex, non-stationary time-series data. This pipeline processes historical market data, engineers predictive features, and evaluates a progression of machine learning algorithms from baseline linear models to advanced tree-based and deep learning networks.

## 📊 Dataset
The analysis is built on three primary datasets:
* `TCS_stock_history.csv`: Contains the daily trading data (Open, High, Low, Close, Volume).
* `TCS_stock_action.csv`: Contains corporate actions such as Dividends and Stock Splits.
* `TCS_stock_info.csv`: Contains fundamental company metadata and financial ratios.

## 🛠️ Methodology & Workflow
1.  **Exploratory Data Analysis (EDA):** Visualizing historical price trends and trading volumes.
2.  **Feature Engineering:** Creating technical indicators and momentum features (e.g., Moving Averages) to help models capture market trends.
3.  **Predictive Modeling:** * **Linear Regression:** Served as the baseline model.
    * **Random Forest Regressor:** An ensemble tree-based approach (including hyperparameter tuning).
    * **Long Short-Term Memory (LSTM):** A deep learning architecture designed for sequence prediction.
4.  **Evaluation:** Models are assessed using metrics like Mean Absolute Error (MAE), Mean Squared Error (MSE), and R-squared Score.

## ⚠️ Known Limitations & Findings (V1)
During the initial evaluation of the models, several classic time-series forecasting challenges were observed:
* **Data Leakage in Baseline:** The Linear Regression model achieved a near-perfect score, indicating that same-day features (Open, High, Low) were likely leaking into the prediction of the target (Close). 
* **Extrapolation Limits:** The Random Forest model struggled to predict future values outside the range of its training data, resulting in poor performance on upward-trending market data.
* **Sequence Processing:** The LSTM network requires further refinement in its 3D sequence windowing and scaling to properly converge on this dataset.

## 🚀 Next Steps & Future Improvements (V2)
To bring the pipeline up to robust, production-level standards, the following improvements are planned:
* **Feature Lagging:** Shift features by at least 1 day (`t-1`) so the model only learns from strictly historical data.
* **Chronological Splitting:** Replace standard random `train_test_split` with `TimeSeriesSplit` to preserve the temporal order of the stock market.
* **Predicting Returns:** Transform the target variable from absolute prices to daily percentage returns or first-order differences to handle non-stationarity.
* **LSTM Architecture Tuning:** Implement rigorous look-back windows using sequence generators and ensure `MinMaxScaler` is applied only after the train-test split.

## 💻 How to Run
1. Ensure you have Python installed along with the required libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, and `tensorflow/keras`.
2. Clone the repository and ensure the three CSV data files are in the same directory as the notebook.
3. Run the cells in `notebook.ipynb` sequentially.