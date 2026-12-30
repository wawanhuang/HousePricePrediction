# Housing Price Prediction

Compares five regression models that estimate a house's price from its size, rooms, neighborhood and year built.

**Result:** a tuned support vector regressor (SVR) performed best, with an RMSE of 49,540 and an R² of 0.58 on held-out test data. Always guessing the average price gives an RMSE of 76,054.

Demo: [Hugging Face Space](https://huggingface.co/spaces/kurniawanew/HousePricePrediction) (it may need a restart after inactivity)

## Data

Source: [Housing Price Prediction Data on Kaggle](https://www.kaggle.com/datasets/muhammadbinimran/housing-price-prediction-data/data)

The file has 50,000 rows. The 22 rows with a negative price were removed, which leaves 49,978. There were no duplicates.

| Column                  | Meaning                                     |
| ----------------------- | ------------------------------------------- |
| `SquareFeet`            | Floor area (renamed `Area` in the notebook) |
| `Bedrooms`, `Bathrooms` | Number of rooms                             |
| `Neighborhood`          | Rural, Suburb or Urban                      |
| `YearBuilt`             | Year of construction                        |
| `Price`                 | Target                                      |

## What drives price

| Feature    | Correlation with price |
| ---------- | ---------------------- |
| Floor area | 0.75                   |
| Bedrooms   | 0.07                   |
| Bathrooms  | 0.03                   |
| Year built | -0.00                  |

Floor area carries nearly all of the signal. Average prices differ by less than 2% between neighborhoods.

## Method

1. Hold out 30% of the data as a test set.
2. Cap numeric features at the 5th and 95th percentiles, then scale them to 0-1.
3. One-hot encode the neighborhood.
4. Keep all preprocessing inside a scikit-learn pipeline, so each fold is processed separately.
5. Compare five models with default settings, using 3-fold cross-validation on the training set.
6. Tune the best one with a grid search, then score it once on the test set.

## Results

| Model          | Cross-validated RMSE (training set) |
| -------------- | ----------------------------------- |
| **SVR, tuned** | **50,006**                          |
| SVR            | 50,242                              |
| XGBoost        | 51,883                              |
| Random forest  | 53,345                              |
| KNN            | 54,581                              |
| Decision tree  | 72,580                              |

| Final test (14,994 houses)     | RMSE       | R²       |
| ------------------------------ | ---------- | -------- |
| **SVR, tuned**                 | **49,540** | **0.58** |
| Always guess the average price | 76,054     | 0.00     |

Best settings: `C=10`, `epsilon=0.1`, `kernel="linear"`.

The best kernel was linear, and tuning improved the error by less than 1%. This suggests that a mostly linear relationship with floor area explains what these features can explain.

## Limitations

- About 42% of the variation in price is not explained by these features.
- Location is reduced to three broad categories. The house's condition and exact address are not included.
- The negative prices and very even distribution of floor area suggest the data may be synthetic, so the model should not be used to value real houses.

## Files

| File                        | Purpose                              |
| --------------------------- | ------------------------------------ |
| `P1M2_wawan.ipynb`          | Exploration, training and evaluation |
| `P1M2_wawan_inf.ipynb`      | Prediction on a new house            |
| `housing_price_dataset.csv` | Dataset                              |
| `url.txt`                   | Links to the dataset and demo        |

## Run it

```bash
git clone https://github.com/wawanhuang/HousePricePrediction.git
cd HousePricePrediction
pip install pandas numpy plotly scikit-learn xgboost feature-engine notebook
jupyter notebook P1M2_wawan.ipynb
```

The training notebook takes several minutes and saves `SVR_best_model.pkl`. Run it before the inference notebook.

## Credits

Individual assignment for the Hacktiv8 Data Science program, 2024. Evaluation code corrected in December 2026 with help from an AI assistant.
