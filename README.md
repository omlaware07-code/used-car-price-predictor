# Used Car Price Predictor

**[Try the live demo](https://used-car-price-predictor-uijgeoenv4hyjlafnyl5lh.streamlit.app/)**

A small web app that estimates the resale price of a used car in India.
Enter the car's details and it returns an estimated price with a likely range.

**Live demo:** PASTE_LINK_HERE

## How it works

- Data: 301 used car listings from CarDekho (model years 2003 to 2018), 299 after removing 2 duplicate rows.
- Features: current ex-showroom price, kilometres driven, car age, number of owners, fuel type, seller type and transmission.
- Model: gradient boosting regression (scikit-learn).
- The app trains the model when it starts, so there is no saved model file to go out of date.

## Results

Measured with 5-fold cross-validation, so every score is on cars the model had not seen:

| Model | R² | Average error |
|---|---|---|
| Linear regression | 0.85 | ₹ 1.23 lakh |
| Random forest | 0.85 | ₹ 0.79 lakh |
| **Gradient boosting (used)** | **0.89** | **₹ 0.71 lakh** |

About 80% of predictions land within roughly 23% of the real selling price.

## Limits

- The data is from around 2018, so prices are not current market values.
- Only 299 cars, and a few very expensive models, so predictions for rare or luxury cars are less reliable.
- It needs the current ex-showroom price as an input, which is the strongest signal in the data.
- This is a learning project, not a valuation tool.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tests

```bash
pip install pytest
pytest
```

The tests check that accuracy stays above a minimum and that a newer or pricier car is never predicted cheaper than an older, cheaper one with the same other details.

## Data source

CarDekho used car listings, as shared on Kaggle ("Vehicle dataset from CarDekho"). Check the dataset page for its terms before reusing the data.
