import pandas as pd
import streamlit as st

from model import predict, train

st.set_page_config(page_title="Used Car Price Predictor", page_icon="🚗")


@st.cache_resource
def get_model():
    return train()


model, columns, metrics = get_model()

st.title("Used Car Price Predictor")
st.write(
    "Enter a car's details and get an estimated resale price. "
    "The model was trained on real used-car listings from CarDekho."
)

left, right = st.columns(2)
with left:
    present_price = st.number_input(
        "Current ex-showroom price (₹ lakh)",
        min_value=0.3,
        max_value=100.0,
        value=6.0,
        step=0.1,
        help="What the same model costs new today, in lakh rupees.",
    )
    year = st.slider("Year of purchase", 2003, 2018, 2014)
    kms = st.number_input("Kilometres driven", min_value=500, max_value=500000, value=30000, step=1000)
    owner = st.selectbox("Previous owners", [0, 1, 2, 3])
with right:
    fuel = st.selectbox("Fuel type", ["Petrol", "Diesel", "CNG"])
    seller = st.selectbox("Seller type", ["Dealer", "Individual"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

if st.button("Predict price", type="primary"):
    price = predict(model, columns, present_price, year, kms, owner, fuel, seller, transmission)
    low = max(0.1, price * (1 - metrics["rel80"]))
    high = price * (1 + metrics["rel80"])
    st.metric("Estimated selling price", f"₹ {price:.2f} lakh")
    st.write(f"Likely range: ₹ {low:.2f} to ₹ {high:.2f} lakh")
    st.caption(
        "The range comes from the model's past errors: about 80% of cars in "
        "cross-validation were predicted within this percentage of their real price."
    )

with st.expander("How accurate is this model?"):
    st.write(
        f"Trained on {metrics['rows']} listings (model years 2003 to 2018). "
        "Accuracy was measured with 5-fold cross-validation, so every score "
        "comes from cars the model had not seen while training."
    )
    c1, c2 = st.columns(2)
    c1.metric("R² score", f"{metrics['r2']:.2f}")
    c2.metric("Average error", f"₹ {metrics['mae']:.2f} lakh")
    importance = pd.Series(model.feature_importances_, index=columns)
    grouped = importance.groupby(lambda c: c.split("_")[0] if c.split("_")[0] in ("Fuel", "Seller", "Transmission") else c).sum()
    st.write("What the model pays most attention to:")
    st.bar_chart(grouped.sort_values(ascending=False))

st.caption(
    "Educational project. The data is from around 2018, so prices are not "
    "current market values. Not financial advice."
)
