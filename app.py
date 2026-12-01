
import streamlit as st
import pandas as pd
import pickle

# 1. Page Configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# 2. Load Trained Model
with open("improved_trained_model_house_price.pkl", "rb") as file:
    model = pickle.load(file)

# 3. Load Dataset
df = pd.read_csv("cleaned_house_data.csv")
locations = sorted(df["Location"].dropna().unique())

# 4. Professional Dashboard Theme
st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #F5F6F8;
}

/* Page Layout */
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Font */
html, body, [class*="css"],
h1, h2, h3, h4, h5, h6,
p, label, span, div, input, button {
    font-family: "Times New Roman", Times, serif !important;
    font-weight: 600 !important;
}

/* Main Headings */
h1, h2, h3, h4 {
    color: #101C2C !important;
    font-weight: 800 !important;
}

/* Header Banner */
.header-box {
    background: linear-gradient(120deg, #101C2C, #243B53);
    padding: 38px;
    border-radius: 16px;
    margin-bottom: 28px;
    border-bottom: 4px solid #B38B45;
}

.header-box h1 {
    color: #FFFFFF !important;
    font-size: 40px;
    margin-bottom: 10px;
}

.header-box p {
    color: #D8E0E8 !important;
    font-size: 18px;
}

/* Model Metric Cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E6EA;
    padding: 22px;
    border-radius: 12px;
    box-shadow: 0 3px 12px rgba(16, 28, 44, 0.06);
}

div[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

div[data-testid="stMetricValue"] {
    color: #B38B45 !important;
    font-weight: bold;
}

/* Property Form */
div[data-testid="stForm"] {
    background-color: #FFFFFF;
    padding: 28px;
    border: 1px solid #E2E6EA;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(16, 28, 44, 0.05);
}

/* Input Labels */
.stSelectbox label,
.stNumberInput label {
    color: #263445 !important;
    font-weight: bold;
}

/* Input Fields */
.stSelectbox div[data-baseweb="select"] > div,
.stNumberInput input {
    background-color: #FFFFFF;
    border-radius: 8px;
    border-color: #CBD5E1;
}

/* Prediction Button */
.stFormSubmitButton > button {
    background: #101C2C;
    color: #FFFFFF !important;
    border: 1px solid #B38B45;
    border-radius: 9px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
    width: 100%;
}

.stFormSubmitButton > button:hover {
    background: #B38B45;
    color: #FFFFFF !important;
    border-color: #B38B45;
}

/* Prediction Result */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Divider */
hr {
    border-color: #D8DEE6;
}

/* Footer */
.footer-text {
    color: #64748B;
    text-align: center;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# 5. Website Header
st.markdown("""
<div class="header-box">
    <h1>House Price Prediction</h1>
    <p>
        Smart property valuation powered by
        Machine Learning and Data Analysis.
    </p>
</div>
""", unsafe_allow_html=True)

# 6 deleted model overview


# 7. Property Details
st.subheader("Property Details")

st.write(
    "Enter the property information below to estimate its price."
)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Basic Information")

        location = st.selectbox(
            "Location",
            locations
        )

        area = st.number_input(
            "Area (sq.ft)",
            min_value=100,
            max_value=10000,
            value=1000,
            step=50
        )

        bhk = st.selectbox(
            "Number of BHK",
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        )

        floor = st.number_input(
            "Floor",
            min_value=0,
            max_value=100,
            value=1
        )

        balconies = st.number_input(
            "Number of Balconies",
            min_value=0,
            max_value=10,
            value=1
        )

    with col2:

        st.markdown("#### Additional Information")

        property_age = st.number_input(
            "Property Age (Years)",
            min_value=0,
            max_value=100,
            value=5
        )

        parking = st.selectbox(
            "Parking Available",
            ["Yes", "No"]
        )

        near_market = st.selectbox(
            "Near Market",
            ["Yes", "No"]
        )

        main_road = st.selectbox(
            "Main Road Access",
            ["Yes", "No"]
        )

        furnishing = st.selectbox(
            "Furnishing",
            ["Furnished", "Semi-Furnished", "Unfurnished"]
        )

    predict_button = st.form_submit_button(
        "Predict House Price"
    )


# 8. Prediction Process
if predict_button:

    # Determine Area Category
    if area < 1000:
        area_category = "Small"
    elif area < 2000:
        area_category = "Medium"
    else:
        area_category = "Large"

    # Prepare Input Data
    house = pd.DataFrame(
        0,
        index=[0],
        columns=model.feature_names_in_
    )

    # Numerical Features
    house.loc[0, "Area"] = area
    house.loc[0, "BHK"] = bhk
    house.loc[0, "Floor"] = floor
    house.loc[0, "Balconies"] = balconies
    house.loc[0, "Property Age"] = property_age

    # Categorical Features
    categories = {
        "Location": location,
        "Area_Category": area_category,
        "Parking": parking,
        "Near Market": near_market,
        "Main Road": main_road,
        "Furnishing": furnishing
    }

    for column, value in categories.items():

        feature = f"{column}_{value}"

        if feature in house.columns:
            house.loc[0, feature] = 1

    # Generate Prediction
    prediction = model.predict(house)[0]


    # 9. Prediction Result
    st.divider()

    st.subheader("Prediction Result")

    st.success(
        "House price prediction completed successfully!"
    )

    st.metric(
        label="Estimated House Price",
        value=f"₹{prediction:.2f} Lakhs"
    )


    # 10. Important Disclaimer
    st.html("""
    <div style="
        background-color: #FFFFFF;
        border-left: 5px solid #B38B45;
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        border-top: 1px solid #E2E6EA;
        border-right: 1px solid #E2E6EA;
        border-bottom: 1px solid #E2E6EA;
    ">
        <h4 style="color: #101C2C !important;">
            IMPORTANT DISCLAIMER
        </h4>
        <p style="
            color: #475569 !important;
            font-weight: bold;
            line-height: 1.7;
        ">
            This predicted price is an estimated value in Indian Rupees
            (Lakhs), generated using the available dataset and Machine
            Learning model. Actual property prices may vary depending
            on market conditions and other factors. Please do not rely
            solely on this prediction when making financial or
            property-related decisions.
        </p>
    </div>
    """)

# 12. Footer
st.markdown("""
<p class="footer-text">
    Developed using Python | Pandas | Scikit-learn |
    Random Forest | Streamlit
</p>
""", unsafe_allow_html=True)
