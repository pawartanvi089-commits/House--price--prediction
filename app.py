from pathlib import Path
import json
import hashlib
import joblib
import pandas as pd
import streamlit as st
import numpy as np

from train_model import (
    train_and_save,
    prepare_data,
    FEATURES
)


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DATASET_DIR = ROOT / "dataset"

DEFAULT_MODEL = MODEL_DIR / "house_price_model.joblib"
DEFAULT_DATA = DATASET_DIR / "demo_house_prices.csv"

st.set_page_config(
    page_title="Smart House Price Prediction",
    page_icon="🏠",
    layout="wide"
)


st.markdown("""
<style>

.stApp {
    background-color: #f5f7fb;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #183153;
}

.subtitle {
    font-size: 15px;
    color: #64748b;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">🏠 Smart House Price Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Multi-City Real Estate Analytics and Machine Learning Dashboard</div>',
    unsafe_allow_html=True
)

st.warning(
    "This project uses synthetic demonstration data by default. "
    "Predictions and market comparisons are not verified real-world valuations."
)


@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)


@st.cache_data
def load_dataset(path, modified):
    return pd.read_csv(path)


def read_metadata(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


if "active_model" not in st.session_state:
    st.session_state["active_model"] = str(DEFAULT_MODEL)

if "active_data" not in st.session_state:
    st.session_state["active_data"] = str(DEFAULT_DATA)

if "active_metadata" not in st.session_state:
    st.session_state["active_metadata"] = None

if "active_metrics" not in st.session_state:
    st.session_state["active_metrics"] = None

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []


st.sidebar.title("⚙️ Dataset Management")

st.sidebar.write(
    "Upload your own housing dataset and train a new model."
)

uploaded = st.sidebar.file_uploader(
    "Upload Housing CSV",
    type=["csv"]
)

if uploaded is not None:

    if st.sidebar.button(
        "Train / Retrain ML Model",
        type="primary"
    ):

        try:

            custom_df = pd.read_csv(uploaded)

            with st.spinner(
                "Training and comparing machine learning models..."
            ):

                file_hash = hashlib.sha256(
                    uploaded.getvalue()
                ).hexdigest()[:12]

                prefix = f"custom_{file_hash}"

                best, metrics, model_path, metadata = train_and_save(
                    custom_df,
                    output_prefix=prefix
                )

                # Save the cleaned custom dataset for analytics
                cleaned_data = prepare_data(custom_df)

                custom_data_path = (
                    MODEL_DIR / f"{prefix}_data.csv"
                )

                cleaned_data.to_csv(
                    custom_data_path,
                    index=False
                )

                st.session_state["active_model"] = str(
                    model_path
                )

                st.session_state["active_data"] = str(
                    custom_data_path
                )

                st.session_state["active_metadata"] = metadata

                st.session_state["active_metrics"] = metrics

                st.session_state["prediction_history"] = []

                st.cache_resource.clear()
                st.cache_data.clear()

            st.sidebar.success(
                f"Training successful! Best model: {best}"
            )

        except Exception as error:

            st.sidebar.error(
                f"Training error: {error}"
            )



active_model = Path(
    st.session_state["active_model"]
)

active_data = Path(
    st.session_state["active_data"]
)

if not active_model.exists():

    if not DEFAULT_MODEL.exists():

        st.error(
            "Model not found. First run generate_demo_data.py "
            "and train_model.py."
        )

        st.stop()

    active_model = DEFAULT_MODEL

    st.session_state["active_model"] = str(
        DEFAULT_MODEL
    )

if not active_data.exists():

    if not DEFAULT_DATA.exists():

        st.error(
            "Dataset not found. Check your dataset folder."
        )

        st.stop()

    active_data = DEFAULT_DATA

    st.session_state["active_data"] = str(
        DEFAULT_DATA
    )

try:

    model = load_model(
        str(active_model),
        active_model.stat().st_mtime_ns
    )

    raw_df = load_dataset(
        str(active_data),
        active_data.stat().st_mtime_ns
    )

    df = prepare_data(raw_df)

except Exception as error:

    st.error(f"Unable to load project data: {error}")
    st.stop()



active_metadata = st.session_state["active_metadata"]

if active_metadata is None:

    metadata_path = active_model.with_name(
        active_model.name.replace(
            "_model.joblib",
            "_metadata.json"
        )
    )

    if not metadata_path.exists():

        st.error("Model metadata file not found.")
        st.stop()

    active_metadata = read_metadata(metadata_path)

    st.session_state["active_metadata"] = active_metadata


metrics = st.session_state["active_metrics"]

if metrics is None:

    metrics = pd.DataFrame(
        active_metadata["metrics"]
    )



cities = sorted(
    df["city"].dropna().unique().tolist()
)

# Correct mapping: each city has its own locations
city_locations = (
    df.groupby("city")["location"]
    .apply(
        lambda x: sorted(x.dropna().unique().tolist())
    )
    .to_dict()
)


st.divider()

st.header("🏡 1. Enter Property Details")

st.write(
    "Enter property information to estimate its house price."
)

left, right = st.columns(2)

with left:

    selected_city = st.selectbox(
        "Select City",
        cities,
        key="prediction_city"
    )

    available_locations = city_locations.get(
        selected_city,
        []
    )

    if not available_locations:
        st.warning("No locations available for this city.")
        st.stop()

    selected_location = st.selectbox(
        "Select Location",
        available_locations,
        key="prediction_location"
    )

    bhk = st.selectbox(
        "Bedrooms (BHK)",
        [1, 2, 3, 4, 5, 6],
        index=1
    )

    area = st.number_input(
        "Property Area (sq. ft.)",
        min_value=100,
        max_value=20000,
        value=1000,
        step=50
    )

with right:

    bathrooms = st.selectbox(
        "Bathrooms",
        [1, 2, 3, 4, 5, 6],
        index=1
    )

    age = st.number_input(
        "Property Age (years)",
        min_value=0,
        max_value=100,
        value=5
    )

    parking = st.selectbox(
        "Parking Available",
        ["Yes", "No"]
    )

if st.button(
    "🔍 Predict House Price",
    type="primary"
):

    input_data = pd.DataFrame([{
        "city": selected_city,
        "location": selected_location,
        "bhk": bhk,
        "area_sqft": area,
        "bathrooms": bathrooms,
        "property_age": age,
        "parking": 1 if parking == "Yes" else 0
    }])[FEATURES]

    try:

        prediction = float(
            model.predict(input_data)[0]
        )

        prediction = max(0, prediction)

        result = {
            "city": selected_city,
            "location": selected_location,
            "bhk": bhk,
            "area": area,
            "bathrooms": bathrooms,
            "age": age,
            "parking": parking,
            "price": prediction
        }

        st.session_state["prediction"] = result

        st.session_state["prediction_history"].append(
            result.copy()
        )

    except Exception as error:

        st.error(
            f"Prediction error: {error}"
        )



st.divider()

st.header("💰 2. Estimated House Price")

if "prediction" in st.session_state:

    result = st.session_state["prediction"]

    st.success("Prediction completed successfully!")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Estimated Property Price",
        f"₹{result['price']:,.0f}"
    )

    col2.metric(
        "Property Size",
        f"{result['area']:,} sq. ft."
    )

    col3.metric(
        "Bedrooms",
        f"{result['bhk']} BHK"
    )

    st.write(
        f"**Location:** {result['location']}, {result['city']}"
    )

    st.write(
        f"**Bathrooms:** {result['bathrooms']} | "
        f"**Property Age:** {result['age']} years | "
        f"**Parking:** {result['parking']}"
    )

    report = pd.DataFrame([{
        "city": result["city"],
        "location": result["location"],
        "bhk": result["bhk"],
        "area_sqft": result["area"],
        "bathrooms": result["bathrooms"],
        "property_age": result["age"],
        "parking": result["parking"],
        "predicted_price_inr": result["price"]
    }])

    st.download_button(
        "⬇️ Download Prediction Report",
        data=report.to_csv(index=False),
        file_name="house_price_prediction.csv",
        mime="text/csv"
    )

else:

    st.info(
        "Enter property details and click Predict House Price "
        "to see the estimated result."
    )


st.divider()

st.header("📊 3. Model Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Properties",
    f"{len(df):,}"
)

c2.metric(
    "Available Cities",
    len(cities)
)

c3.metric(
    "Available Locations",
    df["location"].nunique()
)

c4.metric(
    "Best ML Model",
    active_metadata["best_model"]
)


st.subheader("🏙️ City-Wise Average House Price")

city_average = (
    df.groupby("city")["price_inr"]
    .mean()
    .sort_values(ascending=False)
    .reset_index()
)

city_average["Average Price"] = (
    city_average["price_inr"].map(
        lambda x: f"₹{x:,.0f}"
    )
)

st.dataframe(
    city_average[["city", "Average Price"]],
    use_container_width=True,
    hide_index=True
)

st.bar_chart(
    city_average.set_index("city")["price_inr"]
)


st.divider()

st.subheader("⚖️ Compare Property Prices Between Cities")

compare_cities = st.multiselect(
    "Select cities to compare",
    cities,
    default=cities[:min(3, len(cities))]
)

if compare_cities:

    comparison = (
        df[df["city"].isin(compare_cities)]
        .groupby("city")["price_inr"]
        .agg(["mean", "median", "min", "max"])
        .reset_index()
    )

    comparison.columns = [
        "City",
        "Average Price",
        "Median Price",
        "Minimum Price",
        "Maximum Price"
    ]

    st.dataframe(
        comparison.style.format({
            "Average Price": "₹{:,.0f}",
            "Median Price": "₹{:,.0f}",
            "Minimum Price": "₹{:,.0f}",
            "Maximum Price": "₹{:,.0f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        comparison.set_index("City")["Average Price"]
    )

else:

    st.info("Select at least one city to compare.")


st.divider()

st.subheader("🔎 City-Wise Property Search")

search_city = st.selectbox(
    "Choose a city for property search",
    cities,
    key="search_city"
)

search_locations = city_locations.get(
    search_city,
    []
)

search_location = st.selectbox(
    "Choose a location",
    ["All Locations"] + search_locations,
    key="search_location"
)

search_df = df[
    df["city"] == search_city
].copy()

if search_location != "All Locations":

    search_df = search_df[
        search_df["location"] == search_location
    ]

st.write(
    f"Found **{len(search_df)} properties**."
)

st.dataframe(
    search_df,
    use_container_width=True,
    hide_index=True
)



st.divider()

st.subheader("📍 Location-Wise Price Comparison")

location_city = st.selectbox(
    "Select city for location comparison",
    cities,
    key="location_comparison_city"
)

location_comparison = (
    df[df["city"] == location_city]
    .groupby("location")["price_inr"]
    .mean()
    .sort_values(ascending=False)
)

st.bar_chart(
    location_comparison
)

st.write("Average house price by location:")

location_table = location_comparison.reset_index()

location_table.columns = [
    "Location",
    "Average House Price"
]

st.dataframe(
    location_table.style.format({
        "Average House Price": "₹{:,.0f}"
    }),
    use_container_width=True,
    hide_index=True
)


st.divider()

st.subheader("🎯 Property Price Filter")

minimum_price = int(df["price_inr"].min())
maximum_price = int(df["price_inr"].max())

price_range = st.slider(
    "Select property price range (₹)",
    min_value=minimum_price,
    max_value=maximum_price,
    value=(minimum_price, maximum_price),
    step=100000
)

bhk_filter = st.multiselect(
    "Filter by BHK",
    sorted(df["bhk"].dropna().unique().tolist()),
    default=sorted(df["bhk"].dropna().unique().tolist())
)

area_range = st.slider(
    "Select area range (sq. ft.)",
    min_value=int(df["area_sqft"].min()),
    max_value=int(df["area_sqft"].max()),
    value=(
        int(df["area_sqft"].min()),
        int(df["area_sqft"].max())
    )
)

filtered_df = df[
    (df["price_inr"] >= price_range[0]) &
    (df["price_inr"] <= price_range[1]) &
    (df["bhk"].isin(bhk_filter)) &
    (df["area_sqft"] >= area_range[0]) &
    (df["area_sqft"] <= area_range[1])
].copy()

st.metric(
    "Properties Matching Filters",
    len(filtered_df)
)

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)



st.subheader("⬇️ Download Filtered Property Data")

st.write(
    "Download the properties matching your selected filters."
)

st.download_button(
    "Download Filtered CSV",
    data=filtered_df.to_csv(index=False),
    file_name="filtered_house_properties.csv",
    mime="text/csv",
    disabled=filtered_df.empty
)


st.divider()

st.subheader("📜 Prediction History")

history = st.session_state["prediction_history"]

if history:

    history_df = pd.DataFrame(history)

    history_df.index = range(1, len(history_df) + 1)

    history_df.index.name = "Prediction Number"

    st.dataframe(
        history_df,
        use_container_width=True
    )

    st.download_button(
        "Download Prediction History",
        data=history_df.to_csv(index=False),
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    if st.button("Clear Prediction History"):

        st.session_state["prediction_history"] = []

        st.rerun()

else:

    st.info(
        "No predictions yet. Your predictions will appear here."
    )



st.divider()

st.header("🤖 4. Machine Learning Model Comparison")

st.write(
    "Compare the performance of the three regression algorithms."
)

metrics = metrics.copy()

st.dataframe(
    metrics.style.format({
        "MAE": "₹{:,.0f}",
        "RMSE": "₹{:,.0f}",
        "R2 Score": "{:.4f}"
    }),
    use_container_width=True,
    hide_index=True
)

st.subheader("Model Error Comparison")

st.bar_chart(
    metrics.set_index("Model")[["MAE", "RMSE"]]
)

st.subheader("R² Score Comparison")

st.bar_chart(
    metrics.set_index("Model")[["R2 Score"]]
)

st.caption(
    "Lower MAE and RMSE generally indicate better prediction accuracy. "
    "Higher R² generally indicates a better fit."
)


st.divider()

st.caption(
    "Smart House Price Prediction System | "
    "Python | Pandas | NumPy | Scikit-learn | Streamlit"
)

st.caption(
    "Educational machine learning project. "
    "Results depend on the quality and coverage of the dataset."
)