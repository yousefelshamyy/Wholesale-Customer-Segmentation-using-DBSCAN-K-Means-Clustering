import streamlit as st
import pickle
import numpy as np
from sklearn.neighbors import NearestNeighbors


# -------------------------
# Page Configuration
# -------------------------

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="wide"
)


# -------------------------
# Load Models
# -------------------------

with open("dbscan_scaler.pkl", "rb") as file:
    scaler = pickle.load(file)


with open("dbscan_data.pkl", "rb") as file:
    data = pickle.load(file)


df_scaled = data["df_scaled"]
clusters = data["clusters"]



# -------------------------
# Nearest Neighbor
# -------------------------

neighbors_model = NearestNeighbors(
    n_neighbors=1
)

neighbors_model.fit(df_scaled)



# -------------------------
# Cluster Names
# -------------------------

cluster_names = {
    -1: "VIP Customers ⭐",
    0: "Retail Customers 🛒",
    1: "Horeca Customers 🍽️"
}



# -------------------------
# Title
# -------------------------

space1, title_col, space2 = st.columns([1,3,1])

with title_col:

    st.markdown(
        "<h1 style='text-align: center;'>👥 Customer Segmentation using DBSCAN</h1>",
        unsafe_allow_html=True
    )



st.write("")



# -------------------------
# Customer Information
# -------------------------

space1, form_col, space2 = st.columns([1,4,1])


with form_col:

    col1, col2 = st.columns(2)


    with col1:

        channel = st.selectbox(
            "Channel",
            [
                "Horeca",
                "Retail"
            ]
        )


    with col2:

        region = st.selectbox(
            "Region",
            [
                "Lisbon",
                "Oporto",
                "Other"
            ]
        )



# -------------------------
# Product Spending
# -------------------------

space1, sub_col, space2 = st.columns([1,3,1])

with sub_col:

    st.markdown(
        "<h2 style='text-align: center;'>🛒 Product Spending</h2>",
        unsafe_allow_html=True
    )



st.write("")



# -------------------------
# Inputs
# -------------------------

space1, input_col, space2 = st.columns([0.5,5,0.5])


with input_col:


    col1, col2, col3 = st.columns(3)


    with col1:

        fresh = st.number_input(
            "Fresh",
            min_value=0,
            step=100
        )


    with col2:

        milk = st.number_input(
            "Milk",
            min_value=0,
            step=100
        )


    with col3:

        grocery = st.number_input(
            "Grocery",
            min_value=0,
            step=100
        )



    col1, col2, col3 = st.columns(3)


    with col1:

        frozen = st.number_input(
            "Frozen",
            min_value=0,
            step=100
        )


    with col2:

        detergents = st.number_input(
            "Detergents Paper",
            min_value=0,
            step=100
        )


    with col3:

        delicassen = st.number_input(
            "Delicassen",
            min_value=0,
            step=100
        )



st.write("")



# -------------------------
# Prediction Button
# -------------------------

space1, button_col, space2 = st.columns([1,3,1])


with button_col:


    if st.button(
        "Predict Customer Segment 🚀",
        use_container_width=True
    ):


        channel_map = {
            "Horeca": 1,
            "Retail": 2
        }


        region_map = {
            "Lisbon": 1,
            "Oporto": 2,
            "Other": 3
        }



        customer = [

            channel_map[channel],

            region_map[region],

            fresh,

            milk,

            grocery,

            frozen,

            detergents,

            delicassen
        ]



        customer = np.array(customer).reshape(1,-1)



        customer_scaled = scaler.transform(customer)



        distance, index = neighbors_model.kneighbors(
            customer_scaled
        )



        prediction = clusters[index[0][0]]



        result = cluster_names.get(
            prediction,
            "Unknown"
        )



        st.success(
            f"## Prediction Result: {result}"
        )


        if prediction == -1:

            st.warning(
                "This customer has unusual purchasing behavior."
            )


        elif prediction == 0:

            st.info(
                "This customer belongs to Retail segment."
            )


        elif prediction == 1:

            st.info(
                "This customer belongs to Horeca segment."
            )