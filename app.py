import streamlit as st
import joblib
import numpy as np

model = joblib.load('rf_model.pkl')
encoders = joblib.load('encoders.pkl')

st.set_page_config(page_title="✈️ Airfare Price Predictor", layout="centered")
st.title("✈️ Airfare Price Predictor")
st.markdown("Predict flight prices instantly using Machine Learning")

airline = st.selectbox("Airline", ['SpiceJet', 'AirAsia', 'Vistara', 
                                    'GO_FIRST', 'Indigo', 'Air_India'])
source_city = st.selectbox("Source City", ['Delhi', 'Mumbai', 'Bangalore', 
                                            'Kolkata', 'Hyderabad', 'Chennai'])
destination_city = st.selectbox("Destination City", ['Delhi', 'Mumbai', 'Bangalore', 
                                                       'Kolkata', 'Hyderabad', 'Chennai'])
flight_class = st.radio("Class", ['Economy', 'Business'])
departure_time = st.selectbox("Departure Time", ['Early_Morning', 'Morning', 
                                                   'Afternoon', 'Evening', 
                                                   'Night', 'Late_Night'])
arrival_time = st.selectbox("Arrival Time", ['Early_Morning', 'Morning', 
                                               'Afternoon', 'Evening', 
                                               'Night', 'Late_Night'])
stops = st.selectbox("Stops", ['zero', 'one', 'two_or_more'])
duration = st.slider("Duration (hours)", 1.0, 15.0, 2.5, step=0.5)
days_left = st.slider("Days Left to Departure", 1, 49, 15)

stops_map = {'zero': 0, 'one': 1, 'two_or_more': 2}
class_map = {'Economy': 0, 'Business': 1}
time_map = {'Early_Morning': 0, 'Morning': 1, 'Afternoon': 2, 
            'Evening': 3, 'Night': 4, 'Late_Night': 5}

if st.button("🔍 Predict Price"):
    route = source_city + '_' + destination_city
    try:
        airline_enc = encoders['airline'].transform([airline])[0]
        route_enc = encoders['route'].transform([route])[0]
    except Exception as e:
        st.error(f"Encoding error: {e}")
        st.stop()

    features = np.array([[
        airline_enc, time_map[departure_time], stops_map[stops],
        time_map[arrival_time], route_enc, class_map[flight_class],
        duration, days_left
    ]])
    price = model.predict(features)[0]
    st.success(f"💰 Estimated Price: ₹{price:,.0f}")
