
import streamlit as st
import pandas as pd
import joblib

st.title("Student Final Grade Predictor")

st.write("Enter the student's information to predict the final G3 grade.")

st.header("Student Information")

age = st.number_input("Age", min_value=15, max_value=25, value=None)
sex = st.selectbox("Sex", ["Select...", "F", "M"])
school = st.selectbox("School", ["Select...", "GP", "MS"])

address = st.selectbox("Address", ["Select...", "U", "R"])
famsize = st.selectbox("Family Size", ["Select...", "GT3", "LE3"])
Pstatus = st.selectbox("Parent Cohabitation Status", ["Select...", "A", "T"])

Medu = st.number_input("Mother's Education", min_value=0, max_value=4, value=None)
Fedu = st.number_input("Father's Education", min_value=0, max_value=4, value=None)

Mjob = st.selectbox(
    "Mother's Job",
    ["Select...", "teacher", "health", "services", "at_home", "other"]
)

Fjob = st.selectbox(
    "Father's Job",
    ["Select...", "teacher", "health", "services", "at_home", "other"]
)

reason = st.selectbox(
    "Reason for Choosing School",
    ["Select...", "home", "reputation", "course", "other"]
)

guardian = st.selectbox(
    "Guardian",
    ["Select...", "mother", "father", "other"]
)

traveltime = st.number_input("Travel Time", min_value=1, max_value=4, value=None)
studytime = st.number_input("Study Time", min_value=1, max_value=4, value=None)
failures = st.number_input("Past Class Failures", min_value=0, max_value=4, value=None)

schoolsup = st.selectbox("Extra School Support", ["Select...", "yes", "no"])
famsup = st.selectbox("Family Educational Support", ["Select...", "yes", "no"])
paid = st.selectbox("Extra Paid Classes", ["Select...", "yes", "no"])
activities = st.selectbox("Extra-curricular Activities", ["Select...", "yes", "no"])
nursery = st.selectbox("Attended Nursery School", ["Select...", "yes", "no"])
higher = st.selectbox("Wants Higher Education", ["Select...", "yes", "no"])
internet = st.selectbox("Internet Access at Home", ["Select...", "yes", "no"])
romantic = st.selectbox("In a Romantic Relationship", ["Select...", "yes", "no"])

famrel = st.number_input("Family Relationship Quality", min_value=1, max_value=5, value=None)
freetime = st.number_input("Free Time", min_value=1, max_value=5, value=None)
goout = st.number_input("Going Out with Friends", min_value=1, max_value=5, value=None)

Dalc = st.number_input("Workday Alcohol Consumption", min_value=1, max_value=5, value=None)
Walc = st.number_input("Weekend Alcohol Consumption", min_value=1, max_value=5, value=None)

health = st.number_input("Current Health", min_value=1, max_value=5, value=None)
absences = st.number_input("Number of Absences", min_value=0, max_value=93, value=None)

G1 = st.number_input("First Period Grade (G1)", min_value=0, max_value=20, value=None)
G2 = st.number_input("Second Period Grade (G2)", min_value=0, max_value=20, value=None)

@st.cache_resource
def load_model():
    model = joblib.load("models/model_C.pkl")
    preprocessor = joblib.load("models/preprocessor_C.pkl")
    return model, preprocessor

model_C, preprocessor_C = load_model()


if st.button("Predict Final Grade"):

    fields = [
        age, sex, school, address, famsize, Pstatus,
        Medu, Fedu, Mjob, Fjob, reason, guardian,
        traveltime, studytime, failures, schoolsup,
        famsup, paid, activities, nursery, higher,
        internet, romantic, famrel, freetime, goout,
        Dalc, Walc, health, absences, G1, G2
    ]

    if any(value is None or value == "Select..." for value in fields):
        st.warning("Please fill in all fields before predicting.")

    else:
        input_data = pd.DataFrame([{
            "school": school,
            "sex": sex,
            "age": age,
            "address": address,
            "famsize": famsize,
            "Pstatus": Pstatus,
            "Medu": Medu,
            "Fedu": Fedu,
            "Mjob": Mjob,
            "Fjob": Fjob,
            "reason": reason,
            "guardian": guardian,
            "traveltime": traveltime,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "nursery": nursery,
            "higher": higher,
            "internet": internet,
            "romantic": romantic,
            "famrel": famrel,
            "freetime": freetime,
            "goout": goout,
            "Dalc": Dalc,
            "Walc": Walc,
            "health": health,
            "absences": absences,
            "G1": G1,
            "G2": G2
        }])

        X_input = preprocessor_C.transform(input_data)
        prediction = model_C.predict(X_input)

        st.success(f"Predicted Final Grade (G3): {prediction[0]:.2f} / 20")
