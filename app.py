
import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("Would this passenger have survived?")
st.write("An educational model trained on the Titanic passenger list.")

pclass = st.selectbox("Ticket class", [1, 2, 3])

sex = st.radio("Sex", ["female", "male"], horizontal=True)

age = st.slider("Age", 1, 80, 30)

fare = st.slider("Fare paid", 0, 500, 30)

if st.button("Predict"):
    try:
        model = load_model()

        row = pd.DataFrame(
            [[pclass, 1 if sex == "female" else 0, age, fare]],
            columns=FEATURES
        )

        chance = model.predict_proba(row)[0][1]

        st.metric("Estimated chance of survival", f"{chance:.0%}")

        st.caption("A learning exercise based on historical Titanic data.")

    except FileNotFoundError:
        st.error("The model file is missing.")
    except Exception as e:
        st.error(f"Prediction error: {e}")
