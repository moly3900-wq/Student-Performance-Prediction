# app.py
import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Student Grade Predictor", layout="centered")

st.title("Student Grade Predictor")
st.write("Enter student information to predict final grade (G3).")

# Load model (pipeline)
@st.cache_resource
def load_model():
    model = joblib.load("best_model_pipeline.joblib")
    return model

model = load_model()

# Helper to create input fields for a subset of important features
# We'll present a practical set of inputs; the pipeline expects all features in original order.
# So we construct a 1-row DataFrame with all columns in training X.

# Columns order - reconstruct from training pipeline metadata
# You should replace this list with the actual columns present in your training X (X.columns)
# For convenience we'll attempt to load the original dataset and infer columns.
try:
    df_template = pd.read_csv("student-mat.csv", sep=';')
    X_cols = df_template.drop(columns=['G3']).columns.tolist()
except Exception as e:
    st.error("Could not load student-mat.csv to determine input fields. Make sure student-mat.csv exists.")
    st.stop()

# Build an empty row
input_row = {c: None for c in X_cols}

st.sidebar.header("Quick inputs (common)")
# We'll include some commonly used numeric fields and a few categorical ones
# Numeric examples:
input_row['age'] = st.sidebar.number_input("Age", min_value=15, max_value=22, value=17)
input_row['Medu'] = st.sidebar.selectbox("Mother education (0-4)", [0,1,2,3,4], index=2)
input_row['Fedu'] = st.sidebar.selectbox("Father education (0-4)", [0,1,2,3,4], index=2)
input_row['studytime'] = st.sidebar.selectbox("Weekly study time (1=<2h,2=2-5h,3=5-10h,4=>10h)", [1,2,3,4], index=1)
input_row['failures'] = st.sidebar.selectbox("Past class failures (n)", [0,1,2,3], index=0)
input_row['absences'] = st.sidebar.number_input("Absences", min_value=0, max_value=100, value=4)
input_row['G1'] = st.sidebar.number_input("Grade G1 (0-20)", min_value=0, max_value=20, value=10)
input_row['G2'] = st.sidebar.number_input("Grade G2 (0-20)", min_value=0, max_value=20, value=11)

# Categorical examples - set some default values that appear in dataset
input_row['sex'] = st.sidebar.radio("Sex", options=['M','F'], index=0)
input_row['address'] = st.sidebar.selectbox("Address", ['U','R'], index=0)
input_row['famsize'] = st.sidebar.selectbox("Family size", ['GT3','LE3'], index=0)
input_row['Pstatus'] = st.sidebar.selectbox("Parents status", ['T','A'], index=0)
input_row['schoolsup'] = st.sidebar.selectbox("School support (yes/no)", ['yes','no'], index=1)
input_row['famsup'] = st.sidebar.selectbox("Family support (yes/no)", ['yes','no'], index=1)
input_row['paid'] = st.sidebar.selectbox("Extra paid classes (yes/no)", ['no','yes'], index=0)
input_row['activities'] = st.sidebar.selectbox("Extracurricular activities (yes/no)", ['no','yes'], index=1)
input_row['higher'] = st.sidebar.selectbox("Wants higher education (yes/no)", ['yes','no'], index=0)
input_row['internet'] = st.sidebar.selectbox("Has internet at home (yes/no)", ['yes','no'], index=1)
input_row['romantic'] = st.sidebar.selectbox("In romantic relationship (yes/no)", ['no','yes'], index=0)

# For remaining columns not filled, try to set reasonable defaults:
for c in X_cols:
    if input_row.get(c, None) is None:
        # assign default by dtype guess
        if c in ['sex','address','famsize','Pstatus','schoolsup','famsup','paid','activities','higher','internet','romantic']:
            input_row[c] = 'no' if c not in ['sex','address','famsize','Pstatus'] else df_template[c].mode()[0]
        else:
            # numeric
            try:
                input_row[c] = int(df_template[c].median())
            except:
                input_row[c] = df_template[c].mode()[0]

# Create single-row DataFrame
input_df = pd.DataFrame([input_row])[X_cols]

st.write("### Review inputs")
st.dataframe(input_df.T)

if st.button("Predict final grade (G3)"):
    try:
        pred = model.predict(input_df)[0]
        pred_clipped = max(0, min(20, pred))  # grades are 0-20
        st.success(f"Predicted final grade (G3): {pred_clipped:.2f} / 20")
        st.info("Note: model returns a regression value; use judgment and domain knowledge.")
    except Exception as e:
        st.error("Prediction failed. Error: " + str(e))

