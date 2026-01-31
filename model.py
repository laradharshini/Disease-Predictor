import pandas as pd
import pickle
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.naive_bayes import MultinomialNB

# Load main dataset
df = pd.read_csv("dataset.csv")
df.fillna("", inplace=True)

# Combine symptoms
symptom_cols = [col for col in df.columns if "Symptom" in col]
df["Symptoms"] = df[symptom_cols].values.tolist()
df["Symptoms"] = df["Symptoms"].apply(lambda x: list(set(filter(None, x))))

X = df["Symptoms"]
y = df["Disease"]

# Encode symptoms
mlb = MultiLabelBinarizer()
X_encoded = mlb.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_encoded, y)

# Load extra datasets
desc_df = pd.read_csv("symptom_Description.csv")
precaution_df = pd.read_csv("symptom_precaution.csv")

# Prepare description & precaution data
description_dict = pd.Series(desc_df.Description.values, index=desc_df.Disease).to_dict()
precaution_dict = precaution_df.set_index('Disease').T.to_dict()

# Save model & data
with open("naive_bayes_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("symptom_encoder.pkl", "wb") as f:
    pickle.dump(mlb, f)
with open("disease_description.pkl", "wb") as f:
    pickle.dump(description_dict, f)
with open("disease_precautions.pkl", "wb") as f:
    pickle.dump(precaution_dict, f)
