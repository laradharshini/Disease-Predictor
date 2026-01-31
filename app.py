from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model & resources
model = pickle.load(open("naive_bayes_model.pkl", "rb"))
mlb = pickle.load(open("symptom_encoder.pkl", "rb"))
desc = pickle.load(open("disease_description.pkl", "rb"))
precautions = pickle.load(open("disease_precautions.pkl", "rb"))

@app.route('/')
def home():
    symptoms = sorted(mlb.classes_)
    return render_template('index.html', symptoms=symptoms)

@app.route('/predict', methods=['POST'])
def predict():
    selected = request.form.getlist('symptoms')
    input_encoded = mlb.transform([selected])
    prediction = model.predict(input_encoded)[0]

    # Fetch description and precautions
    description = desc.get(prediction, "No description available.")
    precaution_data = precautions.get(prediction, {})
    precaution_list = list(precaution_data.values())
    
    return render_template('result.html',
                           disease=prediction,
                           description=description,
                           precautions=precaution_list,
                           selected_symptoms=selected)

if __name__ == '__main__':
	app.run(host='0.0.0.0', port=5000, debug=True)


