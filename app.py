import joblib
from flask import Flask, request, jsonify, render_template
# Load the trained model
model = joblib.load('titanic_rf_model.pkl')
# Initialize Flask app
app = Flask(__name__)
# Route to render the HTML form
@app.route('/')
def index():
    return render_template('index2.html')
# Route to handle prediction requests
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get all inputs
        pclass = int(request.form['pclass'])
        sex = int(request.form['sex'])
        age = float(request.form['age'])
        sibsp = int(request.form['sibsp'])
        parch = int(request.form['parch'])
        fare = float(request.form['fare'])
        embarked = int(request.form['embarked'])
        title = int(request.form['title'])
        family_size = int(request.form['family_size'])
        is_alone = int(request.form['is_alone'])
        fare_bin = int(request.form['fare_bin'])
        # Create feature array
        features = [[pclass, sex, age, sibsp, parch, fare, embarked, title, family_size, is_alone, fare_bin]]
        # Make prediction
        prediction = model.predict(features)[0]
        return jsonify({'prediction': int(prediction)})
    except Exception as e:
        return jsonify({'error': str(e)})
# Run the Flask app
if __name__ == '__main__':
    app.run(debug=True)
