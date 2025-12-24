from flask import Flask, request, jsonify, render_template #type:ignore
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

appplication = Flask(__name__)
app = appplication

ridge = pickle.load(open('ridgecv_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata', methods = ['GET', 'POST'])
def predictdatapoint():
    if request.method == 'POST':
        temperature = float(request.form.get('Temperature'))
        rh = float(request.form.get('RH')) 
        ws = float(request.form.get('Ws')) 
        rain = float(request.form.get('Rain')) 
        ffmc = float(request.form.get('FFMC')) 
        dmc = float(request.form.get('DMC')) 
        isi = float(request.form.get('ISI')) 
        classes = float(request.form.get('Classes')) 
        region = float(request.form.get('Region'))
        
        scaled_data = scaler.transform([[temperature, rh, ws, rain, ffmc, dmc, isi, classes, region]]) 
        result = ridge.predict(scaled_data)
        return render_template('home.html', results = result[0])
        
    else:
        return render_template('home.html')

if __name__ == '__main__':
    app.run(host = '0.0.0.0')