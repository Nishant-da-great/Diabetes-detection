import joblib

scaler = joblib.load('scaler_dumped.joblib')
print('no of features scaler epects:',scaler.n_features_in_)