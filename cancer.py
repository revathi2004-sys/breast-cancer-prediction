import pandas as pd
import joblib

model=joblib.load('bcancer_prediction_pkl')

sample_input = pd.DataFrame([{
    'Year': 2019,
    'Age': 40,
    'Menopause': 1,
    'Tumor Size (cm)': 2,
    'Inv-Nodes': 0,
    'Breast': 2,
    'Metastasis': 0,
    'Breast Quadrant': 3,
    'History': 0
}])

predicted = model.predict(sample_input)[0]
print("Predicted class:", predicted)