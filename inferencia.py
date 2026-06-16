from pickle import load
import pandas as pd

cogumelo = ['x', 's', 'n', 't', 'p', 'f', 'c', 'n', 'k',
            'e', '?', 's', 's', 'w', 'w', 'w', 'o', 'p',
            'k', 's', 'u']

encoders       = load(open('mushroom_encoders.pkl', 'rb'))
mushroom_model = load(open('mushroom_rf.pkl', 'rb'))

feature_cols = [col for col in encoders.keys() if col != 'mushroom_type']
cogumelo_enc = {col: encoders[col].transform([val])[0] for col, val in zip(feature_cols, cogumelo)}
cogumelo_df  = pd.DataFrame([cogumelo_enc])

diagnostico_enc = mushroom_model.predict(cogumelo_df)
diagnostico     = encoders['mushroom_type'].inverse_transform(diagnostico_enc)

print(diagnostico)
print(mushroom_model.predict_proba(cogumelo_df))