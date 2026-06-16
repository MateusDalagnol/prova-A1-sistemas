from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE
from collections import Counter
from pickle import dump
from pprint import pprint
import pandas as pd
import numpy as np

dados = pd.read_csv('mushroom.csv', sep=';')

dados = dados.drop(columns=['veil-type'])

encoders = {}
for col in dados.columns:
    le = LabelEncoder()
    dados[col] = le.fit_transform(dados[col])
    encoders[col] = le

dump(encoders, open('mushroom_encoders.pkl', 'wb'))

dados_atributos = dados.drop(columns=['mushroom_type'])
dados_classe = dados['mushroom_type']

resampler = SMOTE()
atributos_b, classes_b = resampler.fit_resample(dados_atributos, dados_classe)

print('#### FREQUÊNCIA DAS CLASSES APÓS O BALANCEAMENTO ####')
print(Counter(classes_b))

atributos_train, atributos_teste, classe_train, classe_test = train_test_split(
    atributos_b, classes_b, test_size=0.3
)

n_estimators      = [int(x) for x in np.linspace(start=10, stop=100, num=10)]
criterion         = ['gini', 'entropy']
min_samples_split = [int(x) for x in np.linspace(start=2, stop=10, num=2)]
max_depth         = [int(x) for x in np.linspace(start=10, stop=100, num=20)]
max_features      = ['sqrt', 'log2']

rf_grid = {
    'n_estimators':      n_estimators,
    'criterion':         criterion,
    'min_samples_split': min_samples_split,
    'max_depth':         max_depth,
    'max_features':      max_features
}

rf = RandomForestClassifier()
rf_hyperparameters = RandomizedSearchCV(
    estimator=rf,
    param_distributions=rf_grid,
    n_iter=10,
    cv=3,
    verbose=2,
    n_jobs=-1
)
rf_hyperparameters.fit(atributos_b, classes_b)

print('Melhores parâmetros:')
pprint(rf_hyperparameters.best_params_)

rf = RandomForestClassifier(**rf_hyperparameters.best_params_)

scoring = ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro']
scores_cross = cross_validate(
    rf,
    atributos_b, classes_b,
    scoring=scoring,
    cv=10,
    n_jobs=-1,
    verbose=1
)

print('Resultado cross val:', scores_cross)
print('Acurácia:',  scores_cross['test_accuracy'].mean())
print('Precision:', scores_cross['test_precision_macro'].mean())
print('Recall:',    scores_cross['test_recall_macro'].mean())
print('F1 Score:',  scores_cross['test_f1_macro'].mean())

mushroom_rf = rf.fit(atributos_b, classes_b)
dump(mushroom_rf, open('mushroom_rf.pkl', 'wb'))

diagnostico_predito_rf = mushroom_rf.predict(atributos_teste)

acuracia = accuracy_score(classe_test, diagnostico_predito_rf)
print('Acurácia (rf):', acuracia)

tn, fp, fn, tp = confusion_matrix(classe_test, diagnostico_predito_rf).ravel()

especificidade = tn / (tn + fp)
sensibilidade  = tp / (tp + fn)

print('Especificidade (rf):', especificidade)
print('Sensibilidade  (rf):', sensibilidade)