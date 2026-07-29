
# ## Churn Prediction

# Dataset:
# https://raw.githubusercontent.com/alexeygrigorev/datasets/master/course_lead_scoring.csv

# ### Data preparation
# - Download the data and import it with pandas
# - Look at the data
# - Check variables and familirize myself with features/variables
# - Check the column names
# - Check missing variables

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split 
from IPython.display import display
import pickle
from tqdm.auto import tqdm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.metrics import auc
from sklearn.metrics import roc_curve
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import mutual_info_score
import matplotlib.pyplot as plt
#%matplotlib inline

# Paramters
C_best = 0.5
n_split = 10

# Import the dataset
url = 'https://raw.githubusercontent.com/alexeygrigorev/datasets/master/course_lead_scoring.csv'
df = pd.read_csv(url)

# Data preperation
df.columns = df.columns.str.lower().str.replace(' ', '_')

categorical_columns = list(df.dtypes[df.dtypes == 'object'].index)

for c in categorical_columns:
    df[c] = df[c].str.lower().str.replace(' ', '_')


df.isnull().sum()

df.lead_source = df.lead_source.fillna('NA')
df.industry = df.industry.fillna('NA')
df.annual_income = df.annual_income.fillna(0)
df.employment_status = df.employment_status.fillna('NA')
df.location = df.location.fillna('NA')

df.industry.value_counts()

# ### Setting up the validation framework
# - Perform data splitting into train, validation, and test sets. 
# - Use 60% of the data for training, 20% for validation, and 20% for testing. 
# - Make sure to set a random seed for reproducibility.

df_train_full, df_test = train_test_split(df, test_size=0.2, random_state=1)
df_train, df_val = train_test_split(df_train_full, test_size=0.25, random_state=1)
len(df_train), len(df_val), len(df_test)

df_train = df_train.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)

y_train = df_train.converted.values
y_val = df_val.converted.values
y_test = df_test.converted.values

del df_train['converted']
del df_val['converted']
del df_test['converted']

# ### EDA
# - Check missing variables
# - Look at the target variable
# - Look at the categorical and numerical variables

df_train_full.isnull().sum()

df_train_full = df_train_full.reset_index(drop=True)
df_train_full

df_train_full.converted.value_counts(normalize=True)
df_train_full.converted.value_counts()

global_converted_rate = df_train_full.converted.mean()
global_converted_rate.round(2)

categorical = ['lead_source', 'industry', 'employment_status', 'location']
numerical = ['number_of_courses_viewed', 'annual_income', 'interaction_count', 'lead_score']

df_train_full[categorical].nunique()

# ### Feature Importance: Churn rate and risk ratio
# - Feature importance analysis: Analysing which features influence the target variable.
# - Churn rate
# - Risk ratio
# - Mutual information and correlation

# #### Churn/Converted rate

for c in categorical:
    print(c)
    df_group = df_train_full.groupby(c).converted.agg(['mean', 'count'])
    df_group['diff'] = df_group['mean'] - global_converted_rate
    df_group['risk'] = df_group['mean'] / global_converted_rate
    display(df_group)
    print()


# ### Mutual Information and Correlation

def mutual_info_churn_score(series):
    return mutual_info_score(df_train_full.converted, series)

mi = df_train_full[categorical].apply(mutual_info_churn_score)
mi.sort_values(ascending = False)

df_train_full[numerical].corrwith(df_train_full.converted).sort_values(ascending = False)

# ### One-hot encoding

dv = DictVectorizer(sparse=False)
train_dict = df_train[categorical + numerical].to_dict(orient = 'records')
X_train = dv.fit_transform(train_dict)
dv.get_feature_names_out()

val_dict = df_val[categorical + numerical].to_dict(orient = 'records')
X_val = dv.transform(val_dict)

# ### Training logistic regression
# - Train the model
# - Apply it to the validation 

model = LogisticRegression(C=1.0, max_iter=10000, random_state=42)
model.fit(X_train, y_train)

model.intercept_
model.coef_[0].round(2)

y_pred = model.predict_proba(X_val)[:, 1]
churn_decision = (y_pred >= 0.5)
df_val[churn_decision]

# #### Model evaluation

accuracy = (y_val == churn_decision.astype('int')).mean().round(2)
accuracy

# ### Model interpretation
# - Look at the coefficients of the model. 
# - Train the model with fewer variables

dict(zip(dv.get_feature_names_out(), model.coef_[0].round(3)))

dicts = {}
dicts_val = {}

for col in categorical:
    cols = [c for c in categorical if c != col] + numerical
    dicts[f'without_{col}'] = df_train[cols].to_dict(orient = 'records')
    dicts_val[f'without_{col}'] = df_val[cols].to_dict(orient = 'records')

for col in numerical:
    cols = categorical + [c for c in numerical if c != col]
    dicts[f'without_{col}'] = df_train[cols].to_dict(orient = 'records')
    dicts_val[f'without_{col}'] = df_val[cols].to_dict(orient = 'records')

# ##### Training smaller models

X_trains = {}
X_vals = {}

keys = [
    'without_annual_income',
    'without_employment_status',
    'without_lead_source',
    'without_location',
    'without_number_of_courses_viewed',
    'without_interaction_count',
    'without_industry',
    'without_lead_score'
]

for i, key in enumerate(keys, start=1):
    dv = DictVectorizer(sparse=False)
    model_name = f'model{i}'
    X_trains[model_name] = dv.fit_transform(dicts[key])
    X_vals[model_name] = dv.transform(dicts_val[key])

accs = {}

for name in X_trains:
    X_train_i = X_trains[name]
    X_val_i = X_vals[name]

    model_i = LogisticRegression(C=1.0, max_iter=10000, random_state=42)
    model_i.fit(X_train_i, y_train)

    y_pred_i = model_i.predict_proba(X_val_i)[:, 1]
    accs[name] = (y_val == (y_pred_i >= 0.5).astype('int')).mean()

accs

abs(accuracy - list(accs.values())).min()
dict(zip(keys, accuracy - list(accs.values())))

# ### Model fitting with different Cs

accs_diff_c = {}

for c in [0.01, 0.1, 1, 10, 100]:
    model_c = LogisticRegression(C=c, max_iter=10000, random_state=42)
    model_c.fit(X_train, y_train)

    y_pred_c = model_c.predict_proba(X_val)[:, 1]
    accs_diff_c[c] = (y_val == (y_pred_c >= 0.5).astype('int')).mean()

accs_diff_c

accs_diff_c = {}

for c in [0.01, 0.1, 1, 10, 100]:
    model_c = LogisticRegression(C=c, max_iter=10000, random_state=42)
    model_c.fit(X_trains['model7'], y_train)

    y_pred_c = model_c.predict_proba(X_vals['model7'])[:, 1]
    accs_diff_c[c] = (y_val == (y_pred_c >= 0.5).astype('int')).mean()

accs_diff_c

# ### Model evaluation
# #### Model accuracy and dummy model
# - Check different decision boundary thresholds
# - Fit dummy model

accuracy_score(y_val, y_pred >= 0.5)
thresholds = np.linspace(0, 1, 21)

results_accs = []

for t in thresholds:
    score = accuracy_score(y_val, y_pred >= t)
    print('%.2f, %.3f' % (t, score))
    results_accs.append(score)

plt.plot(thresholds, results_accs)

# #### Confusion table

true_positive = ((y_pred >= 0.5) & (y_val == 1)).sum()
true_negative = ((y_pred <= 0.5) & (y_val == 0)).sum()
false_positive = ((y_pred >= 0.5) & (y_val == 0)).sum()
false_negative = ((y_pred <= 0.5) & (y_val == 1)).sum()

confusion_matrix = np.array([
    [true_negative, false_positive],
    [false_negative, true_positive]
])
confusion_matrix

(confusion_matrix / confusion_matrix.sum()).round(2)

# #### Precision
# Out of all people who have recieved a promotional emails because they are predicted to churn, 86% of them actually are going to churn and 14% are not to churn. Yet, these 14% people still gonna the promotional email with 25% discount emails from the company.

precision = true_positive / (false_positive + true_positive)
precision
 
# #### Recall
# Approximately 11% of customers will churn and not going to recieve the promotional emails from the company. However, 89% of people, who will churn, is going to recieve the emails. Right on the spot.

recall = true_positive / (false_negative + true_positive)
recall

# #### ROC curve

# #### TPR and FPR
# - The higher the TPR is better. TPR and Recall are the same values.
# - The smaller the FPR is better

tpr = true_positive / (true_positive + false_negative)
tpr

fpr = false_positive / (true_negative + false_positive)
fpr

# ### ROC curves

scores_auc = []

threshold = np.linspace(0,1, 100)

for t in threshold:

    tp = ((y_pred >= t) & (y_val == 1)).sum()
    tn = ((y_pred < t) & (y_val == 0)).sum()
    fp = ((y_pred >= t) & (y_val == 0)).sum()
    fn = ((y_pred < t) & (y_val == 1)).sum()

    tpr = tp / (tp + fn)
    fpr = fp / (tn + fp)

    scores_auc.append((t, tp, tn, fp, fn, tpr, fpr))
 

df_scores_auc = pd.DataFrame(scores_auc, columns=['t', 'tp', 'tn', 'fp', 'fn', 'tpr', 'fpr'])
df_scores_auc

plt.plot(df_scores_auc['t'], df_scores_auc['tpr'], label = 'TPR')
plt.plot(df_scores_auc['t'], df_scores_auc['fpr'], label = 'FPR')
plt.plot(df_scores_auc['fpr'], df_scores_auc['tpr'], label = 'ROC')
plt.legend()

fpr, tpr, threshold = roc_curve(y_val, y_pred)

plt.plot(fpr, tpr, label = 'ROC')

plt.xlabel('FPR')
plt.ylabel('TPR')
plt.title('ROC curve')

# ### AUC curve
# - Area under the ROC curve

auc(fpr, tpr)

auc(df_scores_auc['fpr'], df_scores_auc['tpr'])

# ### Cross-Validation and Hyperparameter tuning

def train_function(df_train, y_train, C = 1.0):
    dict_train = df_train[categorical + numerical].to_dict(orient = 'records')
    dv = DictVectorizer(sparse=False)

    X_train = dv.fit_transform(dict_train)

    model = LogisticRegression(C = C, max_iter = 10000, random_state=42)
    model.fit(X_train, y_train)

    return dv, model

def predict_function(dv, model, df):
    dict_pred = df[categorical + numerical].to_dict(orient = 'records')
    
    X_pred = dv.transform(dict_pred)
    y_pred = model.predict_proba(X_pred)[:, 1]

    return y_pred

for c_candidte in [0.001, 0.01, 0.1, 0.5, 1, 5, 10]:
    scores = []

    kfold = KFold(n_splits=n_split, shuffle=True, random_state=1)

    for train_idx, val_idx in tqdm(kfold.split(df_train_full)):
        train_fold = df_train_full.iloc[train_idx]
        val_fold = df_train_full.iloc[val_idx]

        y_train = train_fold.converted.values
        y_val = val_fold.converted.values

        dv, model = train_function(train_fold, y_train, C = c_candidte)
        y_pred = predict_function(dv, model, val_fold)

        auc = roc_auc_score(y_val, y_pred)
        scores.append(auc)
    print(f'C = {c_candidte}: mean = {np.mean(scores)} and std = {np.std(scores)}')

# ### Final model fitting
y_train_full = df_train_full.converted.values
dv, model = train_function(df_train_full, y_train_full, C = C_best)
y_pred = predict_function(dv, model, df_test)

auc = roc_auc_score(y_test, y_pred)
print(f'The churning prediction accuracy by AUC: {auc}')

# ### Deployment

# #### Save the model
output_file = f'model_C = {C_best}.bin'

with open(output_file, 'wb') as f_out:
    pickle.dump((dv, model), f_out)
