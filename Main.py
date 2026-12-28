import pandas as pd
import numpy as np
import random

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

np.random.seed(42)
random.seed(42)
SEED=42
TARGET='death'

dev=pd.read_csv("development.csv")
eva=pd.read_csv("evaluation.csv")

y=dev[TARGET]
eva_id=eva['Id']

numerical_columns=['age','num.co','edu','scoma','avtisst','hday','dnrday','meanbp','wblc','hrt','resp','temp','pafi','alb','bili','sod','ph','glucose','urine','crea','bun','adlsc','charges','sps','surv6m','prg6m']
categorical_columns=['sex','dzgroup','race','dnr']
ordinal_columns=['income','ca']
binary_columns=['diabetes','dementia']

ca_values=['no','yes','metastatic']
income_values=['under $11k','$11-$25k','$25-$50k','>$50k']

keep=numerical_columns+categorical_columns+ordinal_columns+binary_columns

x=dev[keep]
test=eva[keep]


numerical_pipeline=Pipeline([
    ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
    ('scaler', StandardScaler())
])

categorical_pipeline=Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

ordinal_pipeline=Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(categories=[income_values, ca_values])),
    ('scaler', StandardScaler())
])

binary_pipeline=Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])


cls=RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=1, class_weight='balanced', n_jobs=-1, random_state=SEED)

column_trans=ColumnTransformer([
    ('numerical', numerical_pipeline, numerical_columns),
    ('categorical', categorical_pipeline, categorical_columns),
    ('ordinal', ordinal_pipeline, ordinal_columns),
    ('binary', binary_pipeline, binary_columns)
])

model=Pipeline([
    ('prep', column_trans),
    ('model', cls)
])

model.fit(x, y)

pred_final=model.predict(test)
submission=pd.DataFrame({
    'Id': eva_id,
    'Predicted': pred_final
})
submission.to_csv("submission.csv", index=False)
