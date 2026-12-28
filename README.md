# Mortality Prediction for Critically Ill Patients

This is my individual project for the Data Science and Machine Learning Lab course at Politecnico di Torino (September 2026). The task was to predict whether a critically ill patient is recorded as deceased, using data from the SUPPORT study: 9,105 patients from five US medical centres, 1989 to 1994.

I used a random forest, which got a macro F1 of 0.749 on the evaluation set. Always predicting "died" gets 0.405.

The details are in the [report](Report.pdf) (4 pages).

## What I did

Most of the work was in the data. 33 of the 45 attributes have missing values, so I filled them in and added a column marking where each numerical value was missing. If a doctor never ordered a test, that already says something about the patient. When I tried logistic regression without these columns, macro F1 dropped by about 0.012.

A lot of the columns also repeat each other. For example, there are three different hospital cost columns. I found four groups like this, compared the options with cross-validation and kept one column from each.

Then I tuned four models with grid search and also tried a voting ensemble of logistic regression and random forest. All the preprocessing is inside a scikit-learn pipeline, so it's fitted only on the training folds.

## Results

Macro F1 from 5-fold cross-validation, repeated 3 times:

| Model | Macro F1 |
|---|---|
| Voting ensemble | 0.7534 |
| Random forest | 0.7530 |
| Logistic regression | 0.7457 |
| Decision tree | 0.7090 |
| k-NN | 0.6976 |
| Always "died" | 0.4051 |

![Macro F1 by model](images/model_comparison.png)

The ensemble was only 0.0004 better than the random forest, which is well within the error, so I went with the random forest because it's simpler.

The cross-validation scores are a bit optimistic because I used the whole development set for feature selection and tuning. Some columns, like hospital charges and do-not-resuscitate orders, may also include information from later in the hospital stay, so this shouldn't be used for real clinical decisions.

## Running it

`EDA.ipynb` has the data exploration and all the experiments. `Main.py` trains the final model and writes the predictions to `submission.csv`.

The course data isn't in this repo. To run the code you need `development.csv` and `evaluation.csv` in the project folder. The original dataset is on [UCI](https://archive.ics.uci.edu/dataset/880/support2), but with a different split and format.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python Main.py
```

I used Python 3.14. For the notebook you also need `pip install notebook`.
