# Curated notes on tabular ML practice

Short, advisory notes retrieved for the Experimenter when `amlab run --assist` is on.
Each `##` section is one retrievable note. Platform rules always win over these notes.

## Target leakage: features recorded after the outcome
A column filled in only after the outcome is known (closing dates, review statuses,
refund flags, follow-up codes) predicts the label almost perfectly in training and is
useless at prediction time. Warning signs: one feature carries most of the importance,
a single feature alone scores near perfectly, or missingness itself tracks the label.
Drop the column and check whether the score falls to a believable level.

## Proxies of the label with high but imperfect fidelity
A leak need not be exact. A column that matches the label 85 to 95 percent of the time,
for example a status code derived from the outcome, still inflates scores. Compare the
score with and without the strongest feature; a large drop for one feature that has no
plausible causal story is a reason to remove it, not a win.

## Entities that appear in several rows
When one customer, patient or device contributes many rows, a random split puts the same
entity in training and validation, and the model memorises the entity. Use grouped
splits by the entity column. Treat high-cardinality identifier columns as entity keys,
never as features.

## Time-ordered data
With a time column, validate on later periods than the training data. Features computed
over the whole history (global means, future rolling windows, target encodings fitted on
all rows) leak the future. Build lag features only from strictly earlier rows.

## Duplicates and near duplicates
Exact or near duplicate rows split across folds inflate validation scores. If the audit
reports many duplicates, prefer simpler models and expect the honest score to be lower.

## Class imbalance
With a rare positive class, accuracy is misleading. ROC AUC ranks well but hides poor
calibration; balanced accuracy and macro F1 weigh classes equally. Use class weights or
balanced sampling inside the pipeline, never by resampling before the split.

## Categorical columns
One-hot encode low-cardinality categories. For high-cardinality ones use ordinal or
frequency encoding, or target encoding fitted inside each training fold only. Unseen
categories at prediction time must be handled (handle_unknown="ignore" or similar).

## Missing values
Impute inside the pipeline so the imputer is fitted on training folds only. Gradient
boosting libraries handle missing values natively. A missing-indicator column is useful
when missingness is informative, but check that it is not a disguised leak.

## Small datasets
With a few thousand rows or fewer, variance across folds is large. Prefer regularised
linear models or shallow trees, limit hyperparameter search, and report the fold spread.
A gain smaller than the fold standard deviation is noise.

## Strong but legitimate features
A strong feature is not automatically a leak. If it is known at prediction time and has a
plausible causal link to the target (for example credit history for default risk), keep
it. Excluding a valid feature costs performance with nothing gained.

## Hyperparameter search and overfitting the validation folds
Every extra configuration tried on the same folds slightly overfits them. Prefer a few
well-chosen experiments over long sweeps, and expect the hidden lockbox score to sit a
little below the best cross-validation score.

## Interpretable models
When the contract asks for interpretable models, use logistic regression with scaled
inputs, naive Bayes, or a decision tree with a small max_depth. Add interactions or
binned features by hand instead of reaching for ensembles.

## Top-k accuracy and probabilities
Top-k metrics need well-ranked class probabilities. Use models with predict_proba, avoid
hard-voting ensembles, and check that every class appears in the training folds.

## Log loss and calibration
Log loss punishes confident mistakes heavily. Calibrate probabilities (Platt scaling or
isotonic regression inside the pipeline) and clip extreme values.
