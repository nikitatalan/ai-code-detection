# AI Code Detector

A Streamlit app that gives a programming submission a **suspicion score from 0 to 100** for AI-generated code, based on how the code was typed.

**Live demo:** [aicodedetectorforut.streamlit.app](https://aicodedetectorforut.streamlit.app/)

![Predict page](docs/predict_page.png)

## Why

A programming course suspected that some submissions were written with an AI model, and graders disagreed on how to spot them. Falsely accusing a student is serious, so the app is a review aid, not a verdict: it flags which submissions deserve a closer look.

## Results

A tuned random forest predicts the grader-assigned score with an **average error (MAE) of 10.4 points** on a 0–100 scale, measured over 100 train/test splits.

| Model (average of 100 splits, 80 test rows each) | MAE | RMSE |
| --- | --- | --- |
| Version 1: KNN, 6 raw features | 12.0 | 18.5 |
| Random forest without the new ratio features | 14.5 | 19.6 |
| **Version 2: random forest with ratio features (final)** | **10.4** | **14.8** |

On the held-out test split of the deployed model, MAE is 10.3 and RMSE 14.8, against 31.8 and 36.1 for always predicting the training mean.

RMSE is clearly above MAE, so a few predictions miss by a lot. That is why a score is a reason to look closer, not proof of AI use.

![Actual vs predicted score](docs/actual_vs_predicted.png)

## What changed in version 2

Version 1 (`notebook.ipynb`) was a KNN model that reported an MAE of 10.8 and an RMSE of 15.2. Those numbers were too optimistic: the feature threshold and k were chosen on the same rows used for testing, and outliers had been removed from the test rows. Over 100 fresh splits the same model averages 12.0 and 18.5.

Version 2 (`notebook1.ipynb`) has the lower RMSE in **95 of 100 splits**.

| Change | Version 1 | Version 2 | Benefit |
| --- | --- | --- | --- |
| Features | 6 raw columns | Added `relative_typing_variability` and `keys_per_min` | The largest gain: without them the forest is worse than the old KNN |
| Model | KNN, k = 4 | Random forest, 300 trees | Learns which features matter instead of weighing all equally |
| Outliers | Removed 20 rows | Kept all 400 rows | 11 clear AI cases (score 95–100) are back in the data |
| Tuning | On the test set | 10-fold cross-validation on the training set | The test set no longer influences the settings |
| Evaluation | One split | One test split plus 100 repeated splits | The result does not depend on one lucky split |
| Saved files | Model and scaler | One pipeline file | The app cannot prepare inputs differently from training |

![Test error over 100 splits](docs/old_vs_new.png)

## Data

`data-4.csv` holds 400 submissions. Each row is one programming submission: 18 numeric telemetry columns (keystrokes, typing rhythm, pauses, paste activity, timing, code style, runs), the editor used, and `ai_score`, a suspicion score from 0 (clearly hand-typed) to 100 (clearly pasted) assigned by senior graders.

Source: Dataset provided by the University of Twente

The strongest single column is pasting: the average score rises from 15 for submissions with up to 5% pasted characters to 98 for those with over 30%. Typing rhythm, once made relative to typing speed, is stronger still: the average score falls from 75 in the steadiest quarter of submissions to 4 in the most irregular quarter.

![Average score by share of pasted characters](docs/score_by_paste_band.png)

## Method

**New features.** A spread of 50 ms between keys is steady for a slow typist and erratic for a fast one, so the raw column hides the signal. Dividing by typing speed makes typists comparable:

| Feature | Formula | Correlation with score |
| --- | --- | --- |
| `relative_typing_variability` | `inter_key_std_ms / median_inter_key_ms` | −0.75 (raw `inter_key_std_ms`: −0.45) |
| `keys_per_min` | `total_keystrokes / time_on_problem_min` | +0.43 (raw `total_keystrokes`: +0.33) |

`relative_typing_variability` alone carries 66% of the forest's feature importance. `paste_char_ratio` is next with 8%.

**Preparation.** `editor_type` is one-hot encoded, skewed features get a square root, and numeric features are scaled. The ratios replace their four source columns, which gives 20 model inputs. All steps sit inside one scikit-learn pipeline, so cross-validation never sees data from the held-out fold.

**Model.** Linear regression, a decision tree, a random forest and KNN were compared with 10-fold cross-validation on the training split. The forest had the lowest RMSE (15.0), and a random search lowered it to 14.6. Final settings: 300 trees, `max_depth=12`, `max_features=17`, `min_samples_leaf=3`. The 80/20 split is stratified by editor (`random_state=40`).

## The app

- **Explore page:** query views (score by paste band, score by time on problem, typing-pattern quartiles, feature correlation, filtered rows) with a minimum-score slider and a range filter, including both new ratio features.
- **Predict page:** enter seven main telemetry values, and optionally 12 more. The app shows a score from 0 to 100, with the relative typing variability and typing speed compared to the dataset median.

## Run locally

```bash
git clone https://github.com/nikitatalan/ai-code-detection.git
cd ai-code-detection
pip install -r requirements.txt
streamlit run main.py
```

## Project structure

```
main.py                Streamlit app (Explore and Predict pages)
features.py            Ratio functions shared by the notebook and the app
notebook1.ipynb        Version 2: features, model comparison, tuning, evaluation
notebook.ipynb         Version 1: original KNN analysis, kept for comparison
data-4.csv             Dataset (400 submissions)
detector_model.joblib  Trained pipeline
requirements.txt
docs/                  Screenshots and charts for this README
```


## Limitations and next steps

- **One split can mislead.** With `random_state=42`, used first, the final settings give a test RMSE of 18.0. With `random_state=40` they give 14.8. The 100-split average is therefore the main result. It may still be slightly optimistic, because the features and settings were chosen using part of the same 400 submissions.
- **Compare with gradient boosting,** tuned with the same cross-validation.
- **Remove impossible rows.** 4 rows have a longest typing stretch longer than the whole session.
- **Explain each score** by showing which features differ most from typical submissions.

## Team and my role

Group project for the Information Diamond module, University of Twente, 2026, by Nikita Talan, Andrii Zhornyak, Oleksandr Sysak and Dima Zhupanenko.

My part in version 1: data cleaning and analysis, including outlier handling, the feature-correlation analysis and feature selection, and tuning k.

Version 2 is my own follow-up work after the group project: the new features, the random forest, the evaluation over repeated splits, and the matching changes to the app.
