# Speech: Zhassulan Kainazarov (Modelling & Deployment Lead), about 2:55

Slides 6, 8, 9. Say the text in your own words, but keep the numbers.

## Slide 6, Model comparison (0:40)
Everything runs in one Pipeline, with the same five stratified folds, tuning inside the folds, and the test set used once. XGBoost wins: its test PR-AUC is 0.8446 against 0.7922 for the baseline, an improvement of 0.052, and the interval of the gap is 0.045 to 0.060. Gradient boosting is within 0.01. The test scores are higher than the cross-validation scores for every model, by a similar amount, so the ranking is stable. PR-AUC is more useful than ROC-AUC here because only 24 percent are positive: ROC-AUC is 0.916 against 0.934, PR-AUC 0.792 against 0.845.

## Slide 8, SHAP (0:40)
SHAP explains the best model. Each dot is a person; red is a high value, blue a low one; dots to the right push the prediction up. Marital status, age and capital gain drive the predictions: a married person is pushed up, the young are pushed down, and large capital gains push strongly up while small gains push down. SHAP shows what the model relies on, not cause and effect: marital status is a proxy for age and household. For our question: XGBoost draws 27 percent of its effect from interactions, but products of these columns did not help the linear model, and the capital-gain shape matters more. We used TreeExplainer because the model is a tree ensemble and the values are exact.

## Slide 9, Live demo (1:35), open https://team-26.streamlit.app/
Let us open the live app. Example one is test row 9817, a 40-year-old married professional: XGBoost gives 83.5 percent, the true answer is above 50K, and the waterfall shows education first, then marriage. Example two is test row 32993, a married clerk: 28.9 percent, the model misses her, and the waterfall shows marriage pushing up but her job type, no capital gain and her age keeping her below one half. Now set her capital gain to 8,000: the probability jumps to 99.8 percent, because a gain above 7,000 is almost always a high earner in this data. If a user enters a value outside the training range, the Pipeline still runs, because the form limits the ranges and the encoders ignore unknown categories.

Backup if the app does not open: open `backup/demo_backup.html` and say it is the saved output of the app. Open the app once before the talk so that it is awake.

## Your evidence slides (be ready in Q&A)
E4 hyperparameter tuning, src/data.py, src/pairs.py, models/, deployment on Streamlit Cloud.
