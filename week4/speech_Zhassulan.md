# Speech: Zhassulan Kainazarov (Modelling and Deployment Lead), about 3:00

Slides 6, 8 and 9. Say the text in your own words, but keep the numbers.

## Slide 6, Model comparison (0:40)
All five models use the same Pipeline and the same five stratified folds. We tuned them inside the folds and used the test set only once. XGBoost is the best model. Its test PR-AUC is 0.8446 against 0.7922 for the baseline. The gain is 0.052, and the 95 percent interval is 0.045 to 0.060. Gradient boosting is within 0.01. We use PR-AUC, because only 24 percent of people earn more than 50K. ROC-AUC moves only from 0.916 to 0.934, but PR-AUC moves from 0.792 to 0.845.

## Slide 8, SHAP (0:40)
SHAP explains the best model. Each dot is a person, red is a high value, and dots on the right push the prediction up. The top three features are marital status, age and capital gain. Married people are pushed up, young people are pushed down, and large capital gains push up a lot. SHAP shows what the model uses, not cause and effect. For our question: 27 percent of the XGBoost effect comes from interactions, but pairs did not help the linear model. The shape of capital gain matters more. We used TreeExplainer, so the values are exact.

## Slide 9, Live demo (1:35), https://team26-income.streamlit.app/
This is our app. It is a form with 12 fields. I press Predict and get the probability from both models and a SHAP waterfall.
Example A is test row 9817, a 40-year-old married man with a Prof-school degree. XGBoost gives 83.5 percent. He really earns more than 50K, so the model is right. The model starts at 24 percent. Education adds the most, plus 1.57, then marriage plus 0.70 and his job plus 0.42.
Example B is test row 32993, a married clerk. XGBoost gives 28.9 percent, but she earns more than 50K, so the model misses her. Marriage and being a wife push her up. Race, age and no capital gain push her down and keep her below one half.
Now I set her capital gain to 8,000. The probability jumps to 99.8 percent. In our data almost everybody with a gain above 7,000 earns more than 50K, and the model learned this.
The form only accepts values from the training data, for example age from 17 to 90.

Before the talk: open the link 10 to 15 minutes early and press Predict once. If it does not answer in 20 seconds, run streamlit run app.py, then open backup/app_backup.html.

## Your evidence slides (be ready in Q&A)
E4 hyperparameter tuning, src/data.py, src/pairs.py, src/predict.py, app.py, tests/, models/, deployment on Streamlit Community Cloud.
