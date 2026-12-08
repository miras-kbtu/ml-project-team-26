# Team 26: presentation script, demo plan and Q&A (8 min + 5 min)

Slides: `team26_Week4_Slides.pptx` / `.pdf` (the official template: slides 1 to 11 are the talk, slide 12 is the divider, slides 13 to 21 are the evidence slides E1 to E9, which are not presented). The full text of each part is in the speaker notes of the pptx.
Rule: you will be stopped at 8:00. The plan below takes about 7:55.

## Who speaks and for how long

| Time | Slide | Speaker | Content |
|---|---|---|---|
| 0:00 | 1 Title | Miras | one sentence (0:05) |
| 0:05 | 2 Who presents what | Miras | the three parts (0:10) |
| 0:15 | 3 Research question | Dias | the question and why it matters, no model results yet (1:20) |
| 1:35 | 4 Our data in numbers | Miras | 48,842 records, 24% positive class (0:30) |
| 2:05 | 5 Key feature engineering insight | Miras | capital gain is not a straight line (1:00) |
| 3:05 | 6 Model comparison | Zhassulan | one Pipeline, five models, XGBoost best, +0.052 PR-AUC (0:40) |
| 3:45 | 7 Ablation | Miras | which component contributes most (0:40) |
| 4:25 | 8 SHAP | Zhassulan | beeswarm, top 3 features in plain words (0:40) |
| 5:05 | 9 Live demo | Zhassulan | follow the demo steps below (1:35) |
| 6:40 | 10 Where the model fails | Miras | errors, limits, sex and race warning (0:40) |
| 7:20 | 11 Our answer | Dias | no k up to 20 within 0.01, why, what to remember (0:35) |
| 7:55 | 11 Questions | all | 5 minutes of Q&A |

Speaking time: Dias 1:55 (slides 3 and 11), Miras 3:05, Zhassulan 2:55. The buffer is only 5 seconds, so speak at a steady pace and do not add extra sentences. The full text of each person is in `speech_Dias.md`, `speech_Miras.md`, `speech_Zhassulan.md`.
Rehearse with a timer at least twice.

## Live demo, exact steps (Zhassulan)

Open the URL on the slide (log in is not needed). Before the presentation: open the app once, so that it is awake.

1. The example selector is on "Example A: 40, married, Prof-school (the model is right)". Say: 40-year-old married professional with 15 years of education. XGBoost: **83.5%**. Read the waterfall: education adds most (+1.57), then marriage (+0.70), the job (+0.42).
2. Choose "Example B: 32, married clerk (the model misses her)". XGBoost: **28.9%**, the model misses her. Say: marriage pushes up, but race, age and no capital gain keep her below 50%. Only 14% of clerks earn more than 50K.
3. Set **Capital gain** to 8000. The probability jumps to **99.8%**. Say: a capital gain above 7,000 is almost always a high earner in this data, which is the shape that logistic regression cannot follow with a straight line.
4. If time is left (not planned): change **Education** to HS-grad in Example A, the probability falls to **35.3%**.
5. Point to the SHAP waterfall: red pushes towards >50K, blue towards <=50K, one bar per feature.

Backup plan, in this order:
- The app is slow: wait 20 seconds, it may be starting up.
- The app does not open: open `backup/app_backup.html` (offline, three cases with the same numbers: A, B and B with capital gain 8,000) and tell the audience that it is the saved output of the app. The rubric deducts only 5 points for an HTML backup, and 20 for a screenshot, so never show a plain screenshot.
- Test the backup file on the presentation computer before the day.

## Questions and answers (any of you may be asked, learn all of them)

**Why PR-AUC and not accuracy?** Only 24% earn more than 50K, so always saying "<=50K" gives 76% accuracy. PR-AUC looks at how well the model finds the positive class. ROC-AUC hides the differences (0.916 for the baseline against 0.934 for XGBoost), PR-AUC shows them (0.792 against 0.845).

**How did you avoid leakage?** The split was made first (stratified 80/20), all exploration used the training part, and every step (imputer, encoder, splines, selector, and the SHAP ranking of pairs) is inside a Pipeline fitted on the training part of each fold. The test set was scored once. One small leak: the XGBoost that ranks the pairs uses parameters tuned on all training data. It cannot change the answer because the gap is 0.04 in CV and 0.05 on the test set.

**What does "within 0.01" mean?** The upper end of the 95% paired-bootstrap confidence interval of the test PR-AUC gap between XGBoost and the logistic regression is below 0.01. For every k it was 0.0575 to 0.0592.

**What are SHAP interaction values?** For a tree model, SHAP splits a prediction into main effects of single features and effects of pairs of features. We summed them over the encoded columns of each original feature, took the mean absolute value as a score for each of the 66 pairs, and added the top-k pairs as products to the logistic regression.

**Why did the grid pick k = 0?** No added pair improved the cross-validated PR-AUC. At C = 30 it is 0.7870 for k = 0 and goes down to 0.7788 at k = 20.

**Why are random pairs as good as SHAP pairs?** Because pairs are not what the logistic regression lacks. The diagnostic shows that the part of the gap that we could explain comes from the shape of single features, mainly capital gain: splines and capital gain as categories close 55% of the gap, pairs close none.

**Why XGBoost and not gradient boosting?** XGBoost has the best cross-validated PR-AUC (0.8294 against 0.8267). The difference is below the std over the folds, but on the test set the paired bootstrap gives a gap of 0.0050 (0.0027 to 0.0074), so XGBoost is slightly better.

**How does early stopping work here?** 15% of the training data is a stratified validation part, the preprocessing is fitted on the other 85%, and XGBoost stops when the validation PR-AUC (aucpr) does not improve for 50 rounds. It picked 536 trees at learning rate 0.03.

**How is tuning done inside the Pipeline?** The parameters have the prefix `model__`, so the preprocessing is refitted in every fold. RandomizedSearchCV with 50 candidates for the random forest, gradient boosting and XGBoost, GridSearchCV (35 combinations) for k and C. We report best parameters, CV before and after tuning, and the time.

**Why one-hot encoding and not target encoding?** No column has high cardinality after grouping rare countries, and target encoding would add a leakage risk. The tree models use the same one-hot columns so that all scores are comparable.

**Why the L1 selector and not PCA?** L1 keeps 53 of 65 columns at the same score (0.7851). PCA with 90% of the variance lowers the PR-AUC to 0.7264 because it sorts by variance, not by relevance for the class.

**Test scores are higher than CV scores. Is something wrong?** All five models move up by a similar amount and keep their order (+0.007 for the linear models, +0.013 to +0.015 for the trees). The final models are trained on all 39,032 rows, while a CV model sees about 31,200, and the test part may be a little easier.

**Does the model discriminate by sex or race?** It uses both. Recall of the >50K class is 0.699 for men and 0.561 for women, and the false positive rate is 0.084 against 0.015, which follows the base rates of the 1994 data (30.4% of men and 11.5% of women earn more than 50K). Removing sex and race did not change PR-AUC (0.8286 against 0.8293 in CV), but we have not tested whether the group differences shrink. In the app, changing the clerk to a white man raises the probability from 29% to 44%, so the model must not be used for real decisions.

**What would you do differently with more data?** (1 to 2 sentences) With more data, especially employer, experience and household information, we would retest the pairs with additive shape functions as in explainable boosting machines and with repeated cross-validation, because our single split cannot detect differences below about 0.008. More data would also let us check whether the group differences between women and men shrink.

**Is the model calibrated?** No, we did not calibrate the probabilities. The threshold 0.5 gives recall 0.676 and precision 0.790 for the >50K class. A threshold of 0.391 from out-of-fold predictions gives recall 0.760 and precision 0.707, and F1 changes only from 0.7286 to 0.7326.

**What does the app do?** A 12-field form (education by name, Unknown allowed), the probability from XGBoost and from the logistic regression, and a SHAP waterfall of the XGBoost prediction with one bar per original feature (the one-hot and spline columns are summed back).

**Which part is yours?** Everybody must be able to answer about every part. "That was my teammate's part" costs 5 points each time. If you are not sure, give a confident partial answer.

## Checklist before the presentation

- [ ] The app opens from another computer and another network (phone with mobile data), without login.
- [ ] `backup/app_backup.html` opens on the presentation computer.
- [ ] The URL on slides 1, 9 and 11 is https://team26-income.streamlit.app/ (already built in).
- [ ] Each of you rehearsed your part with a timer, total under 8 minutes.
- [ ] Slides submitted as PDF and pptx: `team26_Week4_Slides.pdf` and `team26_Week4_Slides.pptx`.
- [ ] Everybody can answer the questions above without notes.
