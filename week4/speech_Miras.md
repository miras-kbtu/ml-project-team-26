# Speech: Miras Shaltayev (Feature Engineer), about 3:05

Slides 1, 2, 4, 5, 7, 10. Say the text in your own words, but keep the numbers.

## Slide 1, Title (0:05)
Hello, we are team 26. Our project asks how much an interpretable model can learn from an opaque one.

## Slide 2, Who presents what (0:10)
Three of us present: Dias the question and the answer; Miras the data, the engineering insight, the ablation and the limits; Zhassulan the models, SHAP and the live demo. Everyone answers questions on every part.

## Slide 4, Our data in numbers (0:30)
The data are 48,842 census records with 14 attributes. 24 percent earn more than 50 thousand dollars, so we use PR-AUC. About 7 percent of the rows have a missing value, and those people earn more than 50K much less often, so missing is information. We split once, 80 and 20 percent, stratified, with random state 42, and touched the test part only once at the end.

## Slide 5, Key feature engineering insight (1:00)
Our key insight comes from the data, not from the model. Look at capital gain: among people with gains of 1 to 3 thousand dollars, nobody earns more than 50K, and above 7 thousand dollars, 98 to 99 percent do. A straight line in a logistic regression cannot follow that. So we added a log and a zero flag, and the cross-validated PR-AUC rose from 0.7614 to 0.7708. We did similar things for age and hours with splines, and gave missing values their own Unknown level. All steps sit inside a Pipeline, so nothing leaks, and in the end the model sees 53 features from the original 14.

## Slide 7, Ablation (0:40)
To see what matters, we removed one component at a time with the same folds. For XGBoost the only thing that matters is tuning, minus 0.004; removing the feature selection or the engineered features changes nothing, because trees find these shapes themselves. For the logistic regression, removing the splines costs 0.013 and removing the capital-gain features about 0.010, and adding PCA is a disaster: minus 0.06. When we diagnose the gap, splines plus capital gain as categories close 55 percent of it, and pairs close none. The gap lives in the shape of single features, not in interactions. We removed the selector by building the same Pipeline without the selector step.

## Slide 10, Where the model fails (0:40)
Where the model fails. At the default threshold it makes 756 false negatives and 421 false positives. The main error is a missed high earner with an ordinary profile: for example this married clerk, example B, where race, age and no capital gain keep the probability at 29 percent. The limits are specific: the data are from 1994, the recall for women is 0.56 against 0.70 for men, and the model uses sex and race, so we would not trust it for real decisions. Next we would audit the group differences and test shape functions for the pairs, as in explainable boosting machines. With more data, such as employer, experience and household, we would repeat the pair test with repeated cross-validation, since our single split cannot detect differences below about 0.008.

## Your evidence slides (be ready in Q&A)
E1 pipeline, E2 feature engineering decisions, E3 feature selection (L1 against SelectKBest, PCA), E5 what failed, Week 2 notebook.
