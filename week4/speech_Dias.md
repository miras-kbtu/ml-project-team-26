# Speech: Dias Lesbay (Report Lead), about 1:55

Slides 3 and 11. Say the text in your own words, but keep the numbers.

## Slide 3, Research question (1:20)
Good morning, I am Dias, the report lead, and I start with the question behind our project. Imagine a bank rejects your loan. You have the right to ask why. A logistic regression can answer, because every feature adds a fixed amount to the decision, and the bank can read it. But it is additive: it cannot see that education matters differently for married and unmarried people. Tree models such as XGBoost see this, but nobody can read them. So our question: what is the smallest number k of pairwise interactions, chosen by XGBoost's own SHAP interaction scores, that brings a logistic regression within 0.01 PR-AUC of XGBoost? Within 0.01 means that the upper end of the 95% bootstrap interval of the test gap is below 0.01. Before the experiments we expected five or fewer. Two sub-questions: are SHAP-ranked pairs better than random pairs, and how much of the gap do splines close without any pair? The question is the one from our proposal; the only change is that we rank pairs among the 12 original features, which gives 66 pairs. All numbers on the next slides are in our technical report, which has all ten sections, the ablation study and the error analysis.

## Slide 11, Our answer (0:35)
Our answer: no. For k from 0 to 20 the test gap to XGBoost stays at about 0.05 and the upper end of its interval is never below 0.01, so the hypothesis k at most five is rejected. Random pairs work as well as SHAP pairs, so ranking by SHAP adds nothing. The reason is that the gap lives in the shape of single features, mainly capital gain: splines and capital gain as categories close 55 percent of it, and pairs close none. We would not use any of these models for real decisions about people, because the data are from 1994 and the model uses sex and race. Everything is in our report, the code is on GitHub and the app is online. Thank you, we are happy to take your questions.

## Your evidence slides and the report (be ready in Q&A)
The technical report (all 10 sections), the ablation and error-analysis runs (`team26_Week4_experiments.py`, `results/`), E6 who did what, E8 traceability, E9 references, and your review of sections 10, 11 and 13 of the Week 3 notebook.
