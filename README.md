Forest and Non-Forest Land Cover Classification Using Sentinel-2 Texture Features and Machine Learning Techniques
Project overview
This project investigates the effectiveness of satellite-derived texture features for discriminating forest and non-forest land cover using statistical analysis and machine learning in R.
Research objectives
1.	Analyse and visualise the statistical characteristics of satellite texture features associated with forest and non-forest land cover.
2.	Identify the most informative texture features and spectral bands for land cover discrimination.
3.	Develop and evaluate machine learning models for forest and non-forest classification.
Methodology
•	Data cleaning and transformation.
•	Descriptive statistics and scientific visualisation.
•	Spearman correlation analysis.
•	Wilcoxon rank-sum tests and effect size analysis.
•	Principal Component Analysis.
•	Ridge-regularised Logistic Regression.
•	Random Forest classification.
•	Leave-one-study-area-out cross-validation.
•	Independent testing and feature importance analysis.
Main results
On the testing dataset, Logistic Regression achieved an accuracy of 94.9%, balanced accuracy of 94.8%, F1-score of 76.1% and ROC-AUC of 98.3%.
Random Forest achieved an accuracy of 93.0%, balanced accuracy of 93.3%, F1-score of 69.5% and ROC-AUC of 98.2%.
IMC1 in Band 4 was identified as the most important Random Forest predictor.
Requirements
The project requires R and the following packages:
•	tidyverse
•	skimr
•	patchwork
•	plotly
•	htmlwidgets
•	glmnet
•	ranger
•	yardstick
Package versions are documented in outputs/tables/package_versions.csv.
Reproducing the analysis
1.	Install the required R packages.
2.	Place the original training and testing CSV files in the project root directory.
3.	Set the R working directory to the project root.
4.	Execute Sentinel Forest cover project.R.
The script generates statistical tables, scientific figures, interactive visualisations and trained classification models.
Data
•	sentinel_big_campaign_with_outliers_train.csv
•	sentinel_big_campaign_test.csv
Original dataset documentation, citation and redistribution permissions should be confirmed before public distribution.

