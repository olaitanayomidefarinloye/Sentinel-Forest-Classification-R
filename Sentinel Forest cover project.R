Team memeber: Olaitan Ayomide Farinloye & Faya Justin Temessadouno
Project Name: Forest and Non-Forest Land Cover Classification Using Sentinel-2 Texture Features and Machine Learning Techniques
Project overview
This project investigates the effectiveness of satellite-derived texture features for discriminating forest and non-forest land cover using statistical analysis and machine learning in R.
Research objectives
1.	Analyse and visualise the statistical characteristics of satellite texture features associated with forest and non-forest land cover.
2.	Identify the most informative texture features and spectral bands for land cover discrimination.
3.	Develop and evaluate machine learning models for forest and non-forest classification.

# 01. Project setup 
 
required_packages <- c("tidyverse", "skimr", "patchwork", "plotly",
                       "htmlwidgets", "glmnet", "ranger", "yardstick")

# Install missing packages once in the R Console if prompted.
# install.packages(c("tidyverse", "skimr", "patchwork", "plotly","htmlwidgets", "glmnet", "ranger", "yardstick"))
 
missing_packages <- required_packages[!vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages) > 0) {stop("Install the missing R packages first: ",
       paste(missing_packages, collapse = ", "))}
 
suppressPackageStartupMessages({
  library(tidyverse)
  library(skimr)
  library(patchwork)
  library(plotly)
  library(htmlwidgets)
  library(glmnet)
  library(ranger)
  library(yardstick)})
 
for (folder in c("data", "scripts", "outputs/figures", "outputs/tables",
                 "outputs/interactive", "outputs/models", "report")) {dir.create(folder, recursive = TRUE, showWarnings = FALSE)}

# Use the original project-root filenames
train_name <- "sentinel_big_campaign_with_outliers_train.csv"
test_name <- "sentinel_big_campaign_test.csv"
if (all(file.exists(c(train_name, test_name)))) {
  data_dir <- "."}
else if (all(file.exists(file.path("data", c(train_name, test_name))))) {
  data_dir <- "data"}else {stop("Both Sentinel CSV files must be in the project root or data/ folder. ",
       "Current working directory: ", getwd())}

# Functions for consistent exports.
save_figure <- function(plot_object, filename, width = 10, height = 7) {
  ggsave(file.path("outputs/figures", filename), plot = plot_object,
         width = width, height = height, dpi = 300)}
save_table <- function(table_object, filename) {write.csv(table_object, file.path("outputs/tables", filename),
            row.names = FALSE)}
 



#Step 2 — Data Import and Initial Inspection

#Install the essential R packages

install.packages(c("tidyverse", "skimr"))

#Set the working directory
setwd("C:/Users/USER/OneDrive - WASCAL/Desktop/R PROJECT ANALYSIS")
getwd()
list.files()
# To get the work directory
getwd()
list.files(recursive = TRUE, pattern = "\\.csv$")

# Import the training dataset
sentinel_train <- read.csv("sentinel_big_campaign_with_outliers_train.csv")

# Import the testing dataset
sentinel_test <- read.csv("sentinel_big_campaign_test.csv")

# Display the first six observations
head(sentinel_train)
head(sentinel_test)

# Check the dataset dimensions
dim(sentinel_train)
dim(sentinel_test)

# Display variable names
names(sentinel_train)
names(sentinel_test)

# Examine the data structure and variable types
str(sentinel_train)
str(sentinel_test)

# Identify variables present only in the training dataset
setdiff(names(sentinel_train), names(sentinel_test))

#Step 3 — Data Cleaning and Transformation

# Count missing values in each dataset
sum(is.na(sentinel_train))
sum(is.na(sentinel_test))

# Identify missing values in each variable
colSums(is.na(sentinel_train))
colSums(is.na(sentinel_test))

#Checking duplicate observations

# Count completely duplicated rows
sum(duplicated(sentinel_train))
sum(duplicated(sentinel_test))


# Identify repeated segment-band observations
sentinel_train %>%count(Study_Area, Segment_id, band) %>%filter(n > 1)

#Harmonising the entropy variables

# Distinguish response entropy from texture entropy
sentinel_train_clean <- sentinel_train %>%
  rename(Response_Entropy = Entropy) %>%
  rename(Entropy = Entropy.1)

#Selecting the relevant variables

# Remove variables unrelated to satellite texture classification
sentinel_train_clean <- sentinel_train_clean %>% select(-Task_id,-Majority_response,-is_match,
-Response_Entropy,-Mean_duration_response)

# Remove unnecessary variables if they exist
sentinel_train_clean <- sentinel_train_clean %>%
  select(-any_of(c("Task_id","Majority_response","is_match","Response_Entropy","Mean_duration_response)))
#checking the dimension
dim(sentinel_train_clean)
dim(sentinel_test)

# To Verify that both datasets contain the same variables

# Compare variable names
setequal(names(sentinel_train_clean), names(sentinel_test))

# Ensure consistent column order
sentinel_train_clean <- sentinel_train_clean %>%
  select(all_of(names(sentinel_test)))

# Verify identical variable names and order
identical(names(sentinel_train_clean), names(sentinel_test))

# Check duplicates after removing unnecessary variables
sum(duplicated(sentinel_train_clean))

# Remove identical duplicate observations
sentinel_train_clean <- sentinel_train_clean %>%
  distinct()

# Verify the removal of duplicates
sum(duplicated(sentinel_train_clean))

# Check the updated dimensions
dim(sentinel_train_clean)

# To Verify the number of observations per segment

sentinel_train_clean %>%
  count(Study_Area, Segment_id) %>%
  count(n)

# Verify testing segment completeness
sentinel_test %>%
  count(Study_Area, Segment_id) %>%
  count(n)

# To Convert categorical variables into factors

# Standardise categorical variables in the training dataset
sentinel_train_clean <- sentinel_train_clean %>%
  mutate(
    PRODES_class = as.factor(PRODES_class),
    Study_Area = as.factor(Study_Area),
    band = as.factor(band))

# Standardise categorical variables in the testing dataset
sentinel_test_clean <- sentinel_test %>%
  mutate(PRODES_class = as.factor(PRODES_class),Study_Area = as.factor(Study_Area),
    band = as.factor(band))

str(sentinel_train_clean)
str(sentinel_test_clean)

# To Examine the class distribution

# Count unique training segments per land cover class
sentinel_train_clean %>%
  distinct(Study_Area, Segment_id, PRODES_class) %>%
  count(PRODES_class)

# Count unique testing segments per land cover class
sentinel_test_clean %>%
  distinct(Study_Area, Segment_id, PRODES_class) %>%
  count(PRODES_class)

# To Identify the texture variables

# Identify the numerical texture features
texture_features <- setdiff(
  names(sentinel_train_clean),
  c("Segment_id", "Study_Area", "PRODES_class", "band")
)

# Display the selected texture features
texture_features

# Check the number of texture features
length(texture_features)


# Detect potential outliers using the IQR method
outlier_analysis <- sentinel_train_clean %>%
  pivot_longer(
    cols = all_of(texture_features),
    names_to = "Feature",
    values_to = "Value"
  ) %>%
  group_by(band, Feature) %>%
  mutate(
    Q1 = quantile(Value, 0.25),
    Q3 = quantile(Value, 0.75),
    IQR = Q3 - Q1,
    Lower_limit = Q1 - 1.5 * IQR,
    Upper_limit = Q3 + 1.5 * IQR,
    Outlier = Value < Lower_limit | Value > Upper_limit
  ) %>%
  ungroup()


# Calculate the number and percentage of potential outliers
outlier_summary <- outlier_analysis %>%
  group_by(band, Feature) %>%
  summarise(Total = n(),Outliers = sum(Outlier),
    Percentage = round(100 * Outliers / Total, 2),
    .groups = "drop")

# Display features with the highest percentage of outliers
outlier_summary %>% arrange(desc(Percentage))
View(outlier_summary)

# To Visualise potential outliers

# Visualise contrast variability across spectral bands
ggplot(sentinel_train_clean,aes(x = band, y = Contrast)) +geom_boxplot(
    fill = "steelblue",
    outlier.colour = "red") +labs(title = "Outlier Assessment of Contrast",
    x = "Spectral Band",
    y = "Contrast") +
  theme_minimal()

# Restructuring the datasets for machine learning
#Transform the training dataset

# Restructure training data from long to wide format
sentinel_train_wide <- sentinel_train_clean %>%
  pivot_wider(id_cols = c(Study_Area, Segment_id, PRODES_class),
    names_from = band,
    values_from = all_of(texture_features),
    names_glue = "{.value}_B{band}")

#Transform the testing dataset

# Restructure testing data from long to wide format
sentinel_test_wide <- sentinel_test_clean %>%
  pivot_wider(
    id_cols = c(Study_Area, Segment_id, PRODES_class),
    names_from = band,
    values_from = all_of(texture_features),
    names_glue = "{.value}_B{band}")

#Verification of the transformed datasets

# Check dimensions
dim(sentinel_train_wide)
dim(sentinel_test_wide)

# Check for missing values after transformation
sum(is.na(sentinel_train_wide))
sum(is.na(sentinel_test_wide))

# Inspect the new variable names
names(sentinel_train_wide)

#Step 4 — Initial Data Visualisation and Summary


# Generate a general statistical summary
summary(sentinel_train_clean)

# Generate a detailed statistical summary
skim(sentinel_train_clean)

## Calculate descriptive statistics by class and spectral band
descriptive_stats <- sentinel_train_clean %>%
  pivot_longer(
    cols = all_of(texture_features),
    names_to = "Feature",
    values_to = "Value"
  ) %>%
  group_by(PRODES_class, band, Feature) %>%
  summarise(
    N = n(),
    Mean = mean(Value),
    Median = median(Value),
    SD = sd(Value),
    Variance = var(Value),
    Minimum = min(Value),
    Maximum = max(Value),
    IQR = IQR(Value),
    .groups = "drop"
  )

View(descriptive_stats)

dim(descriptive_stats)

# Compare contrast statistics between land cover classes
descriptive_stats %>%
  filter(Feature == "Contrast")

# Calculate the number of unique segments per class
class_distribution <- sentinel_train_wide %>%
  count(PRODES_class)

# Visualise the class distribution
plot_class <- ggplot(class_distribution,
                     aes(x = PRODES_class, y = n, fill = PRODES_class)) +
  geom_col(width = 0.6) +
  geom_text(aes(label = n), vjust = -0.5) +
  scale_fill_manual(
    values = c("Forest" = "forestgreen",
               "Non-forest" = "sandybrown")
  ) +
  labs(
    title = "Land Cover Class Distribution",
    subtitle = "Sentinel-2 Training Dataset",
    x = "Land Cover Class",
    y = "Number of Geographical Segments"
  ) +
  theme_minimal() +
  theme(legend.position = "none") +
  expand_limits(y = 1000)

plot_class


# Visualise contrast distribution for Band 4
plot_contrast <- sentinel_train_clean %>%
  filter(band == "4") %>%
  ggplot(aes(x = Contrast, fill = PRODES_class)) +
  geom_histogram( bins = 30,alpha = 0.5,position = "identity") +
  scale_fill_manual(values = c("Forest" = "forestgreen",
               "Non-forest" = "sandybrown")) +
  labs(title = "Distribution of Contrast in Band 4",
    subtitle = "Comparison of Forest and Non-Forest Areas",x = "Contrast",y = "Frequency",
    fill = "Land Cover Class") +
  theme_minimal()
plot_contrast

#saving the results

dir.create("outputs/figures", recursive = TRUE, showWarnings = FALSE)
dir.create("outputs/tables", recursive = TRUE, showWarnings = FALSE)

#Save the descriptive statistics:

# Export descriptive statistics
write.csv(descriptive_stats,"outputs/tables/descriptive_statistics.csv",row.names = FALSE)

#saving the figures

# Save the class distribution figure
ggsave("outputs/figures/class_distribution.png",plot = plot_class,width = 8,height = 5,dpi = 300)

# Save the contrast histogram
ggsave("outputs/figures/contrast_distribution_band4.png",plot = plot_contrast, width = 8,height = 5,dpi = 300)

#Step 5 — Data Visualisation with ggplot2

# Define colours for land cover classes
class_colours <- c("Forest" = "forestgreen","Non-forest" = "sandybrown")

# Select texture features for visualisation
selected_features <- c("ASM", "Contrast", "IDM", "Entropy")

# Transform selected features into long format
texture_long <- sentinel_train_clean %>% pivot_longer(cols = all_of(selected_features),names_to = "Feature",
    values_to = "Value")

ls()
dim(sentinel_train_clean)

# Compare texture features across bands and classes
plot_texture <- ggplot(
  texture_long,
  aes(x = band, y = Value, fill = PRODES_class)) +
  geom_boxplot(alpha = 0.8, outlier.size = 0.5) +
  facet_wrap(~ Feature, scales = "free_y", ncol = 2) +
  scale_fill_manual(values = class_colours) +
  labs(title = "Texture Characteristics by Land Cover Class",
    subtitle = "Comparison across Sentinel-2 spectral bands",
    x = "Spectral Band",
    y = "Texture Value",
    fill = "Land Cover Class") +
  theme_bw() + theme(legend.position = "bottom")
 
plot_texture


# Compare entropy distributions across spectral bands
plot_entropy <- ggplot(sentinel_train_clean,aes(x = Entropy, fill = PRODES_class)) +
  geom_density(alpha = 0.4) +
  facet_wrap(~ band, scales = "free_x", ncol = 3) +
  scale_fill_manual(values = class_colours) +
  labs(
    title = "Distribution of Texture Entropy",
    subtitle = "Forest and non-forest comparison across bands",
    x = "Texture Entropy",
    y = "Density",
    fill = "Land Cover Class") +
  theme_bw() +
  theme(legend.position = "bottom")

plot_entropy

# Explore the relationship between contrast and entropy
plot_relationship <- ggplot(
  sentinel_train_clean,
  aes(x = Contrast,
      y = Entropy,
      colour = PRODES_class)) +
  geom_point(alpha = 0.35, size = 0.8) +
  facet_wrap(~ band, scales = "free", ncol = 3) +
  scale_colour_manual(values = class_colours) +
  labs(
    title = "Relationship Between Contrast and Entropy",
    subtitle = "Comparison across Sentinel-2 spectral bands",
    x = "Contrast",
    y = "Texture Entropy",
    colour = "Land Cover Class") +
  theme_bw() +
  theme(legend.position = "bottom")

plot_relationship


#Combine multiple visualisations

# Install patchwork once in the console
install.packages("patchwork")
library(patchwork)

# Combine visualisations
combined_plot <- (plot_entropy / plot_relationship) +
  plot_annotation(
    title = "Texture-Based Land Cover Discrimination",
    subtitle = "Exploratory analysis of Sentinel-2 imagery",
    tag_levels = "A")

combined_plot

# Save texture comparison boxplots
ggsave("outputs/figures/texture_comparison.png",plot = plot_texture,width = 12,height = 8,dpi = 300)

# Save entropy density plots
ggsave("outputs/figures/entropy_distribution.png",plot = plot_entropy,width = 12,height = 7,dpi = 300)

# Save relationship scatterplots
ggsave("outputs/figures/contrast_entropy_relationship.png", plot = plot_relationship,width = 12,
  height = 7,dpi = 300)

# Save combined visualisation
ggsave("outputs/figures/combined_texture_analysis.png",plot = combined_plot,width = 12,height = 14,
  dpi = 300)


#Step 6 — Advanced Visualisation and Data Storytelling

install.packages("plotly")
# Load the required package
library(plotly)

# Interactive comparison of texture features
interactive_texture <- ggplotly(plot_texture,tooltip = c("x", "y", "fill"),height = 650)

interactive_texture

# Interactive relationship between contrast and entropy
interactive_relationship <- ggplotly(plot_relationship,tooltip = c("x", "y", "colour"),height = 650)

interactive_relationship

# Interactive entropy density distributions
interactive_entropy <- ggplotly(plot_entropy,tooltip = c("x", "y", "fill"),height = 600)

interactive_entropy

#Create a detailed interactive scatterplot
# Select Band 4 observations
band4_data <- sentinel_train_clean %>%filter(band == "4")

# Create a detailed interactive scatterplot
interactive_band4 <- plot_ly(
  data = band4_data,
  x = ~Contrast,
  y = ~Entropy,
  color = ~PRODES_class,
  colors = class_colours,
  type = "scatter",
  mode = "markers",
  text = ~paste(
    "Segment ID:", Segment_id,
    "<br>Study Area:", Study_Area,
    "<br>Land Cover:", PRODES_class,
    "<br>Contrast:", round(Contrast, 4),
    "<br>Entropy:", round(Entropy, 6)),
  hoverinfo = "text",
  marker = list(size = 6, opacity = 0.5)) %>%
  layout(title = "Texture-Based Land Cover Discrimination - Band 4",
    xaxis = list(title = "Contrast"),
    yaxis = list(title = "Texture Entropy"))

interactive_band4

#Saving the interactive visualisations

# Create a folder for interactive visualisations
dir.create("outputs/interactive",recursive = TRUE,showWarnings = FALSE)

# Save interactive texture comparison
htmlwidgets::saveWidget(interactive_texture,"outputs/interactive/texture_comparison.html",
  selfcontained = TRUE)

# Save interactive scatterplots
htmlwidgets::saveWidget(interactive_relationship,"outputs/interactive/contrast_entropy.html",
  selfcontained = TRUE)

# Save interactive entropy distributions
htmlwidgets::saveWidget(interactive_entropy,"outputs/interactive/entropy_distribution.html",
  selfcontained = TRUE)

# Save detailed interactive Band 4 scatterplot
htmlwidgets::saveWidget(interactive_band4,"outputs/interactive/band4_classification.html",
  selfcontained = TRUE)


# Step 7 - Exploratory Data Analysis
# Select numerical texture features for Band 4
correlation_data <- sentinel_train_clean %>%filter(band == "4") %>%
  select(all_of(texture_features))

# Calculate Spearman correlation matrix
correlation_matrix <- cor(correlation_data,method = "spearman")

# Display the correlation matrix
round(correlation_matrix, 2)


# Transform the correlation matrix for ggplot2
correlation_long <- as.data.frame(as.table(correlation_matrix))

# Create a correlation heatmap
plot_correlation <- ggplot(correlation_long,
  aes(x = Var1, y = Var2, fill = Freq)) +
  geom_tile(colour = "white") +
  geom_text(aes(label = round(Freq, 2)),
    size = 2.5) +
  scale_fill_gradient2(
    low = "blue",
    mid = "white",
    high = "red",
    midpoint = 0,
    limits = c(-1, 1)) +labs(title = "Spearman Correlation Between Texture Features",
    subtitle = "Sentinel-2 Band 4",x = NULL,y = NULL,
    fill = "Correlation") +
  coord_equal() +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

plot_correlation

#Statistical hypothesis testing
# Transform all texture features into long format
statistical_data <- sentinel_train_clean %>%
  pivot_longer(cols = all_of(texture_features),
    names_to = "Feature",
    values_to = "Value")

# Perform Wilcoxon rank-sum tests
test_results <- statistical_data %>%
  group_by(band, Feature) %>%
  group_modify(~ {forest <- .x$Value[.x$PRODES_class == "Forest"]
    non_forest <- .x$Value[.x$PRODES_class == "Non-forest"]
    test <- wilcox.test(forest,non_forest,exact = FALSE)
    
tibble(Forest_median = median(forest),
      Non_forest_median = median(non_forest),
      W_statistic = unname(test$statistic),
      P_value = test$p.value,
      Effect_size = 2 * unname(test$statistic) /
        (length(forest) * length(non_forest)) - 1)}) %>%ungroup() %>%
  mutate( Adjusted_P_value = p.adjust(P_value, method = "holm"),
    Significance = ifelse(
      Adjusted_P_value < 0.05,
      "Significant",
      "Not significant"))

View(test_results)


# Display statistically significant results
test_results %>%
  filter(Adjusted_P_value < 0.05) %>%
  arrange(Adjusted_P_value)

# Rank features according to absolute effect size
feature_ranking <- test_results %>%
  mutate(Absolute_effect = abs(Effect_size)) %>%
  arrange(desc(Absolute_effect))

# Display the ten strongest feature-band combinations
head(feature_ranking, 10)

#Visualise feature discrimination

# Visualise effect sizes across texture features and bands
plot_effect_size <- ggplot(
  feature_ranking,
  aes(x = band,y = Feature,fill = Absolute_effect)) +
  geom_tile(colour = "white") +geom_text(aes(label = round(Absolute_effect, 2)),
size = 3) +
  scale_fill_gradient(
    low = "white",
    high = "darkgreen",
    limits = c(0, 1)) +
  labs(title = "Discriminatory Strength of Texture Features",
    subtitle = "Absolute rank-biserial correlation",
    x = "Spectral Band",
    y = "Texture Feature",
    fill = "Effect Size") +
  theme_minimal()

plot_effect_size

#Prepare the PCA dataset
# Select numerical texture predictors
pca_data <- sentinel_train_wide %>%
  select(-Study_Area, -Segment_id, -PRODES_class)

# Check the dimensions
dim(pca_data)

# Remove constant variables if any
pca_data <- pca_data %>%
  select(where(~ sd(.x) > 0))

# Perform standardised Principal Component Analysis
pca_model <- prcomp(pca_data,center = TRUE,scale. = TRUE)

# Display PCA results
summary(pca_model)

# Calculate percentage of variance explained
explained_variance <- 100 *
  pca_model$sdev^2 / sum(pca_model$sdev^2)

# Display the first five components
head(explained_variance, 5)

#Visualise the first two principal components

# Extract PCA scores
pca_scores <- as_tibble(pca_model$x[, 1:2]) %>%
  bind_cols(sentinel_train_wide %>%select(PRODES_class))

# Create PCA scatterplot
plot_pca <- ggplot(
  pca_scores,
  aes(x = PC1, y = PC2, colour = PRODES_class)) +
  geom_point(alpha = 0.5, size = 1.5) +
  scale_colour_manual(values = class_colours) +
  labs(title = "Principal Component Analysis of Texture Features",
    subtitle = "Forest and non-forest land cover",
    x = paste0("PC1 (", round(explained_variance[1], 1), "%)"),
    y = paste0("PC2 (", round(explained_variance[2], 1), "%)"),
    colour = "Land Cover Class") +
  theme_bw()

plot_pca

#Save the results

#Export statistical tables

# Save hypothesis testing results
write.csv(test_results,"outputs/tables/hypothesis_testing_results.csv",
  row.names = FALSE)

# Save feature ranking
write.csv(feature_ranking,"outputs/tables/texture_feature_ranking.csv",row.names = FALSE)

#Export firgure

# Save correlation heatmap
ggsave("outputs/figures/correlation_matrix.png",plot = plot_correlation,
  width = 11,
  height = 10,
  dpi = 300)

# Save effect size heatmap
ggsave("outputs/figures/effect_size_heatmap.png", plot = plot_effect_size, width = 9,
  height = 8, dpi = 300)

# Save PCA scatterplot
ggsave("outputs/figures/pca_analysis.png",plot = plot_pca, width = 9,
  height = 7,dpi = 300)

head(feature_ranking, 10)

feature_ranking %>%
  select(band,Feature,Absolute_effect,Adjusted_P_value,
    Significance) %>%
  head(10)

#Statistical and Predictive Modelling

install.packages(c("glmnet", "ranger", "yardstick"))

#Step 8 - Statistical and Predictive Modelling

# Load required packages
library(glmnet)
library(ranger)
library(yardstick)

# Set a random seed for reproducibility
set.seed(123)

#Prepare the machine learning datasets

# Identify the predictor variables
predictors <- setdiff(
  names(sentinel_train_wide),
  c("Study_Area", "Segment_id", "PRODES_class"))

# Check the number of predictors
length(predictors)

# Prepare training data
train_model <- sentinel_train_wide %>%
  select(Study_Area, PRODES_class, all_of(predictors))

# Prepare testing data
test_model <- sentinel_test_wide %>%
  select(Study_Area, PRODES_class, all_of(predictors))

# Standardise the target variable
train_model$PRODES_class <- factor(
  train_model$PRODES_class,
  levels = c("Non-forest", "Forest"))

test_model$PRODES_class <- factor(
  test_model$PRODES_class,
  levels = c("Non-forest", "Forest"))

# Verify dimensions
dim(train_model)
dim(test_model)

#Create a function to train both models

# Function to train Logistic Regression and Random Forest
fit_models <- function(training_data) {
  
  # Prepare numerical predictors
  x_train <- as.matrix(training_data[, predictors])
  
  # Encode the positive class as 1
  y_train <- as.integer(training_data$PRODES_class == "Non-forest")
  
  # Train regularised Logistic Regression
  logistic_model <- glmnet(x = x_train,y = y_train,family = "binomial",alpha = 0,
    lambda = 0.01,standardize = TRUE)
  
  # Train Random Forest
  random_forest_model <- ranger(x = as.data.frame(training_data[, predictors]),
  y = training_data$PRODES_class,num.trees = 300,mtry = 8,
  probability = TRUE,seed = 123)
  
  # Return both models
  return(list(logistic = logistic_model,random_forest = random_forest_model))}

# Function to generate predictions from both models
predict_models <- function(models, new_data) {
  
  # Prepare prediction data
  x_new <- as.matrix(new_data[, predictors])
  
  # Logistic Regression probabilities
  logistic_probability <- as.numeric(
    predict(models$logistic, newx = x_new,type = "response"))
  
  # Random Forest probabilities
  rf_probability <- predict(
    models$random_forest,
    data = as.data.frame(new_data[, predictors]))$predictions[, "Non-forest"]
  
  # Combine prediction results
  bind_rows(tibble(Model = "Logistic Regression",
      Actual = new_data$PRODES_class,
      Probability = logistic_probability),
    tibble( Model = "Random Forest",
      Actual = new_data$PRODES_class,
      Probability = rf_probability))}

#Perform geographical cross-validation
# Identify the nine study areas
study_areas <- unique(as.character(train_model$Study_Area))

# Create an empty list for validation results
validation_results <- list()

# Perform leave-one-study-area-out cross-validation
for (area in study_areas) {
  
# Select eight areas for model training
training_fold <- train_model %>%
filter(Study_Area != area)
  
# Select the remaining area for validation
validation_fold <- train_model %>%
    filter(Study_Area == area)
  
  # Train both models
  models <- fit_models(training_fold)
  
  # Generate validation predictions
  predictions <- predict_models(models, validation_fold)
  
  # Record the validation study area
  predictions$Study_Area <- area
  
  # Store the results
  validation_results[[area]] <- predictions
  
  print(paste("Completed validation for Study Area", area))}

# Combine all validation results
cv_results <- bind_rows(validation_results)

# Examine the results
head(cv_results)
dim(cv_results)

# Convert probabilities into predicted classes
cv_results <- cv_results %>%
  mutate(Predicted = factor(ifelse(Probability >= 0.5,
        "Non-forest",
        "Forest"),levels = c("Non-forest", "Forest")))


# Calculate cross-validation performance
cv_performance <- cv_results %>%
  group_by(Model) %>%
  summarise(Accuracy = accuracy_vec(Actual, Predicted),
    Balanced_Accuracy = bal_accuracy_vec(Actual, Predicted),
    Precision = precision_vec(Actual, Predicted,event_level = "first"),
    Recall = recall_vec(Actual, Predicted,event_level = "first"),
    F1_Score = f_meas_vec(Actual, Predicted,event_level = "first"),
    ROC_AUC = roc_auc_vec(Actual, Probability,event_level = "first"),
    PR_AUC = pr_auc_vec(Actual, Probability,event_level = "first"),
    .groups = "drop")

# Display model performance
View(cv_performance)

print(cv_performance, width = Inf)

#Visualise the model performance

# Transform performance metrics into long format
cv_performance_long <- cv_performance %>%
  pivot_longer(cols = -Model,names_to = "Metric",values_to = "Score")

# Compare model performance
plot_cv_performance <- ggplot(
  cv_performance_long,
  aes(x = Metric, y = Score, fill = Model)) +
  geom_col(position = "dodge", width = 0.7) +
  scale_fill_manual(
    values = c("Logistic Regression" = "steelblue",
      "Random Forest" = "forestgreen")) +
  labs(title = "Cross-Validation Performance of Classification Models",
    subtitle = "Leave-one-study-area-out validation",
    x = "Performance Metric",
    y = "Score",
    fill = "Model") +
  coord_flip() +
  theme_bw() +
  theme(legend.position = "bottom")

plot_cv_performance

#Save the cross-validation results

# Export model performance results
write.csv(cv_performance,
  "outputs/tables/cross_validation_performance.csv",
  row.names = FALSE)

# Save the performance comparison figure
ggsave("outputs/figures/cross_validation_performance.png",
  plot = plot_cv_performance,
  width = 10,
  height = 7,
  dpi = 300)

print(cv_performance, width = Inf)

# Train final models using the complete training dataset
final_models <- fit_models(train_model)

# Display the trained models
final_models$logistic
final_models$random_forest

#Predict land cover classes on the independent testing dataset

# Generate predictions on the independent testing dataset
test_predictions <- predict_models(final_models,test_model)

# Convert probabilities into land cover classes
test_predictions <- test_predictions %>%
mutate(Predicted = factor( ifelse(
        Probability >= 0.5,
        "Non-forest",
        "Forest"),
      levels = c("Non-forest", "Forest")))

# Inspect the predictions
head(test_predictions)

# Check the dimensions
dim(test_predictions)

#Calculate final model performance

# Evaluate the models on independent testing data
test_performance <- test_predictions %>%
  group_by(Model) %>%
  summarise(Accuracy = accuracy_vec(Actual, Predicted),
    Balanced_Accuracy = bal_accuracy_vec(Actual, Predicted),
    Precision = precision_vec(
      Actual, Predicted,
      event_level = "first"),
    Recall = recall_vec(Actual, Predicted,
      event_level = "first"),
    F1_Score = f_meas_vec(
      Actual, Predicted,
      event_level = "first"),
    ROC_AUC = roc_auc_vec(
      Actual, Probability,
      event_level = "first"),
    PR_AUC = pr_auc_vec(
      Actual, Probability,
      event_level = "first"),
    .groups = "drop")

# Display final model performance
print(test_performance, width = Inf)

View(test_performance)

#Compare cross-validation and independent testing performance

# Combine validation and testing results
model_comparison <- bind_rows(
  cv_performance %>%
    mutate(Dataset = "Cross-validation"),
  
  test_performance %>%
    mutate(Dataset = "Independent testing"))

# Display comparison
View(model_comparison)

#Export final evaluation results

# Save independent testing performance
write.csv(test_performance,
  "outputs/tables/test_performance.csv",
  row.names = FALSE)

# Save complete model comparison
write.csv(model_comparison,
  "outputs/tables/model_comparison.csv",
  row.names = FALSE)

print(test_performance, width = Inf)

# Calculate confusion matrix counts
confusion_data <- test_predictions %>%
  count(Model, Actual, Predicted, .drop = FALSE)

# Display confusion matrix results
View(confusion_data)

# Calculate row percentages
confusion_data <- confusion_data %>%
  group_by(Model, Actual) %>%
  mutate(Percentage = 100 * n / sum(n)) %>%
  ungroup()

# Create confusion matrix heatmaps
plot_confusion <- ggplot(confusion_data,
  aes(x = Predicted, y = Actual, fill = Percentage)) +
  geom_tile(colour = "white") +
  geom_text(
    aes(label = paste0(
        n, "\n", round(Percentage, 1), "%"),
      colour = Percentage > 60),size = 4) +
  scale_colour_manual(
    values = c("TRUE" = "white", "FALSE" = "black"),
    guide = "none"
  ) +
  scale_fill_gradient(
    low = "white",
    high = "steelblue4",
    limits = c(0, 100)
  ) +
  facet_wrap(~ Model) +
  labs(
    title = "Confusion Matrices of Classification Models",
    subtitle = "Independent Sentinel-2 testing dataset",
    x = "Predicted Class",
    y = "Actual Class",
    fill = "Percentage"
  ) +
  coord_equal() +
  theme_bw()

plot_confusion

# Calculate ROC curves for both models
roc_data <- test_predictions %>%
  group_by(Model) %>%
  roc_curve(Actual,Probability,event_level = "first")

# Visualise ROC curves
plot_roc <- ggplot(
  roc_data,
  aes(x = 1 - specificity,y = sensitivity,colour = Model)
) + geom_line(linewidth = 1.2) +
  geom_abline(
    slope = 1,
    intercept = 0,
    linetype = "dashed",
    colour = "grey50"
  ) +
  scale_colour_manual(
    values = c(
      "Logistic Regression" = "steelblue",
      "Random Forest" = "forestgreen"
    )
  ) +
  labs(
    title = "Receiver Operating Characteristic Curves",
    subtitle = "Independent testing: Logistic Regression vs Random Forest",
    x = "False Positive Rate",
    y = "True Positive Rate",
    colour = "Model"
  ) +
  coord_equal() +
  theme_bw() +
  theme(legend.position = "bottom")

plot_roc

# Calculate precision-recall curves
pr_data <- test_predictions %>%
  group_by(Model) %>%
  pr_curve(
    Actual,
    Probability,
    event_level = "first")

# Calculate positive-class prevalence
baseline_precision <- mean(test_model$PRODES_class == "Non-forest")

# Visualise precision-recall curves
plot_pr <- ggplot(pr_data,aes(x = recall, y = precision, colour = Model)) +
  geom_line(linewidth = 1.2) +
  geom_hline(yintercept = baseline_precision,linetype = "dashed",colour = "grey50") +
  scale_colour_manual(values = c("Logistic Regression" = "steelblue","Random Forest" = "forestgreen"
    )
  ) +
  labs(
    title = "Precision-Recall Curves",
    subtitle = "Non-forest classification performance",
    x = "Recall",
    y = "Precision",
    colour = "Model"
  ) +
  coord_equal() +
  theme_bw() +
  theme(legend.position = "bottom")

plot_pr

# Train Random Forest with permutation importance
rf_importance_model <- ranger(
  x = as.data.frame(train_model[, predictors]),
  y = train_model$PRODES_class,
  num.trees = 300,
  mtry = 8,
  probability = TRUE,
  importance = "permutation",
  seed = 123)

# Extract permutation importance values
feature_importance <- tibble(
  Feature = names(rf_importance_model$variable.importance
  ),
  Importance = as.numeric(rf_importance_model$variable.importance)) %>%
  arrange(desc(Importance))

# Display the ten most important predictors
head(feature_importance, 10)

# Create feature importance plot
plot_importance <- feature_importance %>%
  slice_max(Importance, n = 15, with_ties = FALSE) %>%
  ggplot(
    aes(x = reorder(Feature, Importance),y = Importance)) +
  geom_col(fill = "forestgreen") +
  coord_flip() +
  labs(title = "Random Forest Feature Importance",
    subtitle = "Top 15 Sentinel-2 texture predictors",
    x = "Texture Feature and Spectral Band",
    y = "Permutation Importance") +
  theme_bw()

plot_importance

#Save the final results
# Save confusion matrix results
write.csv(confusion_data,"outputs/tables/confusion_matrices.csv",row.names = FALSE)

# Save feature importance results
write.csv(feature_importance,"outputs/tables/random_forest_feature_importance.csv",
  row.names = FALSE)

# Save confusion matrices
ggsave("outputs/figures/confusion_matrices.png",plot = plot_confusion,width = 12,
  height = 6,dpi = 300)

# Save ROC curves
ggsave("outputs/figures/roc_curves.png",plot = plot_roc,width = 8,
  height = 7,dpi = 300)

# Save precision-recall curves
ggsave("outputs/figures/precision_recall_curves.png",plot = plot_pr,width = 8,
  height = 7,dpi = 300)

# Save feature importance plot
ggsave("outputs/figures/feature_importance.png",plot = plot_importance,width = 10,height = 8,dpi = 300)

head(feature_importance, 10)

setwd("C:/Users/USER/OneDrive - WASCAL/Desktop/R PROJECT ANALYSIS")
getwd()
list.files()
head(feature_importance, 10)

print(cv_performance, width = Inf)

print(test_performance, width = Inf)

save.image("project_workspace.RData")

# Step 9 - Automation and Code Quality

# Function to evaluate classification models
evaluate_models <- function(prediction_data) {prediction_data %>%
    group_by(Model) %>% summarise(Accuracy = accuracy_vec(Actual, Predicted),
      Balanced_Accuracy = bal_accuracy_vec(
        Actual, Predicted),
      Precision = precision_vec(
        Actual, Predicted,
        event_level = "first"
      ),Recall = recall_vec(Actual, Predicted,event_level = "first"),
       F1_Score = f_meas_vec(Actual, Predicted,event_level = "first"),
      
      ROC_AUC = roc_auc_vec(Actual, Probability,event_level = "first"),
      
      PR_AUC = pr_auc_vec(Actual, Probability,event_level = "first"),.groups = "drop")}


# Automated cross-validation evaluation
cv_performance_auto <- evaluate_models(cv_results)

# Automated independent testing evaluation
test_performance_auto <- evaluate_models(test_predictions)

# Display automated results
print(cv_performance_auto, width = Inf)

print(test_performance_auto, width = Inf)

# Compare original and automated results
all.equal(cv_performance, cv_performance_auto)

all.equal(test_performance, test_performance_auto)

# Function to export scientific figures
save_figure <- function(plot_object,filename,width = 10,height = 7) {
ggsave(filename = file.path("outputs/figures", filename),
    plot = plot_object,
    width = width,
    height = height,
    dpi = 300)}

# Export scientific figures automatically

save_figure(
  plot_roc, "roc_curves.png", 8, 7)

save_figure(
  plot_pr, "precision_recall_curves.png", 8, 7)

save_figure(plot_importance, "feature_importance.png", 10, 8)

save_figure(plot_confusion, "confusion_matrices.png", 12, 6)

# Automated data quality verification

stopifnot(nrow(sentinel_train_wide) == 1799,
  nrow(sentinel_test_wide) == 55602,
  length(predictors) == 65,
  sum(is.na(sentinel_train_wide)) == 0,
  sum(is.na(sentinel_test_wide)) == 0)

message("All data quality checks passed.")

# Check for overlapping geographical segments

overlapping_segments <- inner_join(
  sentinel_train_wide %>%
    select(Study_Area, Segment_id),
  
  sentinel_test_wide %>%
    select(Study_Area, Segment_id),
  
  by = c("Study_Area", "Segment_id"))

# Count overlapping segments
nrow(overlapping_segments)

# Automatically verify independence of segment identifiers
stopifnot(nrow(overlapping_segments) == 0)

message("No overlapping training and testing segment IDs.")

# Create a directory for trained models
dir.create("outputs/models",recursive = TRUE,showWarnings = FALSE)

# Save Logistic Regression model
saveRDS(final_models$logistic,"outputs/models/logistic_regression.rds")

# Save Random Forest model
saveRDS(final_models$random_forest,"outputs/models/random_forest.rds")

# Save Random Forest feature importance model
saveRDS(rf_importance_model,"outputs/models/random_forest_importance.rds")

# Save predictor names and their order
saveRDS(predictors,"outputs/models/predictors.rds")

list.files("outputs/models")

logistic_model_saved <- readRDS("outputs/models/logistic_regression.rds")

save.image("project_workspace.RData")

#Step 10 — Reproducibility and Version Control

# Record R session information
sessionInfo()

# Export session information
writeLines(capture.output(sessionInfo()),"outputs/session_information.txt")
# Record installed package versions
package_versions <- data.frame(
  Package = required_packages,
  Version = sapply(required_packages,function(x) as.character(packageVersion(x))))

# Display required packages
print(package_versions)
save_table(package_versions, "package_versions.csv")



git --version
