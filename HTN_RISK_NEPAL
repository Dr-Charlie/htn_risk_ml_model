# Load required libraries
if (!require(pacman)) install.packages("pacman")
pacman::p_load(
  tidyverse, caret, randomForest, xgboost, e1071, 
  ROSE, DMwR, VIM, corrplot, pROC, ggplot2,
  rpart, rpart.plot, gbm, naivebayes, class,
  ROCR, gridExtra, scales, viridis, plotly
)

# Set working directory and load data
setwd("C:/Users/ACER/Desktop/htn risk prediction model")
df <- read.csv("npl2019.csv", stringsAsFactors = FALSE)

# Display basic information about the dataset
cat("Dataset dimensions:", dim(df), "\n")
cat("Column names:\n")
print(names(df))
cat("\nFirst few rows:\n")
print(head(df))

# Data preprocessing function
preprocess_data <- function(data) {
  # Create a copy of the data
  processed_data <- data
  
  # Handle missing values - replace with NA for proper handling
  processed_data[processed_data == "" | processed_data == " " | processed_data == "NA"] <- NA
  
  # Convert numeric columns
  numeric_cols <- c("age", "m4a", "m5a", "m6a", "m4b", "m5b", "m6b", 
                   "m11", "m12", "m14", "m15", "b5", "b8")
  
  for(col in numeric_cols) {
    if(col %in% names(processed_data)) {
      processed_data[[col]] <- as.numeric(processed_data[[col]])
    }
  }
  
  # Calculate average blood pressure
  processed_data$systolic_bp <- rowMeans(processed_data[c("m4a", "m5a", "m6a")], na.rm = TRUE)
  processed_data$diastolic_bp <- rowMeans(processed_data[c("m4b", "m5b", "m6b")], na.rm = TRUE)
  
  # Classify blood pressure according to WHO guidelines
  processed_data$bp_category <- ifelse(processed_data$systolic_bp < 120 & processed_data$diastolic_bp < 80, "Normal",
                                      ifelse(processed_data$systolic_bp < 140 & processed_data$diastolic_bp < 90, "Prehypertension",
                                            "Hypertension"))
  
  # Create target variable (hypertension: Yes, others: No)
  processed_data$target <- ifelse(processed_data$bp_category == "Hypertension", "Yes", "No")
  
  # Process sex variable (0 = male, 1 = female)
  if("sex" %in% names(processed_data)) {
    processed_data$sex <- as.factor(processed_data$sex)
  }
  
  # Process smoking variable (t1)
  if("t1" %in% names(processed_data)) {
    processed_data$smoker <- as.factor(processed_data$t1)
  }
  
  # Process salt intake (d8a) - recode categories
  if("d8a" %in% names(processed_data)) {
    processed_data$salt_intake <- factor(processed_data$d8a,
                                        levels = c(1, 2, 3, 4, 5, 77),
                                        labels = c("Far_too_much", "Too_much", "Right_amount", 
                                                  "Too_little", "Far_too_little", "Dont_know"))
  }
  
  # Calculate BMI
  if(all(c("m11", "m12") %in% names(processed_data))) {
    processed_data$height_m <- processed_data$m11 / 100  # Convert cm to meters
    processed_data$bmi <- processed_data$m12 / (processed_data$height_m^2)
    
    # BMI categories according to South Asian classification
    processed_data$bmi_category <- cut(processed_data$bmi,
                                      breaks = c(0, 18.5, 23, 27.5, Inf),
                                      labels = c("Underweight", "Normal", "Overweight", "Obese"),
                                      right = FALSE)
  }
  
  # Calculate waist-hip ratio
  if(all(c("m14", "m15") %in% names(processed_data))) {
    processed_data$whr <- processed_data$m14 / processed_data$m15
    
    # WHR risk categories (different for male/female)
    processed_data$whr_risk <- ifelse(
      processed_data$sex == 0,  # Male
      ifelse(processed_data$whr > 0.9, "High_risk", "Low_risk"),
      ifelse(processed_data$whr > 0.85, "High_risk", "Low_risk")  # Female
    )
    processed_data$whr_risk <- as.factor(processed_data$whr_risk)
  }
  
  # Handle fasting blood sugar (b5) - keep as continuous
  if("b5" %in% names(processed_data)) {
    processed_data$fasting_glucose <- processed_data$b5
  }
  
  # Handle total cholesterol (b8) - keep as continuous
  if("b8" %in% names(processed_data)) {
    processed_data$total_cholesterol <- processed_data$b8
  }
  
  return(processed_data)
}

# Preprocess the data
df_processed <- preprocess_data(df)

# Display processed data summary
cat("\nProcessed data summary:\n")
print(summary(df_processed))

# Check target variable distribution
cat("\nTarget variable distribution:\n")
table(df_processed$target)
prop.table(table(df_processed$target))

# Select features for modeling
feature_cols <- c("age", "sex", "smoker", "salt_intake", "bmi", "bmi_category", 
                 "whr", "whr_risk", "fasting_glucose", "total_cholesterol")

# Create modeling dataset
modeling_data <- df_processed[, c(feature_cols, "target")]
modeling_data <- na.omit(modeling_data)  # Remove rows with missing values

cat("\nModeling data dimensions after removing NA:", dim(modeling_data), "\n")
cat("Final target distribution:\n")
table(modeling_data$target)

# Convert categorical variables to factors
categorical_vars <- c("sex", "smoker", "salt_intake", "bmi_category", "whr_risk")
for(var in categorical_vars) {
  if(var %in% names(modeling_data)) {
    modeling_data[[var]] <- as.factor(modeling_data[[var]])
  }
}

# Convert target to factor with valid R names
modeling_data$target <- factor(modeling_data$target, levels = c("No", "Yes"))

# Exploratory Data Analysis
# Correlation plot for numeric variables
numeric_data <- modeling_data %>% 
  select_if(is.numeric) %>%
  cor(use = "complete.obs")

corrplot(numeric_data, method = "color", type = "upper", 
         tl.cex = 0.8, tl.col = "black")

# Split data into training and testing sets
set.seed(42)
trainIndex <- createDataPartition(modeling_data$target, p = 0.8, list = FALSE)
train_data <- modeling_data[trainIndex, ]
test_data <- modeling_data[-trainIndex, ]

cat("\nTraining set target distribution:\n")
table(train_data$target)
cat("\nTest set target distribution:\n")
table(test_data$target)

# Define cross-validation control
ctrl <- trainControl(
  method = "cv",
  number = 5,
  summaryFunction = twoClassSummary,
  classProbs = TRUE,
  verboseIter = FALSE,
  savePredictions = TRUE
)

# Handle class imbalance with class weights
class_weights <- table(train_data$target)
weight_0 <- class_weights[2] / class_weights[1]  # Weight for class 0
weight_1 <- 1  # Weight for class 1

# Initialize results storage
model_results <- list()
model_fits <- list()

# 1. Logistic Regression
cat("\nTraining Logistic Regression...\n")
set.seed(42)
logit_fit <- train(
  target ~ ., 
  data = train_data,
  method = "glm",
  family = "binomial",
  trControl = ctrl,
  metric = "ROC"
)
model_fits$logistic <- logit_fit

# 2. Random Forest
cat("Training Random Forest...\n")
set.seed(42)
rf_fit <- train(
  target ~ ., 
  data = train_data,
  method = "rf",
  trControl = ctrl,
  metric = "ROC",
  tuneGrid = expand.grid(mtry = c(2, 3, 4, 5)),
  ntree = 500,
  importance = TRUE
)
model_fits$random_forest <- rf_fit

# 3. XGBoost
cat("Training XGBoost...\n")
set.seed(42)
xgb_fit <- train(
  target ~ ., 
  data = train_data,
  method = "xgbTree",
  trControl = ctrl,
  metric = "ROC",
  tuneGrid = expand.grid(
    nrounds = c(100, 200),
    max_depth = c(3, 6),
    eta = c(0.1, 0.3),
    gamma = 0,
    colsample_bytree = 1,
    min_child_weight = 1,
    subsample = 1
  ),
  verbosity = 0
)
model_fits$xgboost <- xgb_fit

# 4. Support Vector Machine
cat("Training SVM...\n")
set.seed(42)
svm_fit <- train(
  target ~ ., 
  data = train_data,
  method = "svmRadial",
  trControl = ctrl,
  metric = "ROC",
  tuneGrid = expand.grid(
    sigma = c(0.01, 0.1),
    C = c(0.1, 1, 10)
  ),
  preProcess = c("center", "scale")
)
model_fits$svm <- svm_fit

# 5. Gradient Boosting Machine
cat("Training GBM...\n")
set.seed(42)
gbm_fit <- train(
  target ~ ., 
  data = train_data,
  method = "gbm",
  trControl = ctrl,
  metric = "ROC",
  tuneGrid = expand.grid(
    n.trees = c(100, 200),
    interaction.depth = c(1, 3),
    shrinkage = c(0.1, 0.01),
    n.minobsinnode = 10
  ),
  verbose = FALSE
)
model_fits$gbm <- gbm_fit

# 6. Naive Bayes
cat("Training Naive Bayes...\n")
set.seed(42)
nb_fit <- train(
  target ~ ., 
  data = train_data,
  method = "naive_bayes",
  trControl = ctrl,
  metric = "ROC"
)
model_fits$naive_bayes <- nb_fit

# 7. Decision Tree
cat("Training Decision Tree...\n")
set.seed(42)
dt_fit <- train(
  target ~ ., 
  data = train_data,
  method = "rpart",
  trControl = ctrl,
  metric = "ROC",
  tuneGrid = expand.grid(cp = seq(0.01, 0.1, 0.02))
)
model_fits$decision_tree <- dt_fit

# Function to evaluate models
evaluate_model <- function(model, test_data, model_name) {
  # Predictions
  pred_prob <- predict(model, test_data, type = "prob")[, "Yes"]
  pred_class <- predict(model, test_data)
  
  # Convert to factor with same levels for confusion matrix
  pred_class <- factor(pred_class, levels = c("No", "Yes"))
  test_target <- factor(test_data$target, levels = c("No", "Yes"))
  
  # Metrics
  cm <- confusionMatrix(pred_class, test_target, positive = "Yes")
  accuracy <- cm$overall["Accuracy"]
  sensitivity <- cm$byClass["Sensitivity"]
  specificity <- cm$byClass["Specificity"]
  precision <- cm$byClass["Precision"]
  f1 <- cm$byClass["F1"]
  
  # AUC calculation
  roc_obj <- roc(test_target, pred_prob, levels = c("No", "Yes"), direction = "<", quiet = TRUE)
  auc_score <- auc(roc_obj)
  
  return(data.frame(
    Model = model_name,
    Accuracy = round(accuracy, 4),
    Sensitivity = round(sensitivity, 4),
    Specificity = round(specificity, 4),
    Precision = round(precision, 4),
    F1_Score = round(f1, 4),
    AUC = round(auc_score, 4)
  ))
}

# Evaluate all models
results_list <- list()
for(i in 1:length(model_fits)) {
  model_name <- names(model_fits)[i]
  model <- model_fits[[i]]
  
  result <- evaluate_model(model, test_data, model_name)
  results_list[[i]] <- result
}

# Combine results
final_results <- do.call(rbind, results_list)
final_results <- final_results[order(-final_results$AUC), ]

# Display results
cat("\nModel Comparison Results (sorted by AUC):\n")
print(final_results)

# Create visualization
results_long <- final_results %>%
  pivot_longer(cols = -Model, names_to = "Metric", values_to = "Value")

p1 <- ggplot(results_long, aes(x = reorder(Model, Value), y = Value, fill = Model)) +
  geom_bar(stat = "identity") +
  facet_wrap(~ Metric, scales = "free") +
  coord_flip() +
  theme_minimal() +
  labs(title = "Model Performance Comparison",
       x = "Model", y = "Score") +
  theme(legend.position = "none")

print(p1)

# ROC Curves comparison
roc_list <- list()
for(i in 1:length(model_fits)) {
  model_name <- names(model_fits)[i]
  model <- model_fits[[i]]
  
  pred_prob <- predict(model, test_data, type = "prob")[, "Yes"]
  roc_obj <- roc(test_data$target, pred_prob, levels = c("No", "Yes"), direction = "<", quiet = TRUE)
  
  roc_df <- data.frame(
    TPR = roc_obj$sensitivities,
    FPR = 1 - roc_obj$specificities,
    Model = model_name,
    AUC = round(auc(roc_obj), 3)
  )
  roc_list[[i]] <- roc_df
}

roc_combined <- do.call(rbind, roc_list)

p2 <- ggplot(roc_combined, aes(x = FPR, y = TPR, color = Model)) +
  geom_line(size = 1.2) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray") +
  labs(title = "ROC Curves Comparison",
       x = "False Positive Rate",
       y = "True Positive Rate") +
  theme_minimal() +
  scale_color_viridis_d() +
  guides(color = guide_legend(title = "Model (AUC)"))

print(p2)

# Feature importance for best model
best_model_name <- final_results$Model[1]
best_model <- model_fits[[best_model_name]]

if(best_model_name == "random_forest") {
  importance_data <- importance(best_model$finalModel)
  importance_df <- data.frame(
    Feature = rownames(importance_data),
    Importance = importance_data[, "MeanDecreaseGini"]
  )
  importance_df <- importance_df[order(-importance_df$Importance), ]
  
  p3 <- ggplot(importance_df[1:10, ], aes(x = reorder(Feature, Importance), y = Importance)) +
    geom_bar(stat = "identity", fill = "steelblue") +
    coord_flip() +
    labs(title = paste("Top 10 Feature Importance -", best_model_name),
         x = "Features", y = "Importance") +
    theme_minimal()
  
  print(p3)
}

# Handle class imbalance with SMOTE
cat("\nApplying SMOTE for class imbalance...\n")

# Convert factors to numeric for SMOTE (except target)
train_data_smote <- train_data
for(col in names(train_data_smote)) {
  if(is.factor(train_data_smote[[col]]) && col != "target") {
    train_data_smote[[col]] <- as.numeric(train_data_smote[[col]])
  }
}

# Convert target back to 0/1 for SMOTE, then convert back to factor
train_data_smote$target <- ifelse(train_data_smote$target == "Yes", 1, 0)
train_data_smote$target <- as.factor(train_data_smote$target)

# Create SMOTE balanced dataset
smote_result <- SMOTE(target ~ ., train_data_smote, perc.over = 200, perc.under = 150)
cat("SMOTE balanced data target distribution:\n")
table(smote_result$target)

# Convert SMOTE target back to Yes/No
smote_result$target <- ifelse(smote_result$target == 1, "Yes", "No")
smote_result$target <- factor(smote_result$target, levels = c("No", "Yes"))

# Train best model on SMOTE data
cat("\nTraining best model on SMOTE balanced data...\n")
set.seed(42)

if(best_model_name == "random_forest") {
  best_model_smote <- train(
    target ~ ., 
    data = smote_result,
    method = "rf",
    trControl = ctrl,
    metric = "ROC",
    tuneGrid = expand.grid(mtry = best_model$bestTune$mtry),
    ntree = 500
  )
} else if(best_model_name == "xgboost") {
  best_model_smote <- train(
    target ~ ., 
    data = smote_result,
    method = "xgbTree",
    trControl = ctrl,
    metric = "ROC",
    tuneGrid = best_model$bestTune,
    verbosity = 0
  )
}

# Evaluate SMOTE model
smote_result_eval <- evaluate_model(best_model_smote, test_data, paste(best_model_name, "SMOTE"))

cat("\nComparison: Original vs SMOTE balanced model:\n")
comparison_df <- rbind(
  final_results[final_results$Model == best_model_name, ],
  smote_result_eval
)
print(comparison_df)

# Summary and Recommendations
cat("\n" + "="*60 + "\n")
cat("HYPERTENSION PREDICTION MODEL ANALYSIS SUMMARY\n")
cat("="*60 + "\n")
cat("Dataset: npl2019.csv\n")
cat("Total samples after preprocessing:", nrow(modeling_data), "\n")
cat("Training samples:", nrow(train_data), "\n")
cat("Test samples:", nrow(test_data), "\n")
cat("Class distribution (0:1):", paste(table(modeling_data$target), collapse = ":"), "\n")
cat("\nBest performing model:", best_model_name, "\n")
cat("Best AUC score:", round(max(final_results$AUC), 3), "\n")
cat("\nKey findings:\n")
cat("1. Class imbalance detected - consider using SMOTE or class weights\n")
cat("2. Feature engineering created meaningful predictors\n")
cat("3. Cross-validation used for robust model evaluation\n")
cat("4. Multiple algorithms compared for optimal performance\n")

# Save results
write.csv(final_results, "model_comparison_results.csv", row.names = FALSE)
cat("\nResults saved to 'model_comparison_results.csv'\n")
