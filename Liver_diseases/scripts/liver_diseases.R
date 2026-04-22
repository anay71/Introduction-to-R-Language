# Install required packages 

install.packages("keras")        
install.packages("tensorflow")   
install.packages("dplyr")        
install.packages("caret")       
install.packages("ROSE")         

# Load libraries after installation

library(keras)
library(tensorflow)
library(dplyr)
library(caret)
library(ROSE)

# Data handling
library(readr)   
library(tidyr)     
library(stats) 
library(ggplot2) 



# Cell 02...............


# Print package versions

cat("caret version:", as.character(packageVersion("caret")), "\n")
cat("keras version:", as.character(packageVersion("keras")), "\n")
cat("tensorflow version:", as.character(packageVersion("tensorflow")), "\n")













#Cell 03 


# Load Dataset 

library(dplyr)


file_path <- "data/dataset.csv"

# Read the dataset
data <- read_csv(file_path)

# Display first few rows
head(data)







#Cell 04 


# Get (rows and columns)
dim(df)










#Cell 05 [ Count Missing Values in Each Column ]

library(dplyr)

# Count NA values column-wise
colSums(is.na(df))











library(dplyr)

# 1) Drop unnecessary columns safely
df <- df %>%
  select(-any_of(c("id", "rownames")))

# 2) Fill Numerical Columns
# We use coalesce() here; it's cleaner than ifelse for replacing NAs
df <- df %>%
  mutate(
    chol     = coalesce(chol, mean(chol, na.rm = TRUE)),
    alk.phos = coalesce(alk.phos, mean(alk.phos, na.rm = TRUE)),
    platelet = coalesce(platelet, mean(platelet, na.rm = TRUE))
  )

# 3) Fill Categorical Columns with MODE
get_mode <- function(x) {
  ux <- na.omit(unique(x))
  ux[which.max(tabulate(match(x, ux)))]
}

# Using if_else (dplyr version) to preserve Factor levels
df <- df %>%
  mutate(
    ascites = if_else(is.na(ascites), get_mode(ascites), ascites),
    hepato  = if_else(is.na(hepato),  get_mode(hepato),  hepato),
    spiders = if_else(is.na(spiders), get_mode(spiders), spiders)
  )






#Cell 8 


library(dplyr)
# 4) Count remaining NA values in each column
colSums(is.na(df))





# Cell 9

library(dplyr)

# Display structure of the dataframe 
str(df)

# Also display a summary of dimensions
cat("\nRows:", nrow(df), "\n")
cat("Columns:", ncol(df), "\n")











# Cell 10 
# Count total number of duplicate rows
cat("Number of duplicate rows:", sum(duplicated(df)), "\n")
#Display all unique values in the 'status' column
cat("Unique values in 'status':\n")
print(unique(df$status))























# Plot Class Distribution of Target Variable

library(ggplot2)

# Plot count of each class in 'status' column
ggplot(df, aes(x = factor(status))) +
  geom_bar(fill = "steelblue", color = "black") +
  labs(
    title  = "Number of samples of Liver Disease",
    x      = "Status",
    y      = "Count"
  ) +
  theme_minimal()












# Cell 11 
# Feature Engineering: Bilirubin Label

create_bilirubin_label <- function(bili_level) {
  if (bili_level <= 1.2) {
    return("Normal")
  } else if (bili_level > 1.2 & bili_level <= 2.0) {
    return("Elevated")
  } else {
    return("High (Jaundice Risk)")
  }
}
df <- df %>%
  mutate(bili_label = sapply(bili, create_bilirubin_label))
print(head(df))










# Display the full dataframe
print(df)






# Cell 12: Select columns that are of character
categorical_cols <- df %>%
  select(where(is.character)) %>%
  colnames()

# Check and display results
if (length(categorical_cols) == 0) {
  cat("All features are already numeric.\n")
} else {
  cat("Features to encode:", paste(categorical_cols, collapse = ", "), "\n")
}
# Display first few rows
print(head(df))







# Cell 13

#OneHot Encoding
# Cell 13.1: 
library(dplyr)
# Columns to be One-Hot Encoded
one_hot_encode_cols <- c('sex', 'bili_label')

# One-hot encode
df <- df %>%
  mutate(across(all_of(one_hot_encode_cols), as.factor))
dummies <- model.matrix(~ sex + bili_label - 1, data = df) %>%
  as.data.frame() %>%
  select(-1)  
df <- df %>%
  select(-all_of(one_hot_encode_cols)) %>%
  bind_cols(dummies)
# Display first few rows
print(head(df))






# 13.2: Check Remaining Categorical Columns
library(dplyr)

categorical_cols <- df %>%
  select(where(~ is.character(.) | is.factor(.))) %>%
  colnames()

if (length(categorical_cols) == 0) {
  cat("All features are already numeric.\n")
} else {
  cat("Features to encode:", paste(categorical_cols, collapse = ", "), "\n")
}
print(head(df))






# 13.3: Dataset Structure Info
str(df)
cat("\nRows:", nrow(df), "\n")
cat("Columns:", ncol(df), "\n")






# 13.4: Check All Numeric Columns
library(dplyr)

# Select only numeric columns
numeric_cols <- df %>%
  select(where(is.numeric)) %>%
  colnames()

cat("Numeric Columns:\n")
print(numeric_cols)






#  13.5) Check All Non-Numeric Columns
library(dplyr)

# Select only character
non_numeric_cols <- df %>%
  select(where(~ is.character(.) | is.factor(.))) %>%
  colnames()

cat("Non-Numeric Columns:\n")
print(non_numeric_cols)







# 13.6) Quick Dataset Overview
# First 5 rows
cat("--- Head ---\n")
print(head(df, 5))

# Last 5 rows
cat("\n--- Tail ---\n")
print(tail(df, 5))

# All column names
cat("\n--- Column Names ---\n")
print(colnames(df))

# Dataset dimensions
cat("\n--- Shape ---\n")
cat("Rows:", nrow(df), " | Columns:", ncol(df), "\n")







#13.7
#Feature Scaling: Preview Data
# Display first 6 rows of the dataframe
print(head(df))














#Cell 14 SMOTE Balance
# Separate Target Variable

library(dplyr)
x <- df %>%
  select(-status)                    
y <- as.integer(df$status)           








# 14.2) Handle Imbalanced Data using SMOTE
library(ROSE)
bal_data <- ovun.sample(status ~ ., 
                        data      = data.frame(x, status = y),
                        method    = "over",         
                        N         = 2 * max(table(y)) * length(unique(y)),
                        seed      = 42)$data

# Separate balanced features and target
X_res <- bal_data %>% select(-status)
y_res <- as.integer(bal_data$status)

cat("Balanced class distribution:\n")
print(table(y_res))






#14.3) Plot count of each class after balancing
library(ggplot2)
ggplot(bal_data, aes(x = factor(status), fill = factor(status))) +
  geom_bar(color = "black") +
  labs(
    title = "After Balancing Number of samples Of Liver Diseases Dataset",
    x     = "Class",
    y     = "Count"
  ) +
  theme_minimal() +
  theme(legend.position = "none") 












# 14.5) Class Distribution After Balancing
library(dplyr)

bal_data %>%
  count(status) %>%
  arrange(desc(n))












# 14.6)  Statistical Summary of Balanced Data
summary(bal_data)













#14.7) Dataset Structure Info
str(df)
cat("\nRows:", nrow(df), "\n")
cat("Columns:", ncol(df), "\n")
















# 14.8)  Check Remaining Categorical Columns
library(dplyr)
categorical_cols <- df %>%
  select(where(~ is.character(.) | is.factor(.))) %>%
  colnames()

if (length(categorical_cols) == 0) {
  cat("All features are already numeric.\n")
} else {
  cat("Features to encode:", paste(categorical_cols, collapse = ", "), "\n")
}
print(head(df))








# 14.9)  MinMax Scaling
library(dplyr)

# 1. Define continuous numerical columns
numerical_cols <- c(
  "age", "bili", "chol", "albumin",
  "alk.phos", "ast", "platelet", "protime"
)

# 2. Create a Min-Max scaling function
min_max_scale <- function(x) {
  (x - min(x, na.rm = TRUE)) / (max(x, na.rm = TRUE) - min(x, na.rm = TRUE))
}
X_res_scaled <- X_res

# 4. Apply scaling ONLY to selected numerical columns
X_res_scaled <- X_res_scaled %>%
  mutate(across(all_of(numerical_cols), min_max_scale))

# 5. Recombine scaled features with target variable
bal_data <- X_res_scaled %>%
  mutate(status = y_res)

# Display result
cat("Scaling complete! Here is your balanced and scaled dataset:\n")
print(head(bal_data))










# View Data After Scaling
cat("After MinMax Scaling:\n")
print(head(df))















# 14.10) Class Distribution
table(bal_data$status)













# Separate Features and Target
library(dplyr)

# Separate features (X) and target (y)
X_res <- bal_data %>%
  select(-status)

y_res <- bal_data$status











# Cell 15 Feature Selection
# Gain Ratio Calculation
library(dplyr)
# 1. Entropy Function
entropy <- function(y_res) {
  probs <- prop.table(table(y_res))   
  -sum(probs * log2(probs + 1e-9))    
}
# 2. Information Gain Function
information_gain <- function(X_res, y_res, feature) {
  base_entropy <- entropy(y_res)
  values <- unique(X_res[[feature]])
  
  feature_entropy <- 0
  
  for (val in values) {
    subset_y <- y_res[X_res[[feature]] == val]
    
    weight <- length(subset_y) / nrow(X_res)
    feature_entropy <- feature_entropy + weight * entropy(subset_y)
  }
  
  base_entropy - feature_entropy
}


# 3. Split Information Function
split_information <- function(X_res, feature) {
  
  probs <- prop.table(table(X_res[[feature]]))
  -sum(probs * log2(probs + 1e-9))
}
# 4. Gain Ratio Function
gain_ratio <- function(X_res, y_res, feature) {
  
  ig <- information_gain(X_res, y_res, feature)
  si <- split_information(X_res, feature)
  
  ig / (si + 1e-9)
}

# 5. Compute Gain Ratio for All Features
gain_ratio_list <- sapply(colnames(X_res), function(feature) {
  gain_ratio(X_res, y_res, feature)
})

# 6. Convert to DataFrame and Sort
gain_ratio_results <- data.frame(
  Feature = names(gain_ratio_list),
  Gain_Ratio = gain_ratio_list
) %>%
  arrange(desc(Gain_Ratio))
# 7. Display Results
print(gain_ratio_results)










# 15.1)  Gain Ratio Visualizationfigure
library(ggplot2)
library(dplyr)

# Plot Gain Ratio
ggplot(gain_ratio_results, aes(x = reorder(Feature, Gain_Ratio), y = Gain_Ratio)) +
  geom_bar(stat = "identity", fill = "blue", color = "black") +
  coord_flip() +   # Better readability (like rotated labels in Python)
  labs(
    title = "Gain Ratio for Liver Diseases Dataset",
    x = "Features",
    y = "Gain Ratio"
  ) +
  theme_minimal()










# 15.2)  Mutual Information
library(dplyr)
mutual_info <- function(x, y) {
  joint <- table(x, y)
  joint_prob <- joint / sum(joint)
  
  px <- rowSums(joint_prob)
  py <- colSums(joint_prob)
  
  mi <- 0
  for (i in 1:nrow(joint_prob)) {
    for (j in 1:ncol(joint_prob)) {
      if (joint_prob[i, j] > 0) {
        mi <- mi + joint_prob[i, j] * log2(joint_prob[i, j] / (px[i] * py[j]))
      }
    }
  }
  return(mi)
}

# Compute MI for all features
mi_scores <- sapply(colnames(X_res), function(feature) {
  mutual_info(X_res[[feature]], y_res)
})

# Convert to dataframe
mi_results <- data.frame(
  Feature = names(mi_scores),
  Mutual_Information = mi_scores
) %>%
  arrange(desc(Mutual_Information))

print(mi_results)

# Plot Mutual Information
ggplot(mi_results, aes(x = reorder(Feature, Mutual_Information), y = Mutual_Information)) +
  geom_bar(stat = "identity", fill = "skyblue", color = "black") +
  coord_flip() +
  labs(
    title = "Mutual Information for Liver Diseases Dataset",
    x = "Features",
    y = "Mutual Information"
  ) +
  theme_minimal()




# - RFE Feature Selection
library(caret)
library(dplyr)
X_res <- X_res %>%
  mutate(across(everything(), as.numeric))
y_res <- as.factor(y_res)
control <- rfeControl(
  functions = rfFuncs,
  method = "cv",
  number = 5,
  verbose = FALSE
)

# Apply RFE
rfe_model <- rfe(
  x = X_res,
  y = y_res,
  sizes = 1:10,  
  rfeControl = control
)

#elected Features
cat("Selected Features:\n")
print(predictors(rfe_model))

#eature Importance Ranking (CLEAN)
ranking <- varImp(rfe_model$fit)$importance %>%
  as.data.frame() %>%
  mutate(Feature = rownames(.)) %>%
  arrange(desc(Overall))

cat("\nFeature Importance Ranking:\n")
print(ranking)







# Feature Importance Plot
library(ggplot2)
library(dplyr)
library(randomForest)

# 1. Train Random Forest manually
rf_model <- randomForest(
  x = X_res,
  y = as.factor(y_res),
  ntree = 100
)

# --------------------------------
# 2. Extract Feature Importance
# --------------------------------
importance_df <- as.data.frame(importance(rf_model)) %>%
  mutate(Feature = rownames(.)) %>%
  rename(Overall = MeanDecreaseGini) %>%
  arrange(desc(Overall))

# Check output
print(importance_df)

# 3. Plot

plot_obj <- ggplot(importance_df, aes(x = reorder(Feature, Overall), y = Overall)) +
  geom_bar(stat = "identity", fill = "green", color = "black") +
  coord_flip() +
  labs(
    title = "Feature Importance (Random Forest)",
    x = "Feature",
    y = "Importance"
  ) +
  theme_minimal()

# Display plot
print(plot_obj)












# Count 01 - Select Features and Target


library(dplyr)

# Select only the chosen features from balanced data
X <- bal_data %>%
  select(all_of(selected_features))

# Target variable (already prepared earlier)
y <- y_res



# Train-Test Split (80% Train, 20% Temp)
library(caret)

set.seed(42) 

# Create index for 80% training data
train_index <- createDataPartition(y, p = 0.8, list = FALSE)

# Split data
X_train <- X[train_index, ]
y_train <- y[train_index]

X_temp  <- X[-train_index, ]
y_temp  <- y[-train_index]


# Validation-Test Split (50% - 50% of Temp)
set.seed(42)
val_index <- createDataPartition(y_temp, p = 0.5, list = FALSE)

# Split into validation and test
X_val  <- X_temp[val_index, ]
y_val  <- y_temp[val_index]

X_test <- X_temp[-val_index, ]
y_test <- y_temp[-val_index]


# Print Dataset Sizes
cat("Train size:", nrow(X_train), "\n")
cat("Validation size:", nrow(X_val), "\n")
cat("Test size:", nrow(X_test), "\n")




