# ============================================================
# VSDIS — Vehicle Sensor Data Intelligence System
# Data Cleaning, Feature Engineering & Model Training
# ============================================================

# ── Libraries ───────────────────────────────────────────────
library(readr)
library(dplyr)
library(ggplot2)
library(caret)
library(randomForest)
library(xgboost)
library(DALEX)
library(zoo)

# ── 1. Load Data ─────────────────────────────────────────────
# Place Raw_Sensor_Data.csv in your working directory, or update path:
# sensor_data <- read_csv("C:/Users/You/Downloads/Raw_Sensor_Data.csv")
sensor_data <- read_csv("Raw_Sensor_Data.csv", show_col_types = FALSE)
glimpse(sensor_data)

# ── 2. Basic Cleaning ────────────────────────────────────────
sensor_data <- sensor_data %>%
  na.omit() %>%
  distinct()

# ── 3. Outlier Removal (IQR) ─────────────────────────────────
# Uses a helper function with base-R [ indexing and plain scalars.
# Avoids the named-vector issue that caused dplyr::filter() to
# silently return 0 rows when Q1["col"] was passed as a named numeric.
iqr_filter <- function(df, col) {
  x   <- df[[col]]
  q1  <- as.numeric(quantile(x, 0.25))
  q3  <- as.numeric(quantile(x, 0.75))
  iqr <- q3 - q1
  df[x >= (q1 - 1.5 * iqr) & x <= (q3 + 1.5 * iqr), ]
}

numeric_cols <- c("Engine_RPM", "Coolant_Temp", "Oil_Temp", "Battery_Voltage")
for (col in numeric_cols) {
  sensor_data <- iqr_filter(sensor_data, col)
}
cat("Rows after outlier removal:", nrow(sensor_data), "\n")

# ── 4. Timestamp Conversion & Sort ───────────────────────────
sensor_data$Timestamp <- as.POSIXct(sensor_data$Timestamp)
sensor_data <- sensor_data %>% arrange(Vehicle_ID, Timestamp)

# ── 5. Feature Engineering ───────────────────────────────────
# All features computed within vehicle groups to prevent
# cross-vehicle data leakage
sensor_data <- sensor_data %>%
  group_by(Vehicle_ID) %>%
  mutate(
    RPM_Change           = Engine_RPM - lag(Engine_RPM),
    Temp_Diff            = Coolant_Temp - Oil_Temp,
    Time_Diff            = as.numeric(difftime(Timestamp, lag(Timestamp), units = "mins")),
    RPM_Rolling_Mean     = rollmean(Engine_RPM,   k = 3, fill = NA, align = "right"),
    Coolant_Rolling_Mean = rollmean(Coolant_Temp, k = 3, fill = NA, align = "right")
  ) %>%
  ungroup() %>%
  na.omit()
cat("Rows after feature engineering:", nrow(sensor_data), "\n")

# ── 6. Multi-Sensor Label Engineering (no leakage) ───────────
# Thresholds extracted as plain scalars — unname() + as.numeric()
# ensures case_when comparisons work reliably across all dplyr versions.
# Labels require stress from MULTIPLE sensors to avoid the original
# label-leakage bug (RPM quantile -> label -> RPM as feature).
rpm_q70  <- as.numeric(unname(quantile(sensor_data$Engine_RPM,      0.70)))
temp_q70 <- as.numeric(unname(quantile(sensor_data$Coolant_Temp,    0.70)))
oil_q70  <- as.numeric(unname(quantile(sensor_data$Oil_Temp,        0.70)))
batt_q30 <- as.numeric(unname(quantile(sensor_data$Battery_Voltage, 0.30)))

sensor_data <- sensor_data %>%
  mutate(
    Engine_Condition = case_when(
      Engine_RPM > rpm_q70 & Coolant_Temp > temp_q70 &
        (Oil_Temp > oil_q70 | Battery_Voltage < batt_q30)         ~ "Fail",
      Engine_RPM > rpm_q70 & Coolant_Temp > temp_q70              ~ "Warning",
      Engine_RPM > rpm_q70 & Battery_Voltage < batt_q30           ~ "Warning",
      Coolant_Temp > temp_q70 & Oil_Temp > oil_q70                ~ "Warning",
      TRUE                                                         ~ "Normal"
    ),
    Engine_Condition = factor(Engine_Condition,
                              levels = c("Normal", "Warning", "Fail"))
  )

cat("\nLabel distribution:\n")
print(table(sensor_data$Engine_Condition))
stopifnot(nrow(sensor_data) > 0)

# ── 7. Time-Aware Train / Test Split ─────────────────────────
# Splits chronologically within each vehicle (first 80% = train,
# last 20% = test) to prevent future data leaking into training.
set.seed(123)

sensor_data <- sensor_data %>%
  arrange(Vehicle_ID, Timestamp) %>%
  group_by(Vehicle_ID) %>%
  mutate(
    .row_n = row_number(),
    .total = n(),
    split  = if_else(.row_n / .total <= 0.8, "train", "test")
  ) %>%
  ungroup() %>%
  select(-.row_n, -.total)

train_data <- sensor_data %>% filter(split == "train") %>% select(-split)
test_data  <- sensor_data %>% filter(split == "test")  %>% select(-split)

cat("\nTrain rows:", nrow(train_data), "| Test rows:", nrow(test_data), "\n")
cat("Train labels:\n"); print(table(train_data$Engine_Condition))
cat("Test labels:\n");  print(table(test_data$Engine_Condition))
stopifnot(nrow(train_data) > 0, nrow(test_data) > 0)

# feature_cols used consistently for matrices, explainers, and app.r
feature_cols <- setdiff(
  names(train_data),
  c("Vehicle_ID", "Timestamp", "Engine_Condition")
)

# ── 8. Random Forest ─────────────────────────────────────────
# Train on feature_cols only (no Vehicle_ID / Timestamp in formula)
# so predict() works cleanly when given just feature columns.
rf_model <- randomForest(
  x          = as.data.frame(train_data[, feature_cols]),
  y          = train_data$Engine_Condition,
  ntree      = 100,
  importance = TRUE
)

rf_pred <- predict(rf_model, as.data.frame(test_data[, feature_cols]))
cat("\n── Random Forest ──\n")
print(confusionMatrix(rf_pred, test_data$Engine_Condition))

# ── 9. XGBoost ───────────────────────────────────────────────
train_matrix <- model.matrix(~ . - 1, data = train_data[, feature_cols])
test_matrix  <- model.matrix(~ . - 1, data = test_data[,  feature_cols])

train_label  <- as.numeric(train_data$Engine_Condition) - 1
test_label   <- as.numeric(test_data$Engine_Condition)  - 1

dtrain <- xgb.DMatrix(data = train_matrix, label = train_label)
dtest  <- xgb.DMatrix(data = test_matrix,  label = test_label)

xgb_model <- xgboost(
  data        = dtrain,
  objective   = "multi:softmax",
  num_class   = 3,
  nrounds     = 100,
  max_depth   = 6,
  eta         = 0.1,
  eval_metric = "mlogloss",
  verbose     = 0
)

xgb_pred        <- predict(xgb_model, dtest)
xgb_pred_factor <- factor(xgb_pred, labels = levels(train_data$Engine_Condition))

cat("\n── XGBoost ──\n")
print(confusionMatrix(xgb_pred_factor, test_data$Engine_Condition))

# ── 10. DALEX Explainability ─────────────────────────────────
# FIX: RF was trained with formula `~ . - Vehicle_ID - Timestamp`.
# DALEX passes only feature columns to predict(), so the formula
# machinery failed with "object 'Vehicle_ID' not found".
# Fixed: train RF with x/y interface (step 8), and use a custom
# predict wrapper here that calls predict() with a plain data.frame —
# matching exactly what the model was trained on.

predict_rf <- function(model, data) {
  as.numeric(predict(model, as.data.frame(data)))
}

predict_xgb <- function(model, data) {
  as.numeric(predict(model, model.matrix(~ . - 1, as.data.frame(data))))
}

test_features <- as.data.frame(test_data[, feature_cols])

explainer_rf <- explain(
  model            = rf_model,
  data             = test_features,
  y                = as.numeric(test_data$Engine_Condition) - 1,
  predict_function = predict_rf,
  label            = "Random Forest"
)

rf_vi <- model_parts(explainer_rf)

explainer_xgb <- explain(
  model            = xgb_model,
  data             = test_features,
  y                = as.numeric(test_data$Engine_Condition) - 1,
  predict_function = predict_xgb,
  label            = "XGBoost"
)

xgb_vi <- model_parts(explainer_xgb)

# ── 11. Save Plots & Data ────────────────────────────────────
out_dir <- "C:/Users/Aditya/OneDrive/Documents/Desktop files/Vehicle-Sensor-Data-Intelligence-System"

# Create folder if it doesn't exist yet
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

condition_colors <- c("Normal" = "#2ecc71", "Warning" = "#f39c12", "Fail" = "#e74c3c")

# ── Plot 1: RF Feature Importance ────────────────────────────
png(file.path(out_dir, "plot_rf_feature_importance.png"), width = 1200, height = 700, res = 120)
print(
  plot(rf_vi) +
    ylab("Drop in accuracy when feature is permuted") +
    ggtitle("Feature Importance - Random Forest") +
    theme_minimal(base_size = 13)
)
dev.off()

# ── Plot 2: XGBoost Feature Importance ───────────────────────
png(file.path(out_dir, "plot_xgb_feature_importance.png"), width = 1200, height = 700, res = 120)
print(
  plot(xgb_vi) +
    ylab("Drop in accuracy when feature is permuted") +
    ggtitle("Feature Importance - XGBoost") +
    theme_minimal(base_size = 13)
)
dev.off()

# ── Plot 3: Engine RPM trend by vehicle ──────────────────────
p_rpm <- ggplot(sensor_data, aes(x = Timestamp, y = Engine_RPM, color = Engine_Condition)) +
  geom_line(linewidth = 0.6, alpha = 0.7) +
  scale_color_manual(values = condition_colors) +
  facet_wrap(~ Vehicle_ID, ncol = 1) +
  labs(title = "Engine RPM Over Time by Vehicle",
       x = "Timestamp", y = "Engine RPM", color = "Condition") +
  theme_minimal(base_size = 12)

png(file.path(out_dir, "plot_rpm_trend.png"), width = 1400, height = 900, res = 120)
print(p_rpm)
dev.off()

# ── Plot 4: Label distribution ───────────────────────────────
p_labels <- ggplot(sensor_data, aes(x = Engine_Condition, fill = Engine_Condition)) +
  geom_bar(width = 0.55) +
  geom_text(stat = "count", aes(label = after_stat(count)), vjust = -0.4, size = 4.5) +
  scale_fill_manual(values = condition_colors) +
  labs(title = "Engine Condition Label Distribution",
       x = "Condition", y = "Count") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none")

png(file.path(out_dir, "plot_label_distribution.png"), width = 900, height = 600, res = 120)
print(p_labels)
dev.off()

# ── Plot 5: Coolant vs Oil Temp scatter ──────────────────────
p_scatter <- ggplot(sensor_data, aes(x = Coolant_Temp, y = Oil_Temp, color = Engine_Condition)) +
  geom_point(size = 2, alpha = 0.7) +
  scale_color_manual(values = condition_colors) +
  labs(title = "Coolant Temp vs Oil Temp by Engine Condition",
       x = "Coolant Temp (°C)", y = "Oil Temp (°C)", color = "Condition") +
  theme_minimal(base_size = 13)

png(file.path(out_dir, "plot_coolant_vs_oil.png"), width = 1000, height = 650, res = 120)
print(p_scatter)
dev.off()

# ── Plot 6: Battery Voltage boxplot by condition ─────────────
p_batt <- ggplot(sensor_data, aes(x = Engine_Condition, y = Battery_Voltage, fill = Engine_Condition)) +
  geom_boxplot(width = 0.45, outlier.shape = 21, outlier.size = 2) +
  scale_fill_manual(values = condition_colors) +
  labs(title = "Battery Voltage by Engine Condition",
       x = "Condition", y = "Battery Voltage (V)") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none")

png(file.path(out_dir, "plot_battery_voltage.png"), width = 900, height = 600, res = 120)
print(p_batt)
dev.off()

# ── Plot 7: RPM Change distribution by condition ─────────────
p_rpm_change <- ggplot(sensor_data, aes(x = Engine_Condition, y = RPM_Change, fill = Engine_Condition)) +
  geom_violin(trim = FALSE, alpha = 0.7) +
  geom_boxplot(width = 0.12, fill = "white", outlier.shape = NA) +
  scale_fill_manual(values = condition_colors) +
  labs(title = "RPM Change Rate by Engine Condition",
       x = "Condition", y = "RPM Change (per reading)") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none")

png(file.path(out_dir, "plot_rpm_change.png"), width = 900, height = 600, res = 120)
print(p_rpm_change)
dev.off()

# ── Confirm all outputs ───────────────────────────────────────
cat("\nAll outputs saved to:\n", out_dir, "\n\n")
cat("  Plots (7):\n")
cat("    plot_rf_feature_importance.png\n")
cat("    plot_xgb_feature_importance.png\n")
cat("    plot_rpm_trend.png\n")
cat("    plot_label_distribution.png\n")
cat("    plot_coolant_vs_oil.png\n")
cat("    plot_battery_voltage.png\n")
cat("    plot_rpm_change.png\n")

# ── 12. Save Cleaned Dataset ──────────────────────────────────
write.csv(sensor_data,
          file.path(out_dir, "Final_Cleaned_Sensor_Data.csv"),
          row.names = FALSE)
cat("\n  Data (1):\n")
cat("    Final_Cleaned_Sensor_Data.csv\n")

