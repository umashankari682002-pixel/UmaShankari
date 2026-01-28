#import data

library(DBI)
library(RSQLite)

# Connect to SQLite database
con <- dbConnect(SQLite(), "project1_raw_data.db")

# Load the data
P1 <- dbGetQuery(con, "
  SELECT *
  FROM train t
  JOIN key k ON t.store_nbr = k.store_nbr
  JOIN weather w ON k.station_nbr = w.station_nbr
   AND t.date = w.date
")#to join tables

#a query to find the top 3 products with the highest total sales (based on units sold) from the train table. 
query_top3 <- dbGetQuery(con,"
SELECT item_nbr, SUM(units) AS total_units
FROM train
GROUP BY item_nbr
ORDER BY total_units DESC
LIMIT 3
")

# a query to return daily sales and average temperature (tavg) for one of the top 3 products.
query_daily_weather <- dbGetQuery(con,"
SELECT t.date, SUM(t.units) AS daily_sales, 
    AVG(w.tavg) AS avg_tavg
FROM train t
JOIN key k ON t.store_nbr = k.store_nbr
JOIN weather w ON k.station_nbr = w.station_nbr AND t.date = w.date
WHERE t.item_nbr = 9
GROUP BY t.date
")
# Close the database connection
dbDisconnect(con)


#Loading required packages
library(dplyr)
library(ggplot2)
library(lubridate)
library(randomForest)
library(caret)   
library(Metrics)
library(corrplot) 


# Data Cleaning
str(P1)
#changing the structure as needed
P1$date <- as.Date(P1$date)
P1$store_nbr <- as.factor(P1$store_nbr)
P1$item_nbr <- as.factor(P1$item_nbr)
P1$station_nbr <- as.factor(P1$station_nbr)

# Remove irrelevant columns
P1$depart <- NULL
P1$sunrise <- NULL
P1$sunset <- NULL
P1$codesum <- NULL  # Not used in modeling

# Fill missing tavg using tmin and tmax
P1$tavg[is.na(P1$tavg)] <- (P1$tmin[is.na(P1$tavg)] + P1$tmax[is.na(P1$tavg)])/2


# Check unique values in preciptotal
unique(P1$preciptotal)

# Check how many "T" values exist
sum(P1$preciptotal == "T", na.rm = TRUE)

# Fill missing snowfall if temp > 32
P1$snowfall[is.na(P1$snowfall) & P1$tmin > 32] <- 0

# Keep only necessary numeric weather variables for modeling
numeric_vars <- c("units", "tavg", "dewpoint", "heat", "cool", "preciptotal", "snowfall")


# Identify Top 3 Products
top3 <- P1 %>%
  group_by(item_nbr) %>%
  summarise(total_units = sum(units, na.rm = TRUE)) %>%
  arrange(desc(total_units)) %>%
  slice_head(n = 3) %>%
  pull(item_nbr)

Top3 <- P1 %>% filter(item_nbr %in% top3)


# Feature Engineering
#introducing new variables
Top3 <- Top3 %>%
  mutate(
    is_weekend = ifelse(weekdays(date) %in% c("Saturday", "Sunday"), 1, 0),
    is_rainy_day = ifelse(preciptotal > 0, 1, 0),
    month = lubridate::month(date)
  )


#EDA Visuals

summary(Top3)
# Boxplot of units for top 3 products
boxplot(units ~ item_nbr, data = Top3,
        main = "Units Sold by Top 3 Products",
        xlab = "Product", ylab = "Units Sold", col = "lightblue")

# Correlation heatmap of key numeric variables
cor_matrix <- cor(Top3[, c("units", "tavg", "dewpoint", "heat", "cool", "preciptotal", "snowfall")], 
                  use = "complete.obs")
corrplot(cor_matrix, method = "color", addCoef.col = "black", number.cex = 0.7)


#Train/Test Split

set.seed(42)

split_product <- function(df){
  trainIndex <- createDataPartition(df$units, p = 0.8, list = FALSE)
  train <- df[trainIndex, ]
  test <- df[-trainIndex, ]
  return(list(train = train, test = test))
}

split_45 <- split_product(Top3 %>% filter(item_nbr == top3[1]))
split_9  <- split_product(Top3 %>% filter(item_nbr == top3[2]))
split_5  <- split_product(Top3 %>% filter(item_nbr == top3[3]))


# Define formula

formula_vars <- units ~ tavg + dewpoint + heat + cool + preciptotal + snowfall + is_weekend + is_rainy_day


#creating models

#Linear regression
lm_model <- function(train, test){
  train_clean <- na.omit(train)
  test_clean <- na.omit(test)
  
  model <- lm(formula_vars, data = train_clean)
  pred <- predict(model, test_clean)
  
  rmse_val <- rmse(test_clean$units, pred)
  mae_val <- mae(test_clean$units, pred)
  
  # Predicted vs Actual Plot
  plot(test_clean$units, pred,
       xlab="Actual Units", ylab="Predicted Units",
       main=paste("Linear Regression: Actual vs Predicted"),
       col="blue")
  abline(0,1,col="red")
  
  return(list(model = model, rmse = rmse_val, mae = mae_val))
}

# 10. Random Forest Function

rf_model <- function(train, test){
  train_clean <- na.omit(train)
  test_clean <- na.omit(test)
  
  model <- randomForest(formula_vars, data = train_clean, ntree = 500, importance = TRUE)
  pred <- predict(model, test_clean)
  
  rmse_val <- rmse(test_clean$units, pred)
  mae_val <- mae(test_clean$units, pred)
  
  # Predicted vs Actual Plot
  plot(test_clean$units, pred,
       xlab="Actual Units", ylab="Predicted Units",
       main=paste("Random Forest: Actual vs Predicted"),
       col="green")
  abline(0,1,col="red")
  
  # Variable importance plot
  varImpPlot(model, main="Random Forest Variable Importance")
  
  return(list(model = model, rmse = rmse_val, mae = mae_val))
}


#Train Models for Each Product
# Product 45
lm_45 <- lm_model(split_45$train, split_45$test)
summary(lm_45$model)   # for product 45

rf_45 <- rf_model(split_45$train, split_45$test)
rf_45
# Product 9
lm_9  <- lm_model(split_9$train, split_9$test)
summary(lm_9$model)    # for product 9
rf_9  <- rf_model(split_9$train, split_9$test)
rf_9
# Product 5
lm_5  <- lm_model(split_5$train, split_5$test)
summary(lm_5$model)    # for product 5

rf_5  <- rf_model(split_5$train, split_5$test)
rf_5

#Model Comparison Table

comparison <- data.frame(
  Product = rep(top3, each = 2),
  Model = rep(c("Linear Regression", "Random Forest"), 3),
  RMSE = c(lm_45$rmse, rf_45$rmse,
           lm_9$rmse, rf_9$rmse,
           lm_5$rmse, rf_5$rmse),
  MAE = c(lm_45$mae, rf_45$mae,
          lm_9$mae, rf_9$mae,
          lm_5$mae, rf_5$mae),
  Interpretability = c("High","Low","High","Low","High","Low")
)

print(comparison)

rf_45$model$importance
rf_9$model$importance
rf_5$model$importance

#Visualization:


Top3_month <- Top3 %>%
  mutate(month = floor_date(date, "month")) %>%  # Convert date to first day of month
  group_by(item_nbr, month) %>%
  summarise(units_month = sum(units, na.rm = TRUE),
            avg_tavg = mean(tavg, na.rm = TRUE),
            avg_precip = mean(preciptotal, na.rm = TRUE),
            .groups = 'drop')

#Sales vs month
Top3_month %>%
  filter(item_nbr == top3[1]) %>%
  arrange(month) %>%
  mutate(units_smooth = rollmean(units_month, k = 2, fill = NA, align = "right")) %>%
  ggplot(aes(x = month)) +
  geom_line(aes(y = units_month), color = "lightgray") +
  geom_line(aes(y = units_smooth), color = "blue", size = 1.2) +
  scale_x_date(date_labels = "%b %Y", date_breaks = "1 month") +
  labs(title = paste("Monthly Sales Trend - Product", top3[1]),
       x = "Month",
       y = "Total Units Sold") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

Top3_month %>%
  filter(item_nbr == top3[2]) %>%
  arrange(month) %>%
  mutate(units_smooth = rollmean(units_month, k = 2, fill = NA, align = "right")) %>%
  ggplot(aes(x = month)) +
  geom_line(aes(y = units_month), color = "lightgray") +
  geom_line(aes(y = units_smooth), color = "blue", size = 1.2) +
  scale_x_date(date_labels = "%b %Y", date_breaks = "1 month") +
  labs(title = paste("Monthly Sales Trend - Product", top3[2]),
       x = "Month",
       y = "Total Units Sold") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

Top3_month %>%
  filter(item_nbr == top3[3]) %>%
  arrange(month) %>%
  mutate(units_smooth = rollmean(units_month, k = 2, fill = NA, align = "right")) %>%
  ggplot(aes(x = month)) +
  geom_line(aes(y = units_month), color = "lightgray") +
  geom_line(aes(y = units_smooth), color = "blue", size = 1.2) +
  scale_x_date(date_labels = "%b %Y", date_breaks = "1 month") +
  labs(title = paste("Monthly Sales Trend - Product", top3[3]),
       x = "Month",
       y = "Total Units Sold") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))



#sales vs temperature
Top3_month %>%
  filter(item_nbr == top3[1]) %>%
  ggplot(aes(x = avg_tavg, y = units_month)) +
  geom_point(color = "orange", size = 3, alpha = 0.8) +
  geom_smooth(method = "loess", color = "blue", se = FALSE, size = 1.2) +
  labs(
    title = paste("Monthly Avg Temperature vs Sales - Product", top3[1]),
    x = "Average Monthly Temperature (°F)",
    y = "Total Units Sold"
  ) +
  theme_minimal()

Top3_month %>%
  filter(item_nbr == top3[2]) %>%
  ggplot(aes(x = avg_tavg, y = units_month)) +
  geom_point(color = "orange", size = 3, alpha = 0.8) +
  geom_smooth(method = "loess", color = "blue", se = FALSE, size = 1.2) +
  labs(
    title = paste("Monthly Avg Temperature vs Sales - Product", top3[2]),
    x = "Average Monthly Temperature (°F)",
    y = "Total Units Sold"
  ) +
  theme_minimal()

Top3_month %>%
  filter(item_nbr == top3[3]) %>%
  ggplot(aes(x = avg_tavg, y = units_month)) +
  geom_point(color = "orange", size = 3, alpha = 0.8) +
  geom_smooth(method = "loess", color = "blue", se = FALSE, size = 1.2) +
  labs(
    title = paste("Monthly Avg Temperature vs Sales - Product", top3[3]),
    x = "Average Monthly Temperature (°F)",
    y = "Total Units Sold"
  ) +
  theme_minimal()
