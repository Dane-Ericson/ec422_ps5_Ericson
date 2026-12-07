
library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)


#Part 2:Penalized Regression

fm <- read_csv("data/fredmd_transformed (2).csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

mean(y_train)
mean(y_val)

#These means tell us the average monthly change in unemployment rate for the training and validation samples, respectively. The means are both quite close to zero, meaning that the unemployment rate did not experience a significant change in its average growth rate over the data, however it does not tell us how the data fluctuated over the period.


grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)


#The lambda chosen for the lasso method was 0.01264, while the lambda chosen for the ridge method was 0.2868. When lambda is very small, there is hardly any penalization present, allowing the model to overfit to the data and leading to high RMSEs. When lambda is very large, the coefficients are over-penalized, leading to shrunk coefficients and therefore underfitting and high RMSE values. The minimum RMSE occurs at a point between the two, in which the tradeoff present between bias enforced and variance allowed is balanced. 

first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)

#The lasso kept 19 of the 121 series. The negative signing of the first four coefficients is rather intuitive, as all the series are related to employment levels, production levels (econmic activity), or housing investment (representing good economic standing and increased labor when increased), which lead to lower levels of unemployment as they rise. UNRATE itself is not included as one of the 19 parameters. 


origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results


unrate_results |>
  arrange(RMSE) |>
  knitr::kable(digits = 4)


# There should be 360 forecasts per model in this horse race. The lasso model forecasts best by both RMSE and MAE, reducing RMSE from the AR(1) by just under 11%.


forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

#The lasso and AR(1) are not equally accurate, as we reject H0 of the DM test at the 95% level with a p-value of 0.0001697.

lasso_kept <- tibble(
  date = fm_u$date[origins],
  predictors = n_kept
)


ggplot(lasso_kept, aes(x = date, y = predictors))+
         geom_line(color = "purple") +
         labs(
           title = "Number of Lasso Predictors Selected",
           x = "Forecast Origin",
           y = "Number of Predictors"
         )


#The lasso keeps between 15 and 24 parameters in each training sample, showing that the lasso's choice of predictors is reasonably stable, but its selections still noticeably change as new observations enter the training sample.



penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")


#Lasso outperforms ridge by RMSE significantly regarding housing starts, with the lasso having an RMSE of 0.0761 and the lasso having an RMSE of 0.102. The ridge model was likely much better for modeling unemployment as opposed to housing starts, as housing starts are likely a much more sparse problem. Sparse problems give an advantage to the lasso, as it has the ability to implement 0 as the coefficient for irrelevant models, where the ridge cannot. Because of this, ridge shrinks all coefficients, including those on highly predictive variables, like the current months housing starts, whereas the lasso is able to keep larger coefficient on relevant variables such as current months housing starts, and drop other coefficients entirely. 


#Part 3 

elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

head(elec)


ggplot(elec, aes(x = Temp, y = Peak)) +
  geom_point(alpha = 0.4, color = "purple") + 
  labs( title = "Peak Electricity Demand vs. Temperature",
        x = "Max Daily Temperature (C)", y = "Peak Demand (GW)")

#We can observe a u-shaped curve in our relationship between electricity demand and peak temperature with peaks at low and high temperatures, as people likely use more electricity when it is cold (heating), and hot(AC), and request less at middling temperatures as less climate control is necessary. 



features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]


#The code above evaluates 12 different combinations of tuning parameters. The combination that minimizes the RMSE has a tree depth of 2, a learning rate of 0.3, and 100 rounds. These results suggest that shallower trees are better for this problem. 

test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)

elec_accuracy(elec_fc) |>
  knitr::kable(digits = 4)

#By RMSE and MAE, the forecasts are ranked (best to worst): boosting, quadratic, random forest, linear regression, then seasonal random walk. This differs from the results we found in class where the quadratic model performed the best, meaning that forecasting peak and total consumption may be best modeled with different models.

elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(
    Peak = max(Demand) / 1e3,
    Temp = max(Temperature),
    Holiday = any(Holiday)
  ) |>
  mutate(
    Day = wday(Date, label = TRUE),
    Lag1 = lag(Peak, 1),
    Lag7 = lag(Peak, 7),
    TempLag1 = lag(Temp, 1)
  ) |>
  filter(!is.na(Lag7)) |>
  as_tibble()
max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))

training_max <- elec |>
  filter(Date < as.Date("2014-01-01")) |>
  summarise(max_peak = max(Peak, na.rm = TRUE)) |>
  pull(max_peak)

training_max

extreme_days <- elec_fc |>
  filter(Actual > training_max)

extreme_days |>
  select(Date, Actual, quadratic, forest, boosting) |>
  knitr::kable(digits = 3)

#In the five days in 2014 where the peak electricity demand exceed the maximum observed in the 2012-2013 training period, the boosting and random forest models undeestimated peak demand, while the quadratic model overestimated it. This is likely due to the inability of random tree/forest models to predict output values outside the range of the training data, while the quadratic model does not have this issue. This would be important for grid operators to know, as they would likely prefer to overestimate demand in order to avoid blackouts, despite potentially higher operating costs.

features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)
elec_accuracy(elec_fc2) |>
  knitr::kable(digits = 4)

elec_all_results <- bind_rows(
  elec_accuracy(elec_fc),
  elec_accuracy(elec_fc2)
) |>
  arrange(RMSE)

elec_all_results |>
  knitr::kable(digits = 4)

#The quadratic model including the temperature lag outperforms all other models by both RMSE and MAE, with the boosting templag model in second. This tells us that it is often more important to construct models on better features that capture the trends of the data rather than just increasing forecast complexiy by employing fancier models. 



#Part 4

ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)



rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}


set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)

results_3 <- score(rec_fc_3) |>
  arrange(Brier)

results_12 <- score(rec_fc_12) |>
  arrange(Brier)

results_3 |>
  knitr::kable(digits = 4)

results_12 |>
  knitr::kable(digits = 4)


# The logit unemp model is the best at h = 3, while the logit with term spread model is best at h = 12. The logit with both predictors is the only model which beats the benchmark's Brier at both horizons. The models likley perform better at different horizons due to the term spread being more forward-looking than unemployment rate, as the term spreas serves as an indicator of future economic activity, while unemployment is more reactive to current economic activity, so the term spread will forecast better at longer horizons, while umemployment changes will forecast better at shorter horizons. 

rec_raw |>
  arrange(date) |>
  filter(
    date >= as.Date("1954-01-01"),
    date <= as.Date("2024-12-01")
  ) |>
  summarise(
    Rec_months = sum(USREC == 1),
    Recessions = sum(
      USREC == 1 & lag(USREC, default = 0) == 0
    )
  )

#The random forest model struggles in comparison to the logit models. This is likely due to the small number of recessions in the dataset (11), making it so the random forest model (or other flexible machine learning models) has very few opportunities to learn the patterns at which recessions occur.


rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()


#The forecast probabilities appear to mostly rise after a recession has already begun, likely due to the lagging nature of unemployment rate changes. This would make it rather difficult for a policymaker use this model to prevent recessions, as the model would likely only indicate a recession after it has already begun. That said, the model may be more helpful to policymakers by telling them when a recession is likely to end, as the model's probabilities appear to fall before the end of recessions.


roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))


#The forecast is not particularly well calibrated, as the average forecast is too high between 0 and 10% (7% vs 0.4%), and above 40% (61% vs 42%), and too low between 20% and 40% (28% vs 45%). The forecast does appear to be well calibrated between 10% and 20% (13% vs 12%). 

rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))

# The true positive rate of 49.1% means the model correctly forecasts 49.1% of the months that are in a recession, while the 5.8% false positive rate mean that the model incorrectly forecasts 5.8% of months that are not in a recession as being in a recession. If the manufacturer wants to avoid missing recessions more than he wants to avoid false alarms, he should lower the 25% threshold, as this would increase both the true and false positive rates (miss less recessions, but also get more false alarms).




