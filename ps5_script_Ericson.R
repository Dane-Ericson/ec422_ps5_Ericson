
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


