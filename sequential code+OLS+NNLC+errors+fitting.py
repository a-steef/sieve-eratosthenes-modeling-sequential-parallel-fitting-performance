import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==========================================
# ==========================================

n_train = np.array([
    5e7, 6e7, 8e7, 1e8,
    2e8, 3e8, 3.5e8, 4e8, 5e8, 6e8, 7e8, 8e8, 9e8,
    1e9, 2e9, 3e9, 5e9, 6e9, 8e9
], dtype=np.float64)

t_train = np.array([
    0.399275, 0.562089, 0.772974, 0.838500,
    1.958344, 3.371992, 4.028833, 4.592315, 4.707029, 7.241323, 7.874332, 9.829363, 10.190980,
    10.652258, 22.457938, 38.388280, 63.152427, 89.870082, 124.727806
], dtype=np.float64)

n_test = np.array([7e9, 1e10], dtype=np.float64)
t_test = np.array([100.831520, 163.230243], dtype=np.float64)
ci_lower = np.array([99.727434, 127.828368])
ci_upper = np.array([101.935607, 198.632117])

# ==========================================
# ==========================================
def build_design_matrix(n):
    term1 = n * np.log(np.log(n))
    term2 = n
    term3 = np.ones_like(n)
    return np.column_stack((term1, term2, term3))

def calculate_all_metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    return {'R2': r2, 'MSE': mse, 'RMSE': rmse, 'MAE': mae}

X_train = build_design_matrix(n_train)
X_test = build_design_matrix(n_test)

# ==========================================
# ==========================================
ols = LinearRegression(fit_intercept=False)
ols.fit(X_train, t_train)
t_pred_ols = ols.predict(X_train)
t_pred_ols_test = ols.predict(X_test)

coeffs_nnls, _ = nnls(X_train, t_train)
t_pred_nnls = X_train @ coeffs_nnls
t_pred_nnls_test = X_test @ coeffs_nnls

print("========================================")
print("OLS Coefficients:")
print(f"a = {ols.coef_[0]:.6e}")
print(f"b = {ols.coef_[1]:.6e}")
print(f"c = {ols.coef_[2]:.6e}")

print("\nNNLS Coefficients:")
print(f"a = {coeffs_nnls[0]:.6e}")
print(f"b = {coeffs_nnls[1]:.6e}")
print(f"c = {coeffs_nnls[2]:.6e}")

print("\n========================================")
print("In-Sample Metrics (NNLS):")
m_nnls = calculate_all_metrics(t_train, t_pred_nnls)
for k, v in m_nnls.items():
    print(f"{k}: {v:.6f}")

print("\n========================================")
print("In-Sample Table (NNLS):")
print(f"{'n':<12} | {'Measured':<10} | {'Pred NNLS':<10} | {'Abs Err':<8} | {'Rel Err %':<10}")
print("-" * 60)
for i in range(len(n_train)):
    err = t_train[i] - t_pred_nnls[i]
    abs_err = abs(err)
    rel_err = (err / t_train[i]) * 100
    print(f"{n_train[i]:<12.0f} | {t_train[i]:<10.4f} | {t_pred_nnls[i]:<10.4f} | {abs_err:<8.4f} | {rel_err:<10.2f}")

print("\n========================================")
print("Out-of-Sample Validation:")
print(f"{'n':<12} | {'Measured':<10} | {'CI':<22} | {'Pred NNLS':<10} | {'Rel Err %':<10}")
print("-" * 80)
for i in range(len(n_test)):
    err = abs(t_test[i] - t_pred_nnls_test[i]) / t_test[i] * 100
    ci_str = f"[{ci_lower[i]:.2f}, {ci_upper[i]:.2f}]"
    print(f"{n_test[i]:<12.0f} | {t_test[i]:<10.4f} | {ci_str:<22} | {t_pred_nnls_test[i]:<10.4f} | {err:<10.2f}")