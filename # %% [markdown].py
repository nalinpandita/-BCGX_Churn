# %% [markdown]
# # Task 3b: Modelling, Evaluation & Business Conclusions
# 
# ---
# 
# **Sections:**
# 1. Import Packages
# 2. Load Feature-Engineered Data
# 3. Data Splitting & Imbalance Handling (SMOTE)
# 4. Model Training (Logistic Regression, Random Forest, LightGBM)
# 5. Model Evaluation (Classification Report, Confusion Matrix, ROC-AUC)
# 6. Model Comparison
# 7. Feature Importance per Model
# 8. Business Impact of Discount Strategy
# 9. Business Conclusions
# 
# ---

# %% [markdown]
# ## 1. Import Packages

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)
from sklearn.calibration import calibration_curve
from imblearn.over_sampling import SMOTE


# %% [markdown]
# ## 2. Load Feature-Engineered Data

# %%
df = pd.read_csv('../../data/processed/churn_data_features.csv')
print(f'Shape: {df.shape}')
df.head()

# %% [markdown]
# ## 3. Data Splitting & Imbalance Handling
# 
# ### 3.1 Prepare Features and Target

# %%
data_model = df.copy(deep=True)
X = data_model.drop(columns=['id', 'churn'])
y = data_model['churn']

print(f'Features: {X.shape[1]}')
print(f'\nClass distribution before SMOTE:')
print(y.value_counts(normalize=True).rename({0:'Not Churned', 1:'Churned'}))

# %% [markdown]
# ### 3.2 Handle Class Imbalance with SMOTE
# 
# The target column `churn` is heavily imbalanced (~90% no-churn, ~10% churn). SMOTE synthesises new minority-class samples to balance the training data.

# %%
sm = SMOTE(random_state=24)
X_new, y_new = sm.fit_resample(X, y)

print(f'Class distribution after SMOTE:')
print(pd.Series(y_new).value_counts(normalize=True).rename({0:'Not Churned', 1:'Churned'}))

# %% [markdown]
# ### 3.3 Train-Test Split (75% / 25%)

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X_new, y_new, test_size=0.25, random_state=24
)
print(f'Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}')

# %% [markdown]
# ## 4. Model Training

# %% [markdown]
# ### 4.2 Random Forest

# %%
RF = RandomForestClassifier(random_state=24)
RF.fit(X_train, y_train)
y_pred2 = RF.predict(X_test)
print('Random Forest trained.')

# %% [markdown]
# ## 5. Model Evaluation

# %% [markdown]
# ### 5.2 Random Forest

# %%
print('\n--- Random Forest Report ---\n')
print(classification_report(y_test, y_pred2))

# %%
cnf_matrix = confusion_matrix(y_test, y_pred2)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(pd.DataFrame(cnf_matrix), annot=True, cmap='YlGnBu', fmt='g',
            xticklabels=['Not Churn','Churn'], yticklabels=['Not Churn','Churn'])
plt.title('Random Forest — Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Model metrics — ROC-AUC

# %%
# Compute probabilities
y_prob2 = RF.predict_proba(X_test)[:, -1]

auc2 = roc_auc_score(y_test, y_prob2)

print(f'AUC — Random Forest       : {auc2:.4f}')


# %%
# ROC curve Random Forest
plt.figure(figsize=(10, 6))


fpr2, tpr2, _ = roc_curve(y_test, y_prob2)



plt.plot(fpr2, tpr2, linewidth=2, color='red',    label=f'Random Forest (AUC={auc2:.2f})')

plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Baseline')

plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve - Random Forest', fontsize=14)
plt.legend(prop={'size': 11}, loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %%
# Summary comparison table
summary = pd.DataFrame({
    'Model': ['Random Forest'], #'LightGBM'],
    'AUC': [ round(auc2, 4)] #round(auc3, 4)]
}).sort_values('AUC', ascending=False).reset_index(drop=True)
print('\n--- Model AUC Summary ---')
print(summary)

# %% [markdown]
# ## 7. Feature Importance per Model

# %% [markdown]
# ### 7.1 Random Forest — Feature Importance

# %%
fi_rf = pd.DataFrame({
    'features': X.columns,
    'importance': RF.feature_importances_
}).sort_values(by='importance', ascending=True).reset_index(drop=True)

plt.figure(figsize=(14, 24))
plt.title('Random Forest — Feature Importances', fontsize=14)
plt.barh(range(len(fi_rf)), fi_rf['importance'], color='steelblue', align='center')
plt.yticks(range(len(fi_rf)), fi_rf['features'])
plt.xlabel('Importance')
plt.tight_layout()
plt.show()

# %%
# Top 10 features — Random Forest
print('--- Top 10 Features (Random Forest) ---')
print(fi_rf.sort_values('importance', ascending=False).head(10).to_string(index=False))

# %% [markdown]
# LR Top Features
# 

# %% [markdown]
# ## 8. Business Impact of Discount Strategy
# 
# The SME division head proposes giving a **20% discount** to customers with a high predicted churn probability. This section quantifies the optimal probability cut-off for that strategy.

# %% [markdown]
# ### 8.1 Save Predictions and Load for Analysis

# %%
# Save predictions to file
X_test_save = X_test.reset_index(drop=True).copy()
X_test_save['churn'] = y_pred2.tolist()
X_test_save['churn_probability'] = RF.predict_proba(X_test)[:, 1].tolist()
X_test_save.to_csv('../../data/processed/predicted_data.csv', index=False)
print('Predictions saved.')
test_data = X_test_save.copy()
test_data.head()

# %% [markdown]
# ### 8.2 Baseline Revenue (No Discount)

# %%
# Revenue = forecast consumption × off-peak price + meter rent
# Reverse the log10 transformation applied during feature engineering
test_data['basecase_revenue'] = (
    (np.power(10, test_data['forecast_cons_12m']) + 1) * test_data['forecast_price_energy_off_peak'] +
    (np.power(10, test_data['forecast_meter_rent_12m']) + 1)
)
# Adjust for churn: churning customers contribute only ~8.1% of revenue on average
test_data['basecase_revenue_after_churn'] = test_data['basecase_revenue'] * (1 - 0.919 * test_data['churn'])
test_data[['basecase_revenue','basecase_revenue_after_churn']].describe()

# %% [markdown]
# ### 8.3 Revenue Delta as a Function of Discount Cut-Off

# %%
def get_rev_delta(pred: pd.DataFrame, cutoff: float = 0.5, discount: float = 0.2) -> float:
    """
    Revenue delta from offering a discount to customers with churn_probability >= cutoff.
    True positives: revenue retained at (1 - discount) rate.
    False positives: unnecessary discount given — reduced revenue.
    """
    pred = pred.copy()
    pred['discount_revenue'] = pred['basecase_revenue_after_churn']
    pred.loc[pred['churn_probability'] >= cutoff, 'discount_revenue'] = pred['basecase_revenue'] * (1 - discount)
    pred['revenue_delta'] = pred['discount_revenue'] - pred['basecase_revenue_after_churn']
    return pred['revenue_delta'].sum()

rev_deltas = pd.Series({
    cutoff: get_rev_delta(test_data, cutoff=cutoff)
    for cutoff in np.arange(0, 1, 0.01)
})

# %%
def plot_tradeoff(rev_deltas: pd.Series, title: str = 'Revenue Delta vs Churn Probability Cut-off'):
    plt.figure(figsize=(12, 6))
    rev_deltas.plot(color='steelblue', linewidth=2)
    max_pred = rev_deltas.idxmax()
    plt.scatter(max_pred, rev_deltas.loc[max_pred], s=150, c='orange', zorder=5, label=f'Optimal cut-off: {max_pred:.2f}')
    plt.hlines(0, 0, 1, colors='red', linestyles='--', linewidth=1.5, label='Break-even')
    plt.xlabel('Churn Probability Cut-off', fontsize=12)
    plt.ylabel('Revenue Delta ($)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    print(f'Maximum benefit at cut-off {max_pred:.2f} with revenue delta of ${rev_deltas.loc[max_pred]:,.2f}')

plot_tradeoff(rev_deltas)

# %% [markdown]
# ### 8.4 High-Value Customers Only Strategy
# 
# A refined strategy — offer discounts only to high-propensity churners *with revenue above a minimum threshold*. This avoids spending discounts on low-margin customers.

# %%
def get_rev_delta_high_value(pred: pd.DataFrame, cutoff: float = 0.5, discount: float = 0.2, min_rev: float = 500) -> float:
    pred = pred.copy()
    pred['discount_revenue'] = pred['basecase_revenue_after_churn']
    pred.loc[
        (pred['churn_probability'] >= cutoff) & (pred['basecase_revenue'] > min_rev),
        'discount_revenue'
    ] = pred['basecase_revenue'] * (1 - discount)
    pred['revenue_delta_higher'] = pred['discount_revenue'] - pred['basecase_revenue_after_churn']
    return pred['revenue_delta_higher'].sum()

rev_deltas_hv = pd.Series({
    cutoff: get_rev_delta_high_value(test_data, cutoff=cutoff)
    for cutoff in np.arange(0, 1, 0.01)
})
plot_tradeoff(rev_deltas_hv, title='Revenue Delta — High-Value Customers Only (min_rev > $500)')

# %% [markdown]
# ### 8.5 Model Calibration Check
# 
# Before using predicted probabilities for revenue forecasting, we check how well-calibrated the LightGBM model probabilities are.

# %%
a = pd.DataFrame(y_test).rename(columns={'churn': 'actual_churn'}).reset_index(drop=True)
test_data1 = pd.concat([test_data, a], axis=1)

fig = plt.figure(figsize=(10, 10))
ax1 = plt.subplot2grid((3, 1), (0, 0), rowspan=2)
ax2 = plt.subplot2grid((3, 1), (2, 0))

ax1.plot([0, 1], [0, 1], 'k:', label='Perfectly calibrated')
frac_pos, mean_pred = calibration_curve(
    y_true=test_data1['actual_churn'],
    y_prob=test_data1['churn_probability'],
    n_bins=10
)
ax1.plot(mean_pred, frac_pos, 's-', label='RF')
ax2.hist(test_data1['churn_probability'], range=(0, 1), bins=10, color='darkorange', histtype='step', lw=2)
ax1.set_ylabel('Fraction of Positives')
ax1.set_ylim([-0.05, 1.05])
ax1.legend(loc='lower right')
ax1.set_title('Calibration Plot (Reliability Curve)')
ax2.set_xlabel('Mean Predicted Value')
ax2.set_ylabel('Count')
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 8.6 Revenue Forecast Using Predicted Probabilities (Instead of Actuals)

# %%
# Use predicted churn probability instead of binary churn outcome
test_data['basecase_revenue_after_churn'] = test_data['basecase_revenue'] * (1 - 0.919 * test_data['churn_probability'])

rev_deltas_prob = pd.Series({
    cutoff: get_rev_delta(test_data, cutoff=cutoff)
    for cutoff in np.arange(0, 1, 0.01)
})
plot_tradeoff(rev_deltas_prob, title='Revenue Delta using Predicted Churn Probability')

# %%
print('='*60)
print('FINAL MODEL SUMMARY')
print('='*60)
print(f'Best Model  : Random Forest')
print(f'AUC Score   : {auc2:.4f}')
print(f'Top Feature : {fi_rf.sort_values("importance",ascending=False).iloc[0]["features"]}')
print('='*60)
print('Notebooks complete. Features saved to data/processed/')


