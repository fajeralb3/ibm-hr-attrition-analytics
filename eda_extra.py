import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats

df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')
df['Attrition_num'] = df['Attrition'].map({'No': 0, 'Yes': 1})

# 1) Pearson r and p-value of each numerical feature with Attrition
num_cols = df.select_dtypes(include='number').drop(columns=['Attrition_num', 'EmployeeCount',
                              'EmployeeNumber', 'StandardHours']).columns
rows = []
for col in num_cols:
    r, p = stats.pearsonr(df[col], df['Attrition_num'])
    rows.append((col, r, p))
corr_p = (pd.DataFrame(rows, columns=['Feature', 'Pearson_r', 'p_value'])
            .assign(abs_r=lambda t: t.Pearson_r.abs())
            .sort_values('abs_r', ascending=False).drop(columns='abs_r').head(10))
corr_p['Significant (p<0.05)'] = np.where(corr_p.p_value < 0.05, 'Yes', 'No')
print(corr_p.to_string(index=False, float_format=lambda v: f'{v:.4g}'))

# 2) Regression plot: MonthlyIncome vs TotalWorkingYears
r, p = stats.pearsonr(df['TotalWorkingYears'], df['MonthlyIncome'])
plt.figure(figsize=(7, 4.5))
sns.regplot(data=df, x='TotalWorkingYears', y='MonthlyIncome',
            scatter_kws={'alpha': 0.35, 's': 18}, line_kws={'color': 'red'})
plt.title(f'MonthlyIncome vs TotalWorkingYears (r = {r:.3f}, p = {p:.2e})')
plt.tight_layout(); plt.savefig('reg.png', dpi=150); plt.close()

# 3) Categorical drivers: OverTime and JobRole
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={'width_ratios': [1, 2]})
for a, col in zip(ax, ['OverTime', 'JobRole']):
    rate = df.groupby(col)['Attrition_num'].mean().mul(100).sort_values(ascending=False)
    sns.barplot(x=rate.index, y=rate.values, ax=a, color='steelblue')
    a.set_title(f'Attrition rate (%) by {col}'); a.set_ylabel('Attrition rate (%)')
    a.tick_params(axis='x', rotation=45 if col == 'JobRole' else 0)
    for lbl in a.get_xticklabels(): lbl.set_ha('right' if col == 'JobRole' else 'center')
    for i, v in enumerate(rate.values): a.text(i, v + 0.4, f'{v:.1f}', ha='center', fontsize=8)
plt.tight_layout(); plt.savefig('cat.png', dpi=150); plt.close()
for col in ['OverTime', 'JobRole', 'MaritalStatus', 'BusinessTravel']:
    chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(df[col], df['Attrition']))
    print(f'{col}: chi2={chi2:.2f}, dof={dof}, p={p:.3g}')
