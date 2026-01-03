#!/usr/bin/env python
# coding: utf-8

# In[ ]:


QUESTION A


# In[6]:


import pandas as pd
import numpy as np
from scipy import stats

# Step 1: Load the dataset directly from the UCI URL
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(url)
serum_creatinine = df['serum_creatinine'].values

# Step 2: Compute sample statistics
mean = np.mean(serum_creatinine)
std = np.std(serum_creatinine, ddof=1)
n = len(serum_creatinine)
se = std / np.sqrt(n)

print(f"Sample mean: {mean:.4f}")
print(f"Sample standard deviation: {std:.4f}")
print(f"Sample size: {n}")
print(f"Standard error: {se:.4f}")

# Step 3: Confidence intervals
conf_levels = [0.90, 0.95, 0.99]

for cl in conf_levels:
    t_crit = stats.t.ppf((1 + cl) / 2, n-1)
    margin = t_crit * se
    lower = mean - margin
    upper = mean + margin
    print(f"{int(cl*100)}% Confidence Interval: ({lower:.4f}, {upper:.4f})")


# In[ ]:


QUESTION B


# In[7]:


import pandas as pd

# Direct download link for the CSV on UCI repository
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"

# Read the CSV directly into a pandas DataFrame
df = pd.read_csv(url)

# Preview the data
print(df.head())


# In[8]:


import numpy as np

serum_creatinine = df['serum_creatinine'].values  # This is what you use in the earlier code

# Example: Calculate mean
mean = np.mean(serum_creatinine)
print(f"Mean serum creatinine: {mean:.3f}")

# You can now plug 'serum_creatinine' into the confidence interval code provided previously.


# In[11]:


import numpy as np
import pandas as pd

# Step 1: Load the data
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(url)
serum_creatinine = df['serum_creatinine'].values

# Step 2: Bootstrapping function
def bootstrap_ci(data, B=1000, confidence=0.99):
    np.random.seed(0)
    n = len(data)
    means = []
    for _ in range(B):
        sample = np.random.choice(data, size=n, replace=True)
        means.append(np.mean(sample))
    lower = np.percentile(means, (1-confidence)/2 * 100)
    upper = np.percentile(means, (1+confidence)/2 * 100)
    return lower, upper


# Calculate with B=200, 1000, and 2000
ci_200 = bootstrap_ci(serum_creatinine, B=200, confidence=0.99)
ci_1000 = bootstrap_ci(serum_creatinine, B=1000, confidence=0.99)
ci_2000 = bootstrap_ci(serum_creatinine, B=2000, confidence=0.99)

print(f"99% CI with 200 resamples: {ci_200}")
print(f"99% CI with 1000 resamples: {ci_1000}")
print(f"99% CI with 2000 resamples: {ci_2000}")


# This prints the 99% confidence interval for each number of resamples.
# 
# Compare the result of with 1,000 bootstraps to the analytic (t-based) interval from part (a): the intervals should be similar.
# 
# As you increase B from 200 to 2,000, the interval should become more stable (differences shrink with higher B).
# 
# If the results change very little between 1,000 and 2,000 resamples, that shows the interval is stable and sufficient resampling has been done.

# In[ ]:





# In[ ]:


QUESTION C


# In[13]:


import pandas as pd
import numpy as np
from scipy import stats

# Load dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(url)

# Calculate sample proportion and size
anemia = df['anaemia'].values
n = len(anemia)
num_with_anemia = np.sum(anemia)
# Sample proportion
p_hat = num_with_anemia / n

# Critical value for 95% confidence
z_crit = stats.norm.ppf(0.975)  # 1.96

# Standard error
se = np.sqrt(p_hat * (1-p_hat) / n)

# Confidence interval
lower = p_hat - z_crit * se
upper = p_hat + z_crit * se

print(f"Sample proportion with anemia: {p_hat:.3f}")
print(f"95% Confidence Interval: ({lower:.3f}, {upper:.3f})")

# Conclusion
if lower > 0.5:
    print("It is reasonable to conclude that more than 50% of patients have anemia.")
else:
    print("It is NOT reasonable to conclude that more than 50% of patients have anemia.")


# In[ ]:


QUESTION D


# In[14]:


import pandas as pd
import numpy as np

# Load the dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(url)
diabetes = df['diabetes'].values

# Bootstrapping
np.random.seed(0)
n = len(diabetes)
B = 1000
boot_props = []
for _ in range(B):
    sample = np.random.choice(diabetes, size=n, replace=True)
    boot_props.append(np.mean(sample))
lower = np.percentile(boot_props, 2.5)
upper = np.percentile(boot_props, 97.5)
print(f"95% Bootstrap CI for diabetes proportion: ({lower:.3f}, {upper:.3f})")


# In[ ]:


QUESTION E


# In[15]:


import pandas as pd
from scipy import stats

# Load the dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(url)
cpk = df['creatinine_phosphokinase'].values

# One-sample t-test
t_stat, p_value = stats.ttest_1samp(cpk, 250)

print(f"t-statistic: {t_stat:.3f}")
print(f"p-value: {p_value:.3f}")

alpha = 0.05  # Significance level

if p_value < alpha:
    print("Reject the null hypothesis: The average CPK level is significantly different from 250 mcg/L.")
else:
    print("Fail to reject the null hypothesis: There is no significant difference from 250 mcg/L.")


# In[ ]:


QUESTION F


# In[16]:


import pandas as pd
from scipy import stats

# Load the dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(url)

# Split serum sodium by DEATH_EVENT
sodium_dead = df[df['DEATH_EVENT'] == 1]['serum_sodium'].values
sodium_alive = df[df['DEATH_EVENT'] == 0]['serum_sodium'].values

# Two-sample t-test
t_stat, p_value = stats.ttest_ind(sodium_dead, sodium_alive, equal_var=False)

print(f"t-statistic: {t_stat:.3f}")
print(f"p-value: {p_value:.3f}")

alpha = 0.05  # Significance level

if p_value < alpha:
    print("Reject the null hypothesis: There is a significant difference in mean serum sodium levels between the two groups.")
else:
    print("Fail to reject the null hypothesis: There is no significant difference in mean serum sodium levels between the two groups.")


# In[ ]:


QUESTION G


# In[17]:


import pandas as pd
from scipy import stats

# Load the dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(url)

# Split CPK by high blood pressure status
cpk_highbp = df[df['high_blood_pressure'] == 1]['creatinine_phosphokinase'].values
cpk_nobp = df[df['high_blood_pressure'] == 0]['creatinine_phosphokinase'].values

# Two-sample t-test
t_stat, p_value = stats.ttest_ind(cpk_highbp, cpk_nobp, equal_var=False)

print(f"t-statistic: {t_stat:.3f}")
print(f"p-value: {p_value:.3f}")

alpha = 0.05  # Significance level

if p_value < alpha:
    print("Reject the null hypothesis: There is a significant difference in mean CPK levels between patients with and without high blood pressure.")
else:
    print("Fail to reject the null hypothesis: There is no significant difference in mean CPK levels between patients with and without high blood pressure.")


# In[ ]:


QUESTION H


# In[20]:


import pandas as pd
from statsmodels.stats.proportion import proportions_ztest

# Load the dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(url)
smokers = df['smoking'].values

# Count smokers
n = len(smokers)
n_smokers = sum(smokers)

# One-sample z-test for proportion
stat, p_value = proportions_ztest(count=n_smokers, nobs=n, value=0.5, alternative='larger')

print(f"z-statistic: {stat:.3f}")
print(f"p-value: {p_value:.3f}")

alpha = 0.05  # Significance level

if p_value < alpha:
    print("Reject the null hypothesis: The proportion of smokers is significantly higher than non-smokers.")
else:
    print("Fail to reject the null hypothesis: There is no evidence that the proportion of smokers is higher than non-smokers.")


# In[ ]:


QUESTION I


# In[21]:


import pandas as pd
from scipy.stats import chi2_contingency

# Load the dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(url)

# Create contingency table
table = pd.crosstab(df['high_blood_pressure'], df['DEATH_EVENT'])

# Chi-square test
chi2, p, dof, expected = chi2_contingency(table)

print(f"Chi-square statistic: {chi2:.3f}")
print(f"p-value: {p:.3f}")

alpha = 0.05  # Significance level

if p < alpha:
    print("Reject the null hypothesis: There is a statistically significant association between high blood pressure and mortality outcome.")
else:
    print("Fail to reject the null hypothesis: There is no statistically significant association between high blood pressure and mortality outcome.")


# In[ ]:




