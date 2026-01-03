#!/usr/bin/env python
# coding: utf-8

# In[17]:


import pandas as pd
import numpy as np


# In[18]:


titanic = pd.read_csv(r"C:\Users\Srilakshmi N Murthy\Desktop\MS 2nd sem\maths\HW1\titanic.csv")


# In[19]:


print(titanic.head())


# In[20]:


age_skewness = titanic['Age'].skew()
age_skewness


# 0.0 → perfectly symmetric
# Positive → right (tail on the right is longer)
# Negative → left (tail on the left is longer)
# Since it has skewness, we calculate median

# In[21]:


median_age = titanic['Age'].median()
median_age


# In[22]:


titanic_imputed= titanic.copy()
titanic_imputed['Age']=titanic_imputed['Age'].fillna(median_age)
missing_after_imputation =titanic_imputed['Age'].isnull().sum()
missing_after_imputation


# # QUESTION 2

# Z-score method

# In[8]:


age = titanic_imputed['Age'].values.astype(float)


# In[23]:


# Compute mean and std
mean_age = np.mean(age)
std_age = np.std(age, ddof=0)  # population std
print(std_age)
# Compute z-scores manually
z_scores = [(x - mean_age) / std_age for x in age]

# Identify outliers
z_outliers_idx = [i for i, z in enumerate(z_scores) if abs(z) > 3]
z_outliers_values = age[z_outliers_idx]

print("Z-score outliers count:", len(z_outliers_idx))


# MAD METHOD

# In[24]:


median_age = np.median(age)
mad_age = np.median(np.abs(age - median_age))

modified_z = [0.6745 * (x - median_age) / mad_age for x in age]
modz_outliers_idx = [i for i, m in enumerate(modified_z) if abs(m) > 3]
modz_outliers_values = age[modz_outliers_idx]

print("Modified Z-score outliers count:", len(modz_outliers_idx))


# IQR METHOD

# In[25]:


q1 = np.percentile(age, 25)
q3 = np.percentile(age, 75)
iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

iqr_outliers_idx = [i for i, x in enumerate(age) if x < lower_bound or x > upper_bound]
iqr_outliers_values = age[iqr_outliers_idx]

print("IQR outliers count:", len(iqr_outliers_idx))


# # QUESTION 3

# Z-score method: Uses mean and standard deviation. Sensitive to outliers and assumes normal distribution. 
# Works best if data is symmetric and bell-shaped.
# 
# Modified Z-score method: Uses median and MAD, making it robust to skewness and outliers. 
# Works better for non-normal distributions.
# 
# IQR method: Uses quartiles and IQR. Simple and robust, widely used in descriptive statistics.
# Works well for moderate skewness.
# Therefore IQR is the most appropriate for the Titanic dataset’s Age variable.

# In[26]:



cleaned_data = titanic_imputed[
    (titanic_imputed['Age'] >= lower_bound) &
    (titanic_imputed['Age'] <= upper_bound)
].copy()

print("Original rows:", len(titanic_imputed))
print("Rows after removing Age outliers:", len(cleaned_data))


# # QUESTION 4

# In[27]:


import matplotlib.pyplot as plt
import seaborn as sns  # optional, makes boxplots look nicer

# Side-by-side boxplots of Fare for survivors vs non-survivors
plt.figure(figsize=(8,6))
sns.boxplot(x='Survived', y='Fare', data=cleaned_data)
plt.xticks([0, 1], ['Non-Survivors (0)', 'Survivors (1)'])
plt.title('Fare Distribution: Survivors vs Non-Survivors')
plt.ylabel('Fare')
plt.xlabel('Survival Status')
plt.show()


# In[28]:


# Grouped five-number summary
grouped = cleaned_data.groupby('Survived')['Fare']

summary = grouped.describe(percentiles=[0.25, 0.5, 0.75])[['min','25%','50%','75%','max']]
print(summary)


# median fares: survivors typically paid higher fares than non-survivors.
# spread (Q1 to Q3): survivors may have more variation (especially upper outliers).
# max fares: survivors show higher extreme fares (first-class tickets).
# 
# Survivors have a higher median fare compared to non-survivors, indicating higher-class passengers were more likely to survive. The upper quartile and maximum fares for survivors are also much higher, showing a long upper tail of expensive tickets. Non-survivors cluster at lower fares with fewer extreme values.

# # QUESTION 5

# In[29]:


import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))
plt.scatter(cleaned_data['Age'], cleaned_data['Fare'], alpha=0.6)
plt.title('Scatter Plot of Age vs Fare')
plt.xlabel('Age')
plt.ylabel('Fare')
plt.grid(True)
plt.show()


# # QUESTION 6

# In[30]:


import numpy as np

# Extract variables
x = cleaned_data['Age'].values
y = cleaned_data['Fare'].values

# Compute means
x_mean = np.sum(x) / len(x)
y_mean = np.sum(y) / len(y)

# Compute numerator and denominators step by step
num = np.sum((x - x_mean) * (y - y_mean))
den_x = np.sqrt(np.sum((x - x_mean)**2))
den_y = np.sqrt(np.sum((y - y_mean)**2))

r = num / (den_x * den_y)

print("Manual Pearson correlation coefficient (Age vs Fare):", r)


# Positive → as Age increases, Fare tends to increase.
# Negative → as Age increases, Fare tends to decrease.
# |r| < 0.3 → weak correlation
# 0.3–0.6 → moderate correlation
# 0.6 → strong correlation
# 
# Given Titanic’s context, Age and Fare are usually weakly correlated (older people don’t necessarily pay higher fares — class matters more). The correlation between Age and Fare is approximately +0.10, indicating a very weak positive relationship. This means Age and Fare are essentially independent for Titanic passengers.

# # QUESTION 7

# In[31]:


import numpy as np

# Extract variables (Pclass and Fare)
x = cleaned_data['Pclass'].values
y = cleaned_data['Fare'].values

n = len(x)
concordant = 0
discordant = 0
ties_x = 0
ties_y = 0

for i in range(n-1):
    for j in range(i+1, n):
        dx = x[i] - x[j]
        dy = y[i] - y[j]
        
        if dx == 0 or dy == 0:
            # tie in either variable
            if dx == 0:
                ties_x += 1
            if dy == 0:
                ties_y += 1
        else:
            if dx * dy > 0:
                concordant += 1
            elif dx * dy < 0:
                discordant += 1

# Total pairs
total_pairs = n*(n-1)//2

tau = (concordant - discordant) / total_pairs

print("Concordant pairs:", concordant)
print("Discordant pairs:", discordant)
print("Total pairs:", total_pairs)
print("Kendall's tau (Pclass vs Fare):", tau)


# Negative → as Pclass increases (towards 3), Fare decreases.
# Positive → as Pclass increases, Fare increases.
# |τ| < 0.3 → weak association
# 0.3–0.6 → moderate association
# 0.6 → strong association
# 
# So τ = –0.43 correctly reflects a moderate-to-strong negative relationship.
# Kendall’s tau between Passenger Class and Fare is approximately −0.43, indicating a moderate negative relationship. This shows that as the passenger class number increases (toward lower classes), the fare decreases — higher-class passengers paid more on average.

# # QUESTION 8

# In[32]:


import numpy as np

# Extract variables
age_vals = cleaned_data['Age'].values
fare_vals = cleaned_data['Fare'].values

# ----- Age -----
n_age = len(age_vals)
age_mean = np.sum(age_vals) / n_age
age_var = np.sum((age_vals - age_mean)**2) / (n_age - 1)   # sample variance
age_std = age_var ** 0.5

# ----- Fare -----
n_fare = len(fare_vals)
fare_mean = np.sum(fare_vals) / n_fare
fare_var = np.sum((fare_vals - fare_mean)**2) / (n_fare - 1)
fare_std = fare_var ** 0.5

print("Age mean:", age_mean)
print("Age std dev:", age_std)
print("Fare mean:", fare_mean)
print("Fare std dev:", fare_std)


# # QUESTION 9

# In[33]:


# Using the mean and std you computed previously:
age_lower = age_mean - age_std
age_upper = age_mean + age_std
fare_lower = fare_mean - fare_std
fare_upper = fare_mean + fare_std

# Count how many values fall within the range
age_within = np.sum((age_vals >= age_lower) & (age_vals <= age_upper))
fare_within = np.sum((fare_vals >= fare_lower) & (fare_vals <= fare_upper))

age_percentage = (age_within / len(age_vals)) * 100
fare_percentage = (fare_within / len(fare_vals)) * 100

print("Percentage of Age within μ±σ:", age_percentage)
print("Percentage of Fare within μ±σ:", fare_percentage)


# # QUESTION 10

# In[34]:


import numpy as np
import matplotlib.pyplot as plt

quant_vars = ['Age', 'Fare', 'SibSp', 'Parch']

variances = {}
for col in quant_vars:
    vals = cleaned_data[col].values
    mean_val = np.sum(vals)/len(vals)
    var_val = np.sum((vals - mean_val)**2)/(len(vals)-1)  # sample variance
    variances[col] = var_val

# Sort variables by variance descending
variances_sorted = dict(sorted(variances.items(), key=lambda item: item[1], reverse=True))
print("Variances ranked:", variances_sorted)


# In[35]:


plt.figure(figsize=(8,6))
plt.bar(variances_sorted.keys(), variances_sorted.values(), color='skyblue')
plt.title('Ranking of Quantitative Variables by Variance')
plt.xlabel('Variables')
plt.ylabel('Variance')
plt.show()


# In[ ]:


The variable with the highest variance contributes the most spread (importance in variability terms).

For Titanic, usually Fare has the highest variance (big spread of ticket prices), then Age, then SibSp/Parch.


# # QUESTION 11

# In[36]:


import numpy as np
import matplotlib.pyplot as plt

quant_vars = ['Age', 'Fare', 'SibSp', 'Parch']

iqr_values = {}
mad_values = {}

for col in quant_vars:
    vals = cleaned_data[col].values.astype(float)
    
    # ----- IQR -----
    q1 = np.percentile(vals, 25)
    q3 = np.percentile(vals, 75)
    iqr = q3 - q1
    iqr_values[col] = iqr
    
    # ----- MAD -----
    median_val = np.median(vals)
    mad = np.median(np.abs(vals - median_val))
    mad_values[col] = mad

# Sort by descending values
iqr_sorted = dict(sorted(iqr_values.items(), key=lambda item: item[1], reverse=True))
mad_sorted = dict(sorted(mad_values.items(), key=lambda item: item[1], reverse=True))

print("IQR ranking:", iqr_sorted)
print("MAD ranking:", mad_sorted)


# In[37]:


# IQR Pareto Chart
plt.figure(figsize=(8,6))
plt.bar(iqr_sorted.keys(), iqr_sorted.values(), color='lightgreen')
plt.title('Ranking of Quantitative Variables by IQR')
plt.xlabel('Variables')
plt.ylabel('IQR (Q3 - Q1)')
plt.show()

# MAD Pareto Chart
plt.figure(figsize=(8,6))
plt.bar(mad_sorted.keys(), mad_sorted.values(), color='salmon')
plt.title('Ranking of Quantitative Variables by MAD')
plt.xlabel('Variables')
plt.ylabel('MAD')
plt.show()


# # QUESTION 12

# In[38]:


import numpy as np
import matplotlib.pyplot as plt

# Convert dictionaries to arrays with same variable order
variables = ['Age', 'Fare', 'SibSp', 'Parch']

variance_vals = [variances[var] for var in variables]
iqr_vals = [iqr_values[var] for var in variables]
mad_vals = [mad_values[var] for var in variables]

x = np.arange(len(variables))  # positions
width = 0.25  # width of each bar

plt.figure(figsize=(10,6))
plt.bar(x - width, variance_vals, width, label='Variance', color='skyblue')
plt.bar(x, iqr_vals, width, label='IQR', color='lightgreen')
plt.bar(x + width, mad_vals, width, label='MAD', color='salmon')

plt.xticks(x, variables)
plt.ylabel('Spread Measure')
plt.title('Side-by-Side Comparison of Variance, IQR, and MAD Rankings')
plt.legend()
plt.show()


# The side-by-side bar chart shows that Fare has the largest spread across all three measures, followed by Age, while SibSp and Parch are relatively low. Variance exaggerates the spread because it is sensitive to extreme outliers. IQR and MAD, which are robust to outliers, show a more stable pattern. For this dataset, where Fare is heavily skewed and Age has a few high values, IQR or MAD provide more reliable rankings of variable importance than variance
