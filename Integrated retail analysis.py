import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from math import sqrt

DataSet  = "sales data-set.csv"
dataset = r"/Users/abhillaahsh/Downloads/Integrated retail analysis for store/sales data-set.csv"
sales_csv = pd.read_csv(DataSet)
print(sales_csv)


DataSet  = "Features data set.csv"
dataset = r"'/Users/abhillaahsh/Downloads/Integrated retail analysis for store/Features data set.csv'"
features_csv = pd.read_csv(DataSet)
print(features_csv)

DataSet  = "stores data-set.csv"
dataset = r"'/Users/abhillaahsh/Downloads/Integrated retail analysis for store/stores data-set.csv'"
stores_csv = pd.read_csv(DataSet)
print(stores_csv)

# Convert 'Date' columns to datetime objects

sales_csv['Date'] = pd.to_datetime(sales_csv['Date'], format='%d/%m/%Y')
features_csv['Date'] = pd.to_datetime(features_csv['Date'], format='%d/%m/%Y')

# Handle Missing Values in MarkDowns
markdown_cols = ['MarkDown1', 'MarkDown2','MarkDown3', 'MarkDown4', 'MarkDown5']
features_csv[markdown_cols] = features_csv[markdown_cols].fillna(0)

# Merge sales and features data
merged_csv = pd.merge(sales_csv, features_csv, on=['Store', 'Date', 'IsHoliday'], how='left')

# Display the first few rows of the merged dataframe
print(merged_csv.head())
print(merged_csv.info())

# --- Descriptive Statistics ---
print(merged_csv['Weekly_Sales'].describe())

# --- Sales Trends over Time ---
# Overall sales trend
weekly_sales_overall = merged_csv.groupby('Date')['Weekly_Sales'].sum()
weekly_sales_overall.plot(figsize=(12, 6), title='Overall Weekly Sales Over Time')
plt.show()

# Sales by store (example for Store 1)
store1_sales = merged_csv[merged_csv['Store'] == 1].groupby('Date')['Weekly_Sales'].sum()
store1_sales.plot(figsize=(12, 6), title='Store 1 Weekly Sales Over Time')
plt.show()

# --- Impact of Holidays ---
holiday_sales = merged_csv.groupby('IsHoliday')['Weekly_Sales'].mean()
print(holiday_sales) 
# Compare average sales on holiday vs non-holiday weeks
sns.boxplot(x='IsHoliday', y='Weekly_Sales', data=merged_csv)
plt.title('Weekly Sales: Holiday vs. Non-Holiday')
plt.show()

# --- Correlation Analysis ---
# Select numerical features for correlation analysis
numerical_features = ['Weekly_Sales', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment'] + markdown_cols
correlation_matrix = merged_csv[numerical_features].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Numerical Features')
plt.show()

# --- Impact of Markdowns (once they appear in the data) ---
# Example: Plot sales vs MarkDown1
plt.figure(figsize=(10, 6))
sns.scatterplot(x='MarkDown1', y='Weekly_Sales', data=merged_csv[merged_csv['MarkDown1'] > 0])
plt.title('Weekly Sales vs. MarkDown1 (when active)')
plt.xlabel('MarkDown1')
plt.ylabel('Weekly Sales')
plt.show()

# Extract time-based features
merged_csv['Year'] = merged_csv['Date'].dt.year
merged_csv['Month'] = merged_csv['Date'].dt.month
merged_csv['WeekOfYear'] = merged_csv['Date'].dt.isocalendar().week.astype(int)
# merged_df['DayOfWeek'] = merged_df['Date'].dt.dayofweek # if daily data were available

# Example: Create a feature for total markdown
merged_csv['TotalMarkDown'] = merged_csv[markdown_cols].sum(axis=1)

# Example: Lag features (e.g., sales from the previous week)
# This requires careful sorting by Store, Dept, and Date
merged_csv = merged_csv.sort_values(by=['Store', 'Dept', 'Date'])
merged_csv['Lagged_Weekly_Sales_1wk'] = merged_csv.groupby(['Store', 'Dept'])['Weekly_Sales'].shift(1)

print("Merged Data with New Features Head:")
print(merged_csv.head())


# --- Example: Predicting Weekly Sales using Regression ---
# Define features (X) and target (y)
# Ensure all NAs are handled 
final_csv = merged_csv.dropna() 

feature_cols = ['Store', 'Dept', 'Year', 'Month', 'WeekOfYear', 'IsHoliday',
                 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment',
                 'MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5',
                 'Lagged_Weekly_Sales_1wk'] 
X = final_csv[feature_cols]
y = final_csv['Weekly_Sales']

# Convert categorical features (like Store, Dept) to numerical using one-hot encoding or label encoding
X = pd.get_dummies ( X, columns=['Store', 'Dept'], drop_first=True)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train a model 
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
rmse = sqrt(mean_squared_error(y_test, y_pred ))
r2 = r2_score(y_test, y_pred)
print(f"RMSE: {rmse:.4f}")
print(f"R-squared: {r2:.4f}")

# Feature Importance (for Random Forest)
importances = model.feature_importances_
feature_importance_df = pd.DataFrame({'feature': X_train.columns, 'importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)
print(feature_importance_df)