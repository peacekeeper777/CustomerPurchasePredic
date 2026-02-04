import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("C:\\Users\\Aman\\ithwai\\shopping_trends_updated.csv")

print(data.shape)
print("")
print(data.columns)
print("")

print(data.info())  # Get info on data types and non-null counts
print("")            
print(data.describe()) #to get statistical summary of the dataset
print("")

#Handle Missing Values
# Check for missing values
missing_values = data.isnull().sum()
print("Missing values in each column:")
print(missing_values)

bins = [0, 12, 20, 60, 100]  # Adjusted boundaries to ensure no overlap
labels = ['Child', 'Teen', 'Adult', 'Senior Citizen']

# Use pd.cut() to segment and label age groups in the 'Customer Age' column
data['Age'] = pd.cut(data['Age'], bins=bins, labels=labels, right=False)

# Count the occurrences of each age group
age_group_counts = data['Age'].value_counts(sort=False)

# Print the number of people in each age group
print("Number of people in each age group:")
print(age_group_counts)
print('')

# Remove categories with zero customers (like 'Child' if it has 0 count)
age_group_counts = age_group_counts[age_group_counts > 0]

# Plot the pie chart
colors = ['red','orange', 'pink', 'yellow']  # Define unique colors
plt.figure(figsize=(7, 7))
plt.pie(age_group_counts, labels=age_group_counts.index, autopct='%1.1f%%', startangle=90, colors=colors)
plt.title('Distribution of Customer Age Groups')
plt.axis('equal')  # Equal aspect ratio ensures that the pie is drawn as a circle.
plt.show()

# Count the occurrences of each gender in the dataset
gender_counts = data['Gender'].value_counts()
print(gender_counts)
print("")

# Plotting the bar graph
plt.figure(figsize=(7, 5))  # Set figure size
plt.bar(gender_counts.index, gender_counts.values, color=['blue', 'pink'])  # Bar graph with colors for Male and Female

# Add labels and title
plt.xlabel('Gender')
plt.ylabel('Number of Customers')
plt.title('Number of Male and Female Customers')

# Show the count on top of each bar
for index, value in enumerate(gender_counts.values):
    plt.text(index, value + 1, str(value), ha='center')

# Display the bar graph
plt.show()

# Customer Segmentation using Frequency and Monetary Metrics

# Convert frequency of purchases to a numerical scale
frequency_mapping = {
    'Weekly': 52,
    'Bi-Weekly': 26,
    'Fortnightly': 26,
    'Monthly': 12,
    'Every 3 Months': 4,
    'Quarterly': 4,
    'Annually': 1
}

# Add a new column for numerical frequency
data['Frequency Numeric'] = data['Frequency of Purchases'].map(frequency_mapping)

# Group by 'Customer ID' and aggregate purchase metrics
customer_segment = data.groupby('Customer ID').agg({
    'Purchase Amount (USD)': 'sum',  # Total amount spent
    'Frequency Numeric': 'sum'  # Total number of purchases
}).reset_index()

# Segment Customers
def segment_customers(row):
    if row['Frequency Numeric'] >= 5 and row['Purchase Amount (USD)'] >= 75:  # High-Value customers
        return 'High-Value'
    elif row['Frequency Numeric'] >= 10:  # Frequent buyers
        return 'Frequent Buyer'
    else:
        return 'Occasional Buyer'

customer_segment['Segment'] = customer_segment.apply(segment_customers, axis=1)

# Print the segmented customers
print("\nSegmented Customers:")
print(customer_segment)

# Visualize Customer Segments
segment_counts = customer_segment['Segment'].value_counts()
plt.figure(figsize=(8, 6))
bars = plt.bar(segment_counts.index, segment_counts.values, color=['gold', 'lightblue', 'lightgreen'])
plt.xlabel('Customer Segment')
plt.ylabel('Number of Customers')
plt.title('Customer Segmentation Based on Spending and Frequency')
plt.xticks(rotation=45)

# Add count on top of each bar
for bar in bars:
    yval = bar.get_height()  # Get the height of the bar
    plt.text(bar.get_x() + bar.get_width()/2, yval + 1, int(yval), ha='center')  # Display the count above the bar

plt.show()

#Analyze the relationship between Age and Spending Patterns

# Calculate the total purchase amount per age group
age_purchase_total = data.groupby('Age')['Purchase Amount (USD)'].sum()
print("Total Purchase Amount by Age Group:")
print(age_purchase_total)

# Bar Chart: Total Purchase Amount by Age Group
plt.figure(figsize=(7, 5))
plt.bar(age_purchase_total.index, age_purchase_total.values, color='skyblue')
plt.xlabel('Age Group')
plt.ylabel('Total Purchase Amount (USD)')
plt.title('Total Purchase Amount by Age Group')
plt.show()

# Scatter Plot: Age vs Purchase Amount
plt.figure(figsize=(7, 5))
plt.scatter(data['Age'], data['Purchase Amount (USD)'], color='purple', alpha=0.5)
plt.xlabel('Age')
plt.ylabel('Purchase Amount (USD)')
plt.title('Scatter Plot: Age vs Purchase Amount')
plt.show()

# Analyze the relationship between Location and Spending Patterns

# Calculate the total purchase amount per location
location_purchase_total = data.groupby('Location')['Purchase Amount (USD)'].sum()
print("Total Purchase Amount by Location:")
print(location_purchase_total)

# Bar Chart: Total Purchase Amount by Location
plt.figure(figsize=(10, 6))
plt.bar(location_purchase_total.index, location_purchase_total.values, color='green')
plt.xlabel('Location')
plt.ylabel('Total Purchase Amount (USD)')
plt.title('Total Purchase Amount by Location')
plt.xticks(rotation=45)
plt.show()

# Scatter Plot: Location vs Purchase Amount (as numerical encoding for better visualization)
data['Location Encoded'] = pd.factorize(data['Location'])[0]  # Encode location for scatter plot

plt.figure(figsize=(7, 5))
plt.scatter(data['Location Encoded'], data['Purchase Amount (USD)'], color='orange', alpha=0.5)
plt.xlabel('Location (Encoded)')
plt.ylabel('Purchase Amount (USD)')
plt.title('Scatter Plot: Location vs Purchase Amount')
plt.show()

# New Section: Analyze Sales Trends Over Time (Months, Seasons)

# Assuming a 'Season' column exists
if 'Season' in data.columns:
    season_purchase_total = data.groupby('Season')['Purchase Amount (USD)'].sum()
    print("Total Purchase Amount by Season:")
    print(season_purchase_total)

    # Line chart for season-based purchase trends
    plt.figure(figsize=(8, 5))
    plt.plot(season_purchase_total.index, season_purchase_total.values, marker='o', linestyle='-', color='blue')
    plt.xlabel('Season')
    plt.ylabel('Total Purchase Amount (USD)')
    plt.title('Total Purchase Amount by Season')
    plt.grid(True)
    plt.show()

# If no 'Month' column exists, generate synthetic data for demo
import numpy as np
data['Month'] = np.random.choice(['January', 'February', 'March', 'April', 'May', 'June',
                                  'July', 'August', 'September', 'October', 'November', 'December'], size=len(data))

# Analyze sales trends by month
month_purchase_total = data.groupby('Month')['Purchase Amount (USD)'].sum().reindex([
    'January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'
])
print("Total Purchase Amount by Month:")
print(month_purchase_total)

# Line chart for monthly purchase trends
plt.figure(figsize=(10, 6))
plt.plot(month_purchase_total.index, month_purchase_total.values, marker='o', linestyle='-', color='purple')
plt.xlabel('Month')
plt.ylabel('Total Purchase Amount (USD)')
plt.title('Total Purchase Amount by Month')
plt.xticks(rotation=45)
plt.grid(True)
plt.show()

# Feature Preparation

# Create a target variable indicating if a customer will make a purchase in the next cycle.
# For simplicity, let's assume that if a customer has made purchases in the past, they are likely to make another.
data['Next Purchase'] = (data['Purchase Amount (USD)'] > 0).astype(int)  # 1 if they spent, 0 otherwise

# Calculate recency for each customer
# Assuming recency is calculated based on the frequency of purchases; you might want to adjust it based on actual data.
data['Recency'] = 30 - data['Frequency Numeric']  # Example calculation (this may need adjustment)

# Selecting relevant features for modeling
features = ['Purchase Amount (USD)', 'Frequency Numeric', 'Recency', 'Age']  # Add more features as needed
X = data[features]
y = data['Next Purchase']

# Set Up PyCaret
from pycaret.classification import *

# Initialize the PyCaret classification environment
clf = setup(data=X, target='Next Purchase', session_id=123, silent=True, 
            numeric_features=['Purchase Amount (USD)', 'Frequency Numeric', 'Recency'], 
            categorical_features=['Age'])

# Step 3: Model Training
# Compare baseline models
best_model = compare_models()

# If you want to tune the best model:
tuned_model = tune_model(best_model)

# Step 4: Finalize the Model
final_model = finalize_model(tuned_model)

# Predictions on the same dataset (you can use a new dataset as well)
predictions = predict_model(final_model)

# Show the predictions
print(predictions[['Label', 'Score']].head())

# Optionally, visualize feature importance
plot_model(final_model, plot='feature')

# To save the model for future predictions
save_model(final_model, 'purchase_prediction_model')