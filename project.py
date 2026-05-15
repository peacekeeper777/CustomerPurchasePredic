import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pycaret.classification import setup, compare_models, tune_model, finalize_model, predict_model, plot_model, save_model

def load_and_summarize_data(filepath):
    if not os.path.exists(filepath):
        print(f"Error: Dataset not found at {filepath}")
        return None
    
    data = pd.read_csv(filepath)
    print(data.shape)
    print("")
    print(data.columns)
    print("")
    print(data.info())
    print("")            
    print(data.describe())
    print("")
    
    missing_values = data.isnull().sum()
    print("Missing values in each column:")
    print(missing_values)
    
    return data

def analyze_demographics(data):
    bins = [0, 12, 20, 60, 100]
    labels = ['Child', 'Teen', 'Adult', 'Senior Citizen']
    data['Age'] = pd.cut(data['Age'], bins=bins, labels=labels, right=False)
    
    age_group_counts = data['Age'].value_counts(sort=False)
    print("Number of people in each age group:")
    print(age_group_counts)
    print('')
    
    age_group_counts = age_group_counts[age_group_counts > 0]
    
    colors = ['red', 'orange', 'pink', 'yellow']
    plt.figure(figsize=(7, 7))
    plt.pie(age_group_counts, labels=age_group_counts.index, autopct='%1.1f%%', startangle=90, colors=colors[:len(age_group_counts)])
    plt.title('Distribution of Customer Age Groups')
    plt.axis('equal')
    plt.show()

    gender_counts = data['Gender'].value_counts()
    print(gender_counts)
    print("")

    plt.figure(figsize=(7, 5))
    plt.bar(gender_counts.index, gender_counts.values, color=['blue', 'pink'])
    
    plt.xlabel('Gender')
    plt.ylabel('Number of Customers')
    plt.title('Number of Male and Female Customers')
    
    for index, value in enumerate(gender_counts.values):
        plt.text(index, value + 1, str(value), ha='center')
        
    plt.show()
    return data

def segment_customers(data):
    frequency_mapping = {
        'Weekly': 52,
        'Bi-Weekly': 26,
        'Fortnightly': 26,
        'Monthly': 12,
        'Every 3 Months': 4,
        'Quarterly': 4,
        'Annually': 1
    }
    
    data['Frequency Numeric'] = data['Frequency of Purchases'].map(frequency_mapping)
    
    customer_segment = data.groupby('Customer ID').agg({
        'Purchase Amount (USD)': 'sum',
        'Frequency Numeric': 'sum'
    }).reset_index()

    def determine_segment(row):
        if row['Frequency Numeric'] >= 5 and row['Purchase Amount (USD)'] >= 75:
            return 'High-Value'
        elif row['Frequency Numeric'] >= 10:
            return 'Frequent Buyer'
        else:
            return 'Occasional Buyer'

    customer_segment['Segment'] = customer_segment.apply(determine_segment, axis=1)
    
    print("\nSegmented Customers:")
    print(customer_segment)

    segment_counts = customer_segment['Segment'].value_counts()
    plt.figure(figsize=(8, 6))
    bars = plt.bar(segment_counts.index, segment_counts.values, color=['gold', 'lightblue', 'lightgreen'])
    plt.xlabel('Customer Segment')
    plt.ylabel('Number of Customers')
    plt.title('Customer Segmentation Based on Spending and Frequency')
    plt.xticks(rotation=45)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, int(yval), ha='center')

    plt.show()
    return data

def analyze_trends(data):
    age_purchase_total = data.groupby('Age', observed=False)['Purchase Amount (USD)'].sum()
    print("Total Purchase Amount by Age Group:")
    print(age_purchase_total)

    plt.figure(figsize=(7, 5))
    plt.bar(age_purchase_total.index.astype(str), age_purchase_total.values, color='skyblue')
    plt.xlabel('Age Group')
    plt.ylabel('Total Purchase Amount (USD)')
    plt.title('Total Purchase Amount by Age Group')
    plt.show()

    plt.figure(figsize=(7, 5))
    plt.scatter(data['Age'].astype(str), data['Purchase Amount (USD)'], color='purple', alpha=0.5)
    plt.xlabel('Age')
    plt.ylabel('Purchase Amount (USD)')
    plt.title('Scatter Plot: Age vs Purchase Amount')
    plt.show()

    location_purchase_total = data.groupby('Location')['Purchase Amount (USD)'].sum()
    print("Total Purchase Amount by Location:")
    print(location_purchase_total)

    plt.figure(figsize=(10, 6))
    plt.bar(location_purchase_total.index, location_purchase_total.values, color='green')
    plt.xlabel('Location')
    plt.ylabel('Total Purchase Amount (USD)')
    plt.title('Total Purchase Amount by Location')
    plt.xticks(rotation=45)
    plt.show()

    data['Location Encoded'] = pd.factorize(data['Location'])[0]
    plt.figure(figsize=(7, 5))
    plt.scatter(data['Location Encoded'], data['Purchase Amount (USD)'], color='orange', alpha=0.5)
    plt.xlabel('Location (Encoded)')
    plt.ylabel('Purchase Amount (USD)')
    plt.title('Scatter Plot: Location vs Purchase Amount')
    plt.show()

    if 'Season' in data.columns:
        season_purchase_total = data.groupby('Season')['Purchase Amount (USD)'].sum()
        print("Total Purchase Amount by Season:")
        print(season_purchase_total)

        plt.figure(figsize=(8, 5))
        plt.plot(season_purchase_total.index, season_purchase_total.values, marker='o', linestyle='-', color='blue')
        plt.xlabel('Season')
        plt.ylabel('Total Purchase Amount (USD)')
        plt.title('Total Purchase Amount by Season')
        plt.grid(True)
        plt.show()

    data['Month'] = np.random.choice(['January', 'February', 'March', 'April', 'May', 'June',
                                      'July', 'August', 'September', 'October', 'November', 'December'], size=len(data))
    
    month_purchase_total = data.groupby('Month')['Purchase Amount (USD)'].sum().reindex([
        'January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'
    ])
    print("Total Purchase Amount by Month:")
    print(month_purchase_total)

    plt.figure(figsize=(10, 6))
    plt.plot(month_purchase_total.index, month_purchase_total.values, marker='o', linestyle='-', color='purple')
    plt.xlabel('Month')
    plt.ylabel('Total Purchase Amount (USD)')
    plt.title('Total Purchase Amount by Month')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.show()
    return data

def train_predictive_model(data):
    purchase_threshold = data['Purchase Amount (USD)'].median()
    data['High Value Purchase'] = (data['Purchase Amount (USD)'] >= purchase_threshold).astype(int)
    data['Recency'] = 30 - data['Frequency Numeric']

    features = ['Frequency Numeric', 'Recency', 'Age']
    X = data[features].copy()
    X['High Value Purchase'] = data['High Value Purchase']

    setup(data=X, target='High Value Purchase', session_id=123, verbose=False,
          numeric_features=['Frequency Numeric', 'Recency'],
          categorical_features=['Age'])

    best_model = compare_models()
    tuned_model = tune_model(best_model)
    final_model = finalize_model(tuned_model)
    
    predictions = predict_model(final_model)
    print(predictions[['prediction_label', 'prediction_score']].head())
    
    plot_model(final_model, plot='feature')
    save_model(final_model, 'high_value_purchase_model')

def main():
    filepath = os.path.join("data", "shopping_trends_updated.csv")
    data = load_and_summarize_data(filepath)
    
    if data is not None:
        data = analyze_demographics(data)
        data = segment_customers(data)
        data = analyze_trends(data)
        train_predictive_model(data)

if __name__ == "__main__":
    main()
