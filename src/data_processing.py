import os
import pandas as pd
import numpy as np

# Resolve the project root from this file's location (src/data_processing.py → project root)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_CSV = os.path.join(_PROJECT_ROOT, 'data', 'service_notes.csv')

def load_data(filepath=None):
    if filepath is None:
        filepath = _DEFAULT_CSV
    df = pd.read_csv(filepath)
    df['service_date'] = pd.to_datetime(df['service_date'])
    df['year_month'] = df['service_date'].dt.to_period('M').astype(str)
    # Normalize product categories: merge Smartwatch variations into Apple Watch
    if 'product_category' in df.columns:
        df['product_category'] = df['product_category'].astype(str).str.strip()
        df['product_category'] = df['product_category'].replace({
            'Smartwatch': 'Apple Watch',
            'smartwatch': 'Apple Watch',
            'SMARTWATCH': 'Apple Watch'
        })
    return df

def get_kpis(df):
    total_records = len(df)
    unique_products = df['product_category'].nunique()
    top_failure = df['failure_mode'].value_counts().idxmax()
    top_product = df['product_category'].value_counts().idxmax()
    
    return {
        'total_records': total_records,
        'unique_products': unique_products,
        'top_failure': top_failure,
        'top_product': top_product
    }

def filter_data(df, product_category=None, date_range=None):
    filtered = df.copy()
    if product_category and product_category != "All Products":
        filtered = filtered[filtered['product_category'] == product_category]
    if date_range and len(date_range) == 2:
        start_date, end_date = date_range
        filtered = filtered[(filtered['service_date'] >= pd.to_datetime(start_date)) & 
                            (filtered['service_date'] <= pd.to_datetime(end_date))]
    return filtered

def append_record(record_dict, filepath=None):
    if filepath is None:
        filepath = _DEFAULT_CSV
    df_new = pd.DataFrame([record_dict])
    df_new.to_csv(filepath, mode='a', header=False, index=False)

def append_dataframe(df_new, filepath=None):
    if filepath is None:
        filepath = _DEFAULT_CSV
    df_new.to_csv(filepath, mode='a', header=False, index=False)
