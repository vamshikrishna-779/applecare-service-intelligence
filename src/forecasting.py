import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.graph_objects as go

def forecast_service_cases(df, months_ahead=30):
    trend = df.groupby('year_month').size().reset_index(name='cases')
    trend['month_idx'] = np.arange(len(trend))
    
    if len(trend) < 3:
        return None # Not enough data
        
    X = trend[['month_idx']]
    y = trend['cases']
    
    model = LinearRegression()
    model.fit(X, y)
    
    last_idx = trend['month_idx'].max()
    future_idx = np.arange(last_idx + 1, last_idx + 1 + months_ahead)
    X_future = pd.DataFrame({'month_idx': future_idx})
    
    predictions = model.predict(X_future)
    
    # Create future dates
    last_date = pd.to_datetime(trend['year_month'].iloc[-1])
    future_dates = [last_date + pd.DateOffset(months=i) for i in range(1, months_ahead + 1)]
    future_dates_str = [d.strftime('%Y-%m') for d in future_dates]
    
    # Calculate simple confidence interval based on standard deviation of residuals
    residuals = y - model.predict(X)
    std_dev = np.std(residuals)
    
    lower_bound = predictions - (1.96 * std_dev)
    upper_bound = predictions + (1.96 * std_dev)
    
    # Ensure no negative predictions
    predictions = np.maximum(0, predictions)
    lower_bound = np.maximum(0, lower_bound)
    
    forecast_df = pd.DataFrame({
        'year_month': future_dates_str,
        'predicted_cases': predictions.astype(int),
        'lower_bound': lower_bound.astype(int),
        'upper_bound': upper_bound.astype(int)
    })
    
    return forecast_df, trend

def plot_forecast(trend_df, forecast_df, title='Service Cases Forecast'):
    fig = go.Figure()
    
    # Historical
    fig.add_trace(go.Scatter(
        x=trend_df['year_month'], 
        y=trend_df['cases'],
        mode='lines+markers',
        name='Historical Data',
        line=dict(color='#58a6ff', width=3),
        marker=dict(size=7, color='#79c0ff')
    ))
    
    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast_df['year_month'], 
        y=forecast_df['predicted_cases'],
        mode='lines+markers',
        name='Forecasted Cases',
        line=dict(color='#fca311', width=3, dash='dash'),
        marker=dict(size=7, color='#ffc300')
    ))
    
    # Confidence Interval
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df['year_month'], forecast_df['year_month'][::-1]]),
        y=pd.concat([forecast_df['upper_bound'], forecast_df['lower_bound'][::-1]]),
        fill='toself',
        fillcolor='rgba(252, 163, 17, 0.15)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo="skip",
        showlegend=True,
        name='Expected Range (95% CI)'
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Month',
        yaxis_title='Service Cases',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13,17,23,0.5)',
        hovermode='x unified'
    )
    
    return fig
