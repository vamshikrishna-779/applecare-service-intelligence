import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

def plot_monthly_trend(df, title='Monthly Service Case Trend'):
    if df.empty:
        trend = pd.DataFrame(columns=['year_month', 'cases'])
    else:
        trend = df.groupby('year_month').size().reset_index(name='cases')
    fig = px.line(trend, x='year_month', y='cases', title=title, 
                  markers=True, template='plotly_dark')
    fig.update_traces(
        line_color='#58a6ff', 
        line_width=3, 
        marker=dict(size=8, color='#79c0ff', symbol='circle', line=dict(width=2, color='#1f6feb')),
        hovertemplate='<b>Month:</b> %{x}<br><b>Cases:</b> %{y:,}<extra></extra>'
    )
    fig.update_layout(
        font=dict(family='Inter, sans-serif', color='#c9d1d9'),
        title_font=dict(size=16, color='#ffffff', family='Inter, sans-serif'),
        xaxis=dict(title='Month', showgrid=True, gridcolor='rgba(255,255,255,0.06)', zeroline=False),
        yaxis=dict(title='Service Cases', showgrid=True, gridcolor='rgba(255,255,255,0.06)', zeroline=False),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13,17,23,0.5)',
        hovermode='x unified',
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_monthly_trend_with_warranty(df, title='Monthly Service Cases by Warranty'):
    if df.empty or 'warranty_status' not in df.columns:
        return plot_monthly_trend(df, title)
    
    trend = df.groupby(['year_month', 'warranty_status']).size().reset_index(name='cases')
    fig = px.line(trend, x='year_month', y='cases', color='warranty_status', title=title, 
                  markers=True, template='plotly_dark',
                  color_discrete_map={'In Warranty': '#3fb950', 'Out of Warranty': '#f85149'})
    fig.update_traces(
        line_width=3, 
        marker=dict(size=8, symbol='circle', line=dict(width=2)),
        hovertemplate='<b>Month:</b> %{x}<br><b>Cases:</b> %{y:,}<extra></extra>'
    )
    fig.update_layout(
        font=dict(family='Inter, sans-serif', color='#c9d1d9'),
        title_font=dict(size=16, color='#ffffff', family='Inter, sans-serif'),
        xaxis=dict(title='Month', showgrid=True, gridcolor='rgba(255,255,255,0.06)', zeroline=False),
        yaxis=dict(title='Service Cases', showgrid=True, gridcolor='rgba(255,255,255,0.06)', zeroline=False),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13,17,23,0.5)',
        hovermode='x unified',
        margin=dict(l=40, r=40, t=50, b=40),
        legend_title_text='Warranty Status'
    )
    return fig

def plot_failure_distribution(df):
    dist = df['failure_mode'].value_counts().reset_index()
    dist.columns = ['Failure Mode', 'Count']
    fig = px.pie(dist, values='Count', names='Failure Mode', title='Failure Mode Distribution',
                 hole=0.4, template='plotly_dark',
                 color_discrete_sequence=['#58a6ff', '#1f6feb', '#3fb950', '#d29922', '#f85149', '#a371f7'])
    fig.update_traces(
        textposition='inside', 
        textinfo='percent+label',
        hovertemplate='<b>%{label}</b><br>Count: %{value:,}<br>Percentage: %{percent}<extra></extra>'
    )
    fig.update_layout(
        font=dict(family='Inter, sans-serif', color='#c9d1d9'),
        title_font=dict(size=16, color='#ffffff', family='Inter, sans-serif'),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13,17,23,0)',
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig

def plot_warranty_distribution(df):
    if 'warranty_status' not in df.columns:
        return None
    dist = df['warranty_status'].value_counts().reset_index()
    dist.columns = ['Warranty Status', 'Count']
    fig = px.pie(dist, values='Count', names='Warranty Status', title='Warranty Status',
                 hole=0.4, template='plotly_dark',
                 color_discrete_sequence=['#3fb950', '#f85149'])
    fig.update_traces(
        textposition='inside', 
        textinfo='percent+label',
        hovertemplate='<b>%{label}</b><br>Count: %{value:,}<br>Percentage: %{percent}<extra></extra>'
    )
    fig.update_layout(
        font=dict(family='Inter, sans-serif', color='#c9d1d9'),
        title_font=dict(size=16, color='#ffffff', family='Inter, sans-serif'),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13,17,23,0)',
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig


def plot_top_failures_horizontal(df):
    dist = df['failure_mode'].value_counts().head(10).reset_index()
    dist.columns = ['Failure Mode', 'Count']
    fig = px.bar(dist, x='Count', y='Failure Mode', orientation='h', 
                 title='Top Failure Modes', template='plotly_dark',
                 color='Count', color_continuous_scale=['#1f6feb', '#58a6ff'])
    fig.update_traces(
        hovertemplate='<b>%{y}</b><br>Cases: %{x:,}<extra></extra>'
    )
    fig.update_layout(
        font=dict(family='Inter, sans-serif', color='#c9d1d9'),
        title_font=dict(size=16, color='#ffffff', family='Inter, sans-serif'),
        xaxis=dict(title='Cases', showgrid=True, gridcolor='rgba(255,255,255,0.06)', zeroline=False),
        yaxis=dict(title='', categoryorder='total ascending', showgrid=False),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13,17,23,0.5)',
        coloraxis_showscale=False,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def get_product_intelligence(df):
    prod_stats = df.groupby('product_category').agg({
        'record_id': 'count',
        'failure_mode': lambda x: x.value_counts().idxmax()
    }).reset_index()
    prod_stats.columns = ['Product', 'Cases', 'Top Failure']
    prod_stats['Failure Rate'] = (prod_stats['Cases'] / len(df) * 100).round(1).astype(str) + '%'
    
    # Simple trend calculation (last 3 months vs previous 3 months)
    recent_months = sorted(df['year_month'].unique())[-3:]
    previous_months = sorted(df['year_month'].unique())[-6:-3]
    
    def calc_trend(product):
        recent_cases = df[(df['product_category'] == product) & (df['year_month'].isin(recent_months))].shape[0]
        prev_cases = df[(df['product_category'] == product) & (df['year_month'].isin(previous_months))].shape[0]
        if prev_cases == 0: return 'Stable'
        change = (recent_cases - prev_cases) / prev_cases
        if change > 0.1: return 'Increasing'
        elif change < -0.1: return 'Decreasing'
        return 'Stable'
        
    prod_stats['Trend'] = prod_stats['Product'].apply(calc_trend)
    prod_stats['Risk/Attention Status'] = prod_stats['Trend'].apply(lambda x: 'Attention' if x == 'Increasing' else 'Normal')
    
    return prod_stats

def get_single_product_details(df, product):
    p_df = df[df['product_category'] == product]
    if p_df.empty:
        return None
    
    cases = len(p_df)
    total_dataset_cases = len(df)
    failure_rate = (cases / total_dataset_cases * 100) if total_dataset_cases > 0 else 0.0
    top_failure = p_df['failure_mode'].value_counts().idxmax() if not p_df.empty else "N/A"
    top_failure_count = p_df[p_df['failure_mode'] == top_failure].shape[0] if top_failure != "N/A" else 0
    top_failure_pct = (top_failure_count / cases * 100) if cases > 0 else 0.0
    
    recent_months = sorted(df['year_month'].unique())[-3:] if 'year_month' in df.columns else []
    previous_months = sorted(df['year_month'].unique())[-6:-3] if 'year_month' in df.columns else []
    
    recent_cases = p_df[p_df['year_month'].isin(recent_months)].shape[0] if recent_months else 0
    prev_cases = p_df[p_df['year_month'].isin(previous_months)].shape[0] if previous_months else 0
    
    if prev_cases == 0:
        trend = 'Stable'
    else:
        change = (recent_cases - prev_cases) / prev_cases
        if change > 0.1:
            trend = 'Increasing'
        elif change < -0.1:
            trend = 'Decreasing'
        else:
            trend = 'Stable'
            
    risk_status = 'Attention' if trend == 'Increasing' else 'Normal'
    
    insight = f"{top_failure} is the dominant recorded failure mode for {product}, accounting for {top_failure_count:,} cases ({top_failure_pct:.1f}% of {product} service volume), based on the service records."
    
    return {
        'product': product,
        'cases': cases,
        'failure_rate': failure_rate,
        'top_failure': top_failure,
        'top_failure_count': top_failure_count,
        'top_failure_pct': top_failure_pct,
        'trend': trend,
        'risk_status': risk_status,
        'insight': insight,
        'product_df': p_df
    }


def detect_anomalies(df):
    # Lightweight anomaly detection: flag failure modes that spiked >30% over expected monthly average
    monthly_mode = df.groupby(['year_month', 'failure_mode', 'product_category']).size().reset_index(name='cases')
    
    if monthly_mode.empty:
        return []

    latest_month = sorted(df['year_month'].unique())[-1]
    latest_data = monthly_mode[monthly_mode['year_month'] == latest_month]
    hist_data = monthly_mode[monthly_mode['year_month'] != latest_month].groupby(['failure_mode', 'product_category'])['cases'].mean().reset_index(name='expected')
    
    merged = pd.merge(latest_data, hist_data, on=['failure_mode', 'product_category'])
    merged['diff_pct'] = ((merged['cases'] - merged['expected']) / merged['expected'] * 100).fillna(0)
    
    anomalies = merged[merged['diff_pct'] > 30].to_dict('records')
    return anomalies

def plot_model_comparison(p_df):
    if p_df.empty or 'product_model' not in p_df.columns:
        return None
        
    model_stats = p_df.groupby('product_model').agg(
        Cases=('record_id', 'count'),
        Top_Failure=('failure_mode', lambda x: x.value_counts().idxmax() if not x.empty else "N/A")
    ).reset_index()
    
    # Sort by number of cases to display nicely
    model_stats = model_stats.sort_values(by='Cases', ascending=False)
    
    fig = px.bar(
        model_stats, 
        x='Cases', 
        y='product_model', 
        orientation='h', 
        title='Model Service Case Comparison', 
        template='plotly_dark',
        color='Cases', 
        color_continuous_scale=['#1f6feb', '#58a6ff'],
        text='Top_Failure'
    )
    
    fig.update_traces(
        textposition='inside',
        hovertemplate='<b>%{y}</b><br>Cases: %{x:,}<br>Top Failure: %{text}<extra></extra>'
    )
    
    fig.update_layout(
        font=dict(family='Inter, sans-serif', color='#c9d1d9'),
        title_font=dict(size=16, color='#ffffff', family='Inter, sans-serif'),
        xaxis=dict(title='Service Cases', showgrid=True, gridcolor='rgba(255,255,255,0.06)', zeroline=False),
        yaxis=dict(title='', categoryorder='total ascending', showgrid=False),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13,17,23,0.5)',
        coloraxis_showscale=False,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def get_model_comparison_table(p_df):
    if p_df.empty or 'product_model' not in p_df.columns:
        return pd.DataFrame()
        
    model_stats = p_df.groupby('product_model').agg(
        Total_Cases=('record_id', 'count'),
        Top_Failure=('failure_mode', lambda x: x.value_counts().idxmax() if not x.empty else "N/A"),
        In_Warranty=('warranty_status', lambda x: (x == 'In Warranty').sum()),
        Out_of_Warranty=('warranty_status', lambda x: (x == 'Out of Warranty').sum())
    ).reset_index()
    
    model_stats = model_stats.rename(columns={
        'product_model': 'Model',
        'Total_Cases': 'Total Cases',
        'In_Warranty': 'In Warranty',
        'Out_of_Warranty': 'Out of Warranty',
        'Top_Failure': 'Top Failure'
    })
    
    model_stats = model_stats.sort_values(by='Total Cases', ascending=False)
    return model_stats

def get_single_model_details(df, model):
    m_df = df[df['product_model'] == model]
    if m_df.empty:
        return None
    
    cases = len(m_df)
    in_warranty = m_df[m_df['warranty_status'] == 'In Warranty'].shape[0] if 'warranty_status' in m_df.columns else 0
    out_of_warranty = m_df[m_df['warranty_status'] == 'Out of Warranty'].shape[0] if 'warranty_status' in m_df.columns else 0
    warranty_pct = (in_warranty / cases * 100) if cases > 0 else 0.0
    
    top_failure = m_df['failure_mode'].value_counts().idxmax() if not m_df.empty else "N/A"
    
    months_covered = m_df['year_month'].nunique() if 'year_month' in m_df.columns else 1
    months_covered = max(1, months_covered)
    avg_monthly = cases / months_covered
    
    recent_months = sorted(df['year_month'].unique())[-3:] if 'year_month' in df.columns else []
    previous_months = sorted(df['year_month'].unique())[-6:-3] if 'year_month' in df.columns else []
    
    recent_cases = m_df[m_df['year_month'].isin(recent_months)].shape[0] if recent_months else 0
    prev_cases = m_df[m_df['year_month'].isin(previous_months)].shape[0] if previous_months else 0
    
    if prev_cases == 0:
        trend = 'Stable'
    else:
        change = (recent_cases - prev_cases) / prev_cases
        if change > 0.1:
            trend = 'Increasing'
        elif change < -0.1:
            trend = 'Decreasing'
        else:
            trend = 'Stable'
            
    insight = f"{top_failure} is the dominant recorded failure mode for {model}, accounting for the most cases, based on the service records."
    
    return {
        'model': model,
        'cases': cases,
        'in_warranty': in_warranty,
        'out_of_warranty': out_of_warranty,
        'warranty_pct': warranty_pct,
        'top_failure': top_failure,
        'avg_monthly': avg_monthly,
        'trend': trend,
        'insight': insight,
        'model_df': m_df
    }
