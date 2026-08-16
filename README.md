# AppleCare Service Intelligence - Hackathon MVP

## Problem Statement
Technician service/repair notes contain valuable reliability information, but the notes are unstructured and inconsistent. This system transforms raw service notes into structured failure intelligence, providing interactive analytics, anomaly detection, predictive forecasting, and an AI-powered Service Copilot.

## Solution Overview
An AI-powered AppleCare Service Intelligence Dashboard built with Streamlit for analyzing Apple product service/repair records. The application processes synthetic service notes to extract failure modes, cluster failures into themes, track trends over time, detect anomalies, and forecast future case volumes.

## Architecture & Technologies
- **Python**: Core programming language.
- **Streamlit**: Web application and interactive dashboard framework.
- **Pandas & NumPy**: Data processing and aggregation.
- **Plotly**: Interactive charting (trendlines, pie charts, bar charts).
- **Scikit-learn**: Lightweight linear regression for 30-month forecasting.
- **OpenAI API**: AI-powered theme extraction and Service Copilot (with local fallback).

## Dataset Description
Contains exactly 12,000 synthetic, anonymized service records spanning January 2025 through August 2026 for various Apple products (MacBook Pro, MacBook Air, iPhone, iPad Pro, Apple Watch, AirPods). 
Fields include: `record_id`, `product_category`, `product_model`, `service_date`, `symptom_text`, `fix_text`, `failure_mode`, `severity`, `repair_status`.

## AI Pipeline & Forecasting
- **Failure Mode Extraction**: The OpenAI API (or local fallback) distills complex technician notes into 2-4 word actionable themes.
- **Forecasting**: Scikit-learn's `LinearRegression` projects current monthly service volumes up to 30 months into the future with dynamic confidence intervals based on residual standard deviation.
- **AI Copilot**: An interactive query interface grounded directly in the dataset's summary statistics.

## How to Run

1. Clone or navigate to the repository folder.
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate # On Windows: .\.venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Configure OpenAI API (Optional but recommended):
   Copy `.env.example` to `.env` and insert your OpenAI API key. If omitted, the app runs in Local Fallback mode.
   ```bash
   cp .env.example .env
   ```
5. Generate the dataset (if `data/service_notes.csv` doesn't exist):
   ```bash
   python src/generate_data.py
   ```
6. Run the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```

## Project Limitations & Future Improvements
- The current AI Copilot uses summary statistics to limit API calls (MVP scope). A future version could use RAG (Retrieval-Augmented Generation) on the full dataset.
- Forecasting is built on simple linear regression. Advanced time-series models (like Prophet or ARIMA) could capture seasonality better in production.
