import os
import pandas as pd
from google import genai

def extract_failure_theme(note_text):
    text_lower = note_text.lower()
    if "screen" in text_lower or "display" in text_lower or "pixel" in text_lower:
        return "Display Failure"
    elif "battery" in text_lower or "charge" in text_lower:
        return "Battery Degradation"
    elif "key" in text_lower or "spacebar" in text_lower:
        return "Input Mechanism"
    return "General Hardware Issue"

def generate_insights(df):
    if df.empty: return "No data."
    top_product = df['product_category'].value_counts().idxmax()
    top_failure = df[df['product_category'] == top_product]['failure_mode'].value_counts().idxmax()
    return f"{top_failure} failures are dominant for {top_product}. We recommend reviewing component patterns."

# ==========================================
# GUIDED AI COPILOT ENGINE
# ==========================================

def format_response(title, evidence, meaning, action, source="Verified Service Records"):
    if isinstance(evidence, str):
        lines = [l.strip() for l in evidence.split('\n') if l.strip()]
        evidence_list = []
        for l in lines:
            clean_l = l
            if clean_l.startswith('•') or clean_l.startswith('-') or clean_l.startswith('*'):
                clean_l = clean_l[1:].strip()
            evidence_list.append(clean_l)
    else:
        evidence_list = evidence

    return {
        "title": title,
        "evidence": evidence_list,
        "meaning": meaning,
        "action": action,
        "source": source,
        "status": "Deterministic Calculation"
    }

def analyze_common_failure(df):
    if df.empty:
        return format_response("MOST COMMON FAILURE", ["No data available"], "No service records found.", "Upload or add records.", "Dataset Check")
    top_failure = df['failure_mode'].value_counts().idxmax()
    count = df[df['failure_mode'] == top_failure].shape[0]
    pct = (count / len(df)) * 100
    affected_products = df[df['failure_mode'] == top_failure]['product_category'].value_counts().head(3).index.tolist()
    
    evidence = [
        ("Failure Mode", top_failure),
        ("Cases", f"{count:,}"),
        ("Share of Dataset", f"{pct:.1f}%"),
        ("Most Affected Products", ", ".join(affected_products))
    ]
    meaning = f"{top_failure} is the most frequent failure mode across the dataset, driving {pct:.1f}% of total service volume ({count:,} cases)."
    action = f"Focus engineering and supply chain efforts on resolving {top_failure.lower()} components."
    
    return format_response("MOST COMMON FAILURE MODE", evidence, meaning, action, source="Overall Service Records")


def analyze_highest_failure_rate(df):
    if df.empty:
        return format_response("HIGHEST FAILURE-RATE PRODUCT", ["No data available"], "No service records found.", "Upload or add records.", "Dataset Check")
    prod_stats = df.groupby('product_category').size().reset_index(name='cases')
    prod_stats = prod_stats.sort_values(by='cases', ascending=False)
    
    top_prod = prod_stats.iloc[0]['product_category']
    cases = prod_stats.iloc[0]['cases']
    fail_rate = (cases / len(df)) * 100
    
    top_mode = df[df['product_category'] == top_prod]['failure_mode'].value_counts().idxmax()
    
    evidence = [
        ("Product", top_prod),
        ("Service Cases", f"{cases:,}"),
        ("Overall Volume Share", f"{fail_rate:.1f}%"),
        ("Top Failure Mode", top_mode)
    ]
    meaning = f"{top_prod} accounts for the highest volume of service requests ({cases:,} cases, {fail_rate:.1f}% share), primarily driven by {top_mode.lower()}."
    action = f"Prioritize {top_prod} diagnostics and investigate recurring {top_mode.lower()} causes."
    
    return format_response("HIGHEST FAILURE-RATE PRODUCT", evidence, meaning, action, source="Overall Service Records")


def analyze_increasing_failures(df):
    if df.empty or 'year_month' not in df.columns:
        return format_response("RECENTLY INCREASING FAILURES", ["Insufficient Data"], "Insufficient historical data to determine a reliable trend.", "Gather more monthly data.", "Trend Check")
        
    months = sorted(df['year_month'].unique())
    if len(months) < 2:
        return format_response("RECENTLY INCREASING FAILURES", ["Insufficient Data"], "At least 2 months of records are required for trend analysis.", "Gather more monthly data.", "Trend Check")
        
    recent_month = months[-1]
    prev_month = months[-2]
    
    recent_counts = df[df['year_month'] == recent_month]['failure_mode'].value_counts()
    prev_counts = df[df['year_month'] == prev_month]['failure_mode'].value_counts()
    
    increases = []
    for mode in recent_counts.index:
        r_c = recent_counts[mode]
        p_c = prev_counts.get(mode, 0)
        if r_c > p_c and p_c > 0:
            pct = ((r_c - p_c) / p_c) * 100
            if pct > 0:
                increases.append((mode, r_c, pct))
                
    increases = sorted(increases, key=lambda x: x[2], reverse=True)[:3]
    
    if not increases:
        return format_response("RECENTLY INCREASING FAILURES", ["No Spikes Detected"], "No failure modes showed positive acceleration in the recent month.", "Continue monitoring monthly records.", "Trend Check")
        
    evidence = [f"{mode}: +{pct:.1f}% increase ({cases:,} cases in {recent_month})" for mode, cases, pct in increases]
    meaning = f"These failure modes have shown acceleration comparing {recent_month} to {prev_month}."
    action = "Investigate recent manufacturing batches or software updates related to these increasing issues."
    
    return format_response("RECENTLY INCREASING FAILURES", evidence, meaning, action, source="Monthly Record Trends")


def analyze_priority_product(df):
    if df.empty:
        return format_response("PRIORITY PRODUCT", ["No data available"], "No service records found.", "Upload or add records.", "Dataset Check")
    if 'severity' in df.columns:
        critical_df = df[df['severity'].isin(['High', 'Critical'])]
        if not critical_df.empty:
            priority_prod = critical_df['product_category'].value_counts().idxmax()
            crit_cases = critical_df['product_category'].value_counts().max()
            total_cases = df[df['product_category'] == priority_prod].shape[0]
            
            evidence = [
                ("Priority Product", priority_prod),
                ("High/Critical Severity Cases", f"{crit_cases:,}"),
                ("Total Product Cases", f"{total_cases:,}")
            ]
            meaning = f"{priority_prod} has the highest concentration of high-severity service requests, representing the largest operational risk."
            action = f"Escalate {priority_prod} critical failures to the quality assurance team immediately."
            
            return format_response("PRIORITY PRODUCT", evidence, meaning, action, source="Severity Risk Analysis")
            
    return analyze_highest_failure_rate(df)


def analyze_critical_issues(df):
    if df.empty or 'severity' not in df.columns:
        return format_response("CRITICAL SERVICE ISSUES", ["No severity data"], "Dataset does not contain sufficient severity information.", "Include severity column in service data.", "Dataset Check")
        
    critical_df = df[df['severity'].isin(['High', 'Critical'])]
    if critical_df.empty:
        return format_response("CRITICAL SERVICE ISSUES", ["No critical cases"], "No high or critical severity issues recorded.", "Continue standard monitoring.", "Severity Check")
        
    issues = critical_df.groupby(['failure_mode', 'product_category']).size().reset_index(name='cases')
    issues = issues.sort_values(by='cases', ascending=False).head(3)
    
    evidence = [f"{row['product_category']} - {row['failure_mode']}: {row['cases']:,} critical cases" for _, row in issues.iterrows()]
    meaning = "These specific product and failure mode combinations drive the highest severity escalations."
    action = "Address these specific high-severity combinations with prioritized engineering resources."
    
    return format_response("CRITICAL SERVICE ISSUES", evidence, meaning, action, source="High/Critical Severity Logs")


# ==========================================
# CONTROLLED DATA-GROUNDED ANALYSIS ENGINE
# ==========================================

def run_product_analysis(df, product, option):
    if df.empty:
        return format_response("PRODUCT ANALYSIS", ["No data available"], "No service records found.", "Upload or add records.", "Dataset Check")
    p_df = df[df['product_category'] == product]
    if p_df.empty:
        return format_response(f"PRODUCT ANALYSIS: {product.upper()}", [f"No records found for {product}"], f"No service records present for {product}.", "Select a valid product.", f"{product} Service Records")
        
    cases = len(p_df)
    total_df_cases = len(df)
    fail_rate = (cases / total_df_cases * 100) if total_df_cases > 0 else 0
    top_fail = p_df['failure_mode'].value_counts().idxmax() if not p_df.empty else "N/A"
    top_fail_count = p_df[p_df['failure_mode'] == top_fail].shape[0] if top_fail != "N/A" else 0
    top_fail_pct = (top_fail_count / cases * 100) if cases > 0 else 0
    
    source = f"{product} Service Records"
    
    if option == "Product Overview":
        evidence = [
            ("Selected Product", product),
            ("Total Service Cases", f"{cases:,}"),
            ("Failure Share", f"{fail_rate:.1f}%"),
            ("Top Failure Mode", f"{top_fail} ({top_fail_count:,} cases, {top_fail_pct:.1f}%)")
        ]
        meaning = f"{product} accounts for {cases:,} service requests ({fail_rate:.1f}% of total dataset volume). The single highest contributor is {top_fail}."
        action = f"Review service logs and component suppliers for {product}, focusing specifically on {top_fail.lower()} patterns."
        return format_response(f"PRODUCT OVERVIEW: {product.upper()}", evidence, meaning, action, source=source)
        
    elif option == "Top Failure Mode":
        evidence = [
            ("Product", product),
            ("Top Failure Mode", top_fail),
            ("Occurrences", f"{top_fail_count:,} cases"),
            ("Product Failure Share", f"{top_fail_pct:.1f}%")
        ]
        meaning = f"'{top_fail}' is the most frequent failure mode for {product}, comprising {top_fail_pct:.1f}% of all {product} service cases."
        action = f"Prioritize testing and quality assurance on {top_fail.lower()} hardware assemblies for {product}."
        return format_response(f"TOP FAILURE MODE: {product.upper()}", evidence, meaning, action, source=source)
        
    elif option == "Failure Rate":
        evidence = [
            ("Product", product),
            ("Service Cases", f"{cases:,}"),
            ("Total Dataset Cases", f"{total_df_cases:,}"),
            ("Relative Failure Share", f"{fail_rate:.1f}%")
        ]
        meaning = f"{product} represents {fail_rate:.1f}% of all recorded service failures in the active dataset."
        action = f"Compare {product}'s failure volume against production shipment volume to evaluate warranty cost impact."
        return format_response(f"FAILURE RATE: {product.upper()}", evidence, meaning, action, source=source)
        
    elif option == "Service Case Count":
        evidence = [
            ("Product", product),
            ("Service Case Volume", f"{cases:,} cases")
        ]
        meaning = f"A total of {cases:,} individual service notes are logged for {product}."
        action = f"Ensure service center stocking levels support {cases:,} potential repair cycles."
        return format_response(f"SERVICE CASE COUNT: {product.upper()}", evidence, meaning, action, source=source)
        
    elif option == "Failure Distribution":
        dist = p_df['failure_mode'].value_counts()
        evidence = [f"{mode}: {cnt:,} cases ({(cnt/cases*100):.1f}%)" for mode, cnt in dist.items()]
        meaning = f"Breakdown of all recorded failure modes affecting {product} across {cases:,} total cases."
        action = f"Focus engineering remediations on the top failure modes affecting {product}."
        return format_response(f"FAILURE DISTRIBUTION: {product.upper()}", evidence, meaning, action, source=source)
        
    return format_response(f"PRODUCT ANALYSIS: {product.upper()}", ["Option selected"], "Analysis completed.", "Review results.", source=source)


def run_failure_analysis(df, failure_mode, product_filter):
    if df.empty:
        return format_response("FAILURE ANALYSIS", ["No data available"], "No service records found.", "Upload or add records.", "Dataset Check")
    f_df = df if product_filter == "All Products" else df[df['product_category'] == product_filter]
    if f_df.empty:
        return format_response(f"FAILURE ANALYSIS: {failure_mode.upper()}", [f"No records found for {product_filter}"], f"No data found for {product_filter}.", "Select a valid product scope.", "Dataset Check")
        
    mode_df = f_df[f_df['failure_mode'] == failure_mode]
    cases = len(mode_df)
    total_filter_cases = len(f_df)
    pct = (cases / total_filter_cases * 100) if total_filter_cases > 0 else 0
    affected_prods = mode_df['product_category'].value_counts()
    
    evidence = [
        ("Failure Mode", failure_mode),
        ("Product Scope", product_filter),
        ("Service Cases", f"{cases:,}"),
        ("Share of Scope Volume", f"{pct:.1f}%")
    ]
    if not affected_prods.empty:
        top_affected = affected_prods.idxmax()
        top_affected_cnt = affected_prods.max()
        evidence.append(("Highest Affected Product", f"{top_affected} ({top_affected_cnt:,} cases)"))
        
    meaning = f"'{failure_mode}' accounts for {cases:,} service cases, representing {pct:.1f}% of the {product_filter} records."
    action = f"Issue engineering review guidelines for '{failure_mode}' across all impacted component series."
    return format_response(f"FAILURE ANALYSIS: {failure_mode.upper()}", evidence, meaning, action, source=f"Dataset Records ({failure_mode} / {product_filter})")


def run_product_comparison(df, prod_a, prod_b, metric):
    if df.empty:
        return format_response("PRODUCT COMPARISON", ["No data available"], "No service records found.", "Upload or add records.", "Dataset Check")
    df_a = df[df['product_category'] == prod_a]
    df_b = df[df['product_category'] == prod_b]
    
    if df_a.empty or df_b.empty:
        return format_response("PRODUCT COMPARISON", ["Data missing for product"], "One or both selected products have no records.", "Select products with existing data.", "Dataset Check")
        
    cases_a = len(df_a)
    cases_b = len(df_b)
    total_cases = len(df)
    rate_a = (cases_a / total_cases * 100) if total_cases > 0 else 0
    rate_b = (cases_b / total_cases * 100) if total_cases > 0 else 0
    
    top_a = df_a['failure_mode'].value_counts().idxmax() if not df_a.empty else "N/A"
    top_b = df_b['failure_mode'].value_counts().idxmax() if not df_b.empty else "N/A"
    
    source = f"Comparative Records ({prod_a} vs {prod_b})"
    
    if metric == "Failure Rate / Volume Share":
        diff = abs(rate_a - rate_b)
        higher = prod_a if rate_a >= rate_b else prod_b
        evidence = [
            (prod_a, f"{cases_a:,} cases ({rate_a:.1f}% dataset share)"),
            (prod_b, f"{cases_b:,} cases ({rate_b:.1f}% dataset share)"),
            ("Absolute Difference", f"{diff:.1f} percentage points")
        ]
        meaning = f"{higher} has the higher recorded failure volume share by {diff:.1f} percentage points."
        action = f"Investigate root cause drivers for {higher}'s higher failure volume."
        return format_response(f"COMPARISON: {prod_a.upper()} VS {prod_b.upper()}", evidence, meaning, action, source=source)
        
    elif metric == "Top Failure Mode":
        evidence = [
            (f"{prod_a} Top Failure", top_a),
            (f"{prod_b} Top Failure", top_b)
        ]
        meaning = f"Primary failure driver for {prod_a} is '{top_a}', whereas {prod_b}'s primary failure driver is '{top_b}'."
        action = "Tailor technical training according to product-specific primary failure drivers."
        return format_response(f"TOP FAILURE COMPARISON: {prod_a.upper()} VS {prod_b.upper()}", evidence, meaning, action, source=source)
        
    elif metric == "Service Case Count":
        diff_cases = abs(cases_a - cases_b)
        higher = prod_a if cases_a >= cases_b else prod_b
        evidence = [
            (f"{prod_a} Service Cases", f"{cases_a:,}"),
            (f"{prod_b} Service Cases", f"{cases_b:,}"),
            ("Volume Difference", f"{diff_cases:,} cases")
        ]
        meaning = f"{higher} generated {diff_cases:,} more service cases than {prod_b if higher == prod_a else prod_a}."
        action = f"Allocate service resources proportionately, prioritizing {higher} repair queues."
        return format_response(f"CASE COUNT COMPARISON: {prod_a.upper()} VS {prod_b.upper()}", evidence, meaning, action, source=source)
        
    return format_response("PRODUCT COMPARISON", ["Comparison complete"], "Metrics compared successfully.", "Review findings.", source=source)


def run_trend_analysis(df, product):
    if df.empty:
        return format_response("TREND ANALYSIS", ["No data available"], "No service records found.", "Upload or add records.", "Dataset Check")
    t_df = df if product == "All Products" else df[df['product_category'] == product]
    if t_df.empty or 'year_month' not in t_df.columns:
        return format_response(f"TREND ANALYSIS: {product.upper()}", ["Insufficient trend data"], f"Insufficient monthly data for {product}.", "Collect more historical records.", "Dataset Check")
        
    monthly = t_df.groupby('year_month').size()
    if monthly.empty:
        return format_response(f"TREND ANALYSIS: {product.upper()}", ["No monthly records"], f"No monthly records found for {product}.", "Select a different product.", "Dataset Check")
        
    peak_m = monthly.idxmax()
    peak_cnt = monthly.max()
    avg_cnt = monthly.mean()
    recent_m = monthly.index[-1]
    recent_cnt = monthly.iloc[-1]
    
    evidence = [
        ("Product Scope", product),
        ("Peak Month", f"{peak_m} ({peak_cnt:,} cases)"),
        ("Monthly Average", f"{avg_cnt:.1f} cases"),
        ("Recent Month", f"{recent_m} ({recent_cnt:,} cases)")
    ]
    meaning = f"{product} recorded its highest number of service cases in {peak_m}, with {peak_cnt:,} cases logged."
    action = f"Compare manufacturing lot dates from {peak_m} to check for hardware batch anomalies."
    return format_response(f"TREND ANALYSIS: {product.upper()}", evidence, meaning, action, source=f"{product} Monthly Trend Data")


def run_service_summary(df, product):
    if df.empty:
        return format_response("SERVICE SUMMARY", ["No data available"], "No service records found.", "Upload or add records.", "Dataset Check")
    s_df = df if product == "All Products" else df[df['product_category'] == product]
    if s_df.empty:
        return format_response(f"SERVICE SUMMARY: {product.upper()}", ["No records"], f"No service records found for {product}.", "Select a valid product.", "Dataset Check")
        
    total_cases = len(s_df)
    total_all = len(df)
    pct = (total_cases / total_all * 100) if total_all > 0 else 0
    top_fail = s_df['failure_mode'].value_counts().idxmax() if not s_df.empty else "N/A"
    top_fail_cnt = s_df[s_df['failure_mode'] == top_fail].shape[0] if top_fail != "N/A" else 0
    
    highest_prod = s_df['product_category'].value_counts().idxmax()
    highest_prod_cnt = s_df['product_category'].value_counts().max()
    
    evidence = [
        ("Product Scope", product),
        ("Total Service Cases", f"{total_cases:,} ({pct:.1f}% of dataset)"),
        ("Most Common Failure Mode", f"{top_fail} ({top_fail_cnt:,} cases)"),
        ("Highest Volume Product", f"{highest_prod} ({highest_prod_cnt:,} cases)")
    ]
    source = "Apple Watch + Smartwatch merged service records" if product == "Apple Watch" else f"Verified Service Dataset ({product})"
    meaning = f"Across the selected service records for {product}, {top_fail} is the most frequent failure mode ({top_fail_cnt:,} cases)."
    action = f"Focus quality control measures on {top_fail.lower()} across major product lines."
    return format_response(f"SERVICE SUMMARY: {product.upper()}", evidence, meaning, action, source=source)


# ==========================================
# CHATGPT-STYLE NATURAL CONVERSATION ENGINE
# ==========================================

import re

def sanitize_text(text: str) -> str:
    """Strip any accidental raw HTML tags from output text."""
    clean = re.sub(r'<[^>]*>', '', str(text))
    return clean.strip()

def extract_products_from_text(text: str) -> list:
    text_lower = text.lower()
    found = []
    
    if re.search(r'\b(smartwatch|smart watch|apple watch|watch)\b', text_lower):
        found.append("Apple Watch")
    if re.search(r'\b(macbook pro|mbp|pro laptop)\b', text_lower):
        found.append("MacBook Pro")
    if re.search(r'\b(macbook air|mba|air laptop)\b', text_lower):
        found.append("MacBook Air")
    if re.search(r'\b(iphone|apple phone)\b', text_lower):
        found.append("iPhone")
    if re.search(r'\b(ipad|apple tablet)\b', text_lower):
        found.append("iPad")
    if re.search(r'\b(airpods|earbuds|air pods)\b', text_lower):
        found.append("AirPods")
        
    res = []
    for f in found:
        if f not in res:
            res.append(f)
    return res

def find_recent_product(history: list) -> str:
    """Find the most recently mentioned product in conversation history."""
    if not history:
        return "MacBook Pro"
    for msg in reversed(history):
        content = msg.get("content", "")
        prods = extract_products_from_text(content)
        if prods:
            return prods[0]
    return "MacBook Pro"

def process_copilot_query(query: str, history: list, df: pd.DataFrame, api_key: str = "") -> str:
    if df.empty or not query or not query.strip():
        return "I don't have enough verified information in the current service records to answer that accurately."
        
    if api_key:
        try:
            client = genai.Client(api_key=api_key)
            
            context_summary = "Service Data Summary:\n"
            if not df.empty:
                total_cases = len(df)
                context_summary += f"Total Cases: {total_cases}\n"
                
                prod_counts = df['product_category'].value_counts()
                context_summary += "Cases by Product:\n"
                for p, c in prod_counts.items():
                    context_summary += f"- {p}: {c}\n"
                    
                fail_counts = df['failure_mode'].value_counts().head(5)
                context_summary += "Top 5 Failure Modes overall:\n"
                for f, c in fail_counts.items():
                    context_summary += f"- {f}: {c}\n"
                    
            sys_prompt = (
                "You are the AppleCare Service Intelligence Copilot. "
                "You answer questions about the service dataset using ONLY the provided data summary. "
                "Keep your answers concise and professional. Do not hallucinate data."
            )
            
            prompt = f"{sys_prompt}\n\nDATA:\n{context_summary}\n\nUSER QUESTION: {query}"
            
            response = client.models.generate_content(
                model='gemini-3.5-flash',
                contents=prompt
            )
            return sanitize_text(response.text)
        except Exception as e:
            return f"⚠️ **Gemini API Error:** {str(e)}\n\n*(Falling back to static engine...)*"
    
    q_raw = query.strip()
    q = q_raw.lower()
    
    df_clean = df.copy()
    if 'product_category' in df_clean.columns:
        df_clean['product_category'] = df_clean['product_category'].astype(str).str.strip()
        df_clean['product_category'] = df_clean['product_category'].replace({
            'Smartwatch': 'Apple Watch',
            'smartwatch': 'Apple Watch',
            'SMARTWATCH': 'Apple Watch'
        })

    domain_pattern = r'\b(product|products|failure|failures|fail|failing|service|case|cases|rate|rates|count|counts|record|records|macbook|iphone|ipad|watch|airpods|smartwatch|battery|display|keyboard|motherboard|charging|camera|connectivity|audio|sensor|thermal|overheating|common|highest|most|compare|comparison|main|top|trend|monthly|month|severity|critical|issue|issues|problem|problems|repair|repairs|it|its|that|this)\b'
    
    if not re.search(domain_pattern, q):
        return "I don't have enough verified information in the current service records to answer that accurately."

    mentioned_prods = extract_products_from_text(q)
    recent_prod = find_recent_product(history)
    
    # Check for comparison requests first
    is_compare = any(w in q for w in ["compare", "vs", "difference", "versus"])
    if is_compare:
        if len(mentioned_prods) >= 2:
            prod_a, prod_b = mentioned_prods[0], mentioned_prods[1]
        elif len(mentioned_prods) == 1:
            prod_a = recent_prod if recent_prod != mentioned_prods[0] else "MacBook Pro"
            prod_b = mentioned_prods[0]
            if prod_a == prod_b:
                prod_a = "MacBook Pro" if prod_b != "MacBook Pro" else "MacBook Air"
        else:
            prod_a = recent_prod
            prod_b = "MacBook Air" if recent_prod != "MacBook Air" else "MacBook Pro"
            
        df_a = df_clean[df_clean['product_category'] == prod_a]
        df_b = df_clean[df_clean['product_category'] == prod_b]
        
        cnt_a = len(df_a)
        cnt_b = len(df_b)
        tot = len(df_clean)
        pct_a = (cnt_a / tot * 100) if tot > 0 else 0
        pct_b = (cnt_b / tot * 100) if tot > 0 else 0
        
        top_fail_a = df_a['failure_mode'].value_counts().idxmax() if not df_a.empty else "N/A"
        top_fail_b = df_b['failure_mode'].value_counts().idxmax() if not df_b.empty else "N/A"
        
        top_fail_cnt_a = df_a[df_a['failure_mode'] == top_fail_a].shape[0] if not df_a.empty else 0
        top_fail_cnt_b = df_b[df_b['failure_mode'] == top_fail_b].shape[0] if not df_b.empty else 0
        
        diff = abs(cnt_a - cnt_b)
        higher = prod_a if cnt_a >= cnt_b else prod_b
        lower = prod_b if cnt_a >= cnt_b else prod_a
        
        res = (
            f"Here is the service data comparison between **{prod_a}** and **{prod_b}**:\n\n"
            f"• **{prod_a}**: {cnt_a:,} service cases ({pct_a:.1f}% dataset share). Most common failure: **{top_fail_a}** ({top_fail_cnt_a:,} cases).\n"
            f"• **{prod_b}**: {cnt_b:,} service cases ({pct_b:.1f}% dataset share). Most common failure: **{top_fail_b}** ({top_fail_cnt_b:,} cases).\n\n"
            f"**{higher}** has {diff:,} more service cases than {lower} in the current dataset."
        )
        return sanitize_text(res)

    # Highest failure rate / highest rate
    if "highest failure rate" in q or "highest failure-rate" in q or ("failure rate" in q and any(w in q for w in ["highest", "top", "most", "which"])):
        prod_counts = df_clean['product_category'].value_counts()
        top_prod = prod_counts.idxmax()
        top_cnt = prod_counts.max()
        tot = len(df_clean)
        pct = (top_cnt / tot * 100) if tot > 0 else 0
        
        top_fail = df_clean[df_clean['product_category'] == top_prod]['failure_mode'].value_counts().idxmax()
        top_fail_cnt = len(df_clean[(df_clean['product_category'] == top_prod) & (df_clean['failure_mode'] == top_fail)])
        
        res = (
            f"**{top_prod}** has the highest failure rate in the current dataset, accounting for "
            f"**{top_cnt:,} service cases** ({pct:.1f}% of all {tot:,} records). "
            f"Its primary failure driver is **{top_fail}** with {top_fail_cnt:,} cases."
        )
        return sanitize_text(res)

    # Most service cases / highest case count
    if "most service cases" in q or "highest service cases" in q or "highest number of cases" in q or ("most cases" in q and "failure" not in q) or "highest case count" in q:
        prod_counts = df_clean['product_category'].value_counts()
        top_prod = prod_counts.idxmax()
        top_cnt = prod_counts.max()
        tot = len(df_clean)
        pct = (top_cnt / tot * 100) if tot > 0 else 0
        
        second_prod = prod_counts.index[1] if len(prod_counts) > 1 else ""
        second_cnt = prod_counts.iloc[1] if len(prod_counts) > 1 else 0
        
        res = (
            f"**{top_prod}** has the most service cases in the dataset with **{top_cnt:,} cases** ({pct:.1f}% of total service volume), "
            f"followed by **{second_prod}** with {second_cnt:,} cases."
        )
        return sanitize_text(res)

    # Overall most common failure mode
    if ("most common failure" in q or "top failure mode" in q or "highest failure mode" in q or "most frequent failure" in q) and not mentioned_prods and not re.search(r'\b(it|its|that|this)\b', q):
        fail_counts = df_clean['failure_mode'].value_counts()
        top_fail = fail_counts.idxmax()
        top_cnt = fail_counts.max()
        tot = len(df_clean)
        pct = (top_cnt / tot * 100) if tot > 0 else 0
        
        top_prods_for_fail = df_clean[df_clean['failure_mode'] == top_fail]['product_category'].value_counts().head(2)
        top_prod_str = ", ".join([f"{p} ({c:,} cases)" for p, c in top_prods_for_fail.items()])
        
        res = (
            f"**{top_fail}** is the most common failure mode across the dataset, with **{top_cnt:,} cases** "
            f"({pct:.1f}% of all {tot:,} service records). It most heavily impacts {top_prod_str}."
        )
        return sanitize_text(res)

    # Specific product (explicitly mentioned or contextual pronoun)
    target_product = None
    if mentioned_prods:
        target_product = mentioned_prods[0]
    elif re.search(r'\b(it|its|that|this|the product|the watch|the laptop|the phone)\b', q):
        target_product = recent_prod
        
    if target_product:
        p_df = df_clean[df_clean['product_category'] == target_product]
        p_cnt = len(p_df)
        tot = len(df_clean)
        p_pct = (p_cnt / tot * 100) if tot > 0 else 0
        
        is_fail_query = any(k in q for k in ["main failure", "top failure", "common failure", "failure mode", "failing", "failure", "issues", "problem"])
        is_count_query = any(k in q for k in ["how many", "count", "cases", "number of", "volume"])
        
        if is_fail_query and not is_count_query:
            top_fail = p_df['failure_mode'].value_counts().idxmax() if not p_df.empty else "N/A"
            top_fail_cnt = len(p_df[p_df['failure_mode'] == top_fail]) if not p_df.empty else 0
            fail_pct = (top_fail_cnt / p_cnt * 100) if p_cnt > 0 else 0
            
            res = (
                f"**{top_fail}** is the most common failure mode for **{target_product}**, "
                f"accounting for **{top_fail_cnt:,} cases** ({fail_pct:.1f}% of all {target_product} service cases)."
            )
            return sanitize_text(res)
            
        elif is_count_query or "case" in q or "record" in q or "volume" in q or not is_fail_query:
            top_fail = p_df['failure_mode'].value_counts().idxmax() if not p_df.empty else "N/A"
            
            note_str = " (including merged Smartwatch records)" if target_product == "Apple Watch" else ""
            res = (
                f"There are **{p_cnt:,} {target_product} service cases**{note_str} in the current dataset "
                f"({p_pct:.1f}% of total dataset volume). The main failure mode for {target_product} is **{top_fail}**."
            )
            return sanitize_text(res)

    # General failure mode inquiry
    all_failures = df_clean['failure_mode'].unique()
    for f_mode in all_failures:
        f_mode_clean = f_mode.lower()
        if f_mode_clean in q or f_mode_clean.replace(" failure", "") in q or f_mode_clean.replace(" degradation", "") in q:
            f_df = df_clean[df_clean['failure_mode'] == f_mode]
            f_cnt = len(f_df)
            tot = len(df_clean)
            f_pct = (f_cnt / tot * 100) if tot > 0 else 0
            top_affected = f_df['product_category'].value_counts().idxmax() if not f_df.empty else "N/A"
            top_affected_cnt = f_df['product_category'].value_counts().max() if not f_df.empty else 0
            
            res = (
                f"**{f_mode}** accounts for **{f_cnt:,} service cases** ({f_pct:.1f}% of all records). "
                f"**{top_affected}** is the most affected product with {top_affected_cnt:,} cases."
            )
            return sanitize_text(res)

    # Unrelated question fallback
    return "I don't have enough verified information in the current service records to answer that accurately."
