import re
import pandas as pd
from src.data_processing import load_data

PRODUCTS = ["MacBook Pro", "MacBook Air", "iPhone", "iPad", "Apple Watch", "AirPods"]

def sanitize_text(text: str) -> str:
    """Strip any accidental raw HTML tags from output text."""
    clean = re.sub(r'<[^>]*>', '', str(text))
    return clean.strip()

def extract_products_from_text(text: str) -> list:
    text_lower = text.lower()
    found = []
    
    # Check with word boundary checks or explicit keywords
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

def process_copilot_query(query: str, history: list, df: pd.DataFrame) -> str:
    if df.empty or not query or not query.strip():
        return "I don't have enough verified information in the current service records to answer that accurately."
    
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

    # Domain relevance regex with word boundaries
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
            f"Here is the service data comparison between {prod_a} and {prod_b}:\n\n"
            f"• {prod_a}: {cnt_a:,} service cases ({pct_a:.1f}% dataset share). Most common failure: {top_fail_a} ({top_fail_cnt_a:,} cases).\n"
            f"• {prod_b}: {cnt_b:,} service cases ({pct_b:.1f}% dataset share). Most common failure: {top_fail_b} ({top_fail_cnt_b:,} cases).\n\n"
            f"{higher} has {diff:,} more service cases than {lower} in the current dataset."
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
            f"{top_prod} has the highest failure rate in the current dataset, accounting for "
            f"{top_cnt:,} service cases ({pct:.1f}% of all {tot:,} records). "
            f"Its primary failure driver is {top_fail} with {top_fail_cnt:,} cases."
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
            f"{top_prod} has the most service cases in the dataset with {top_cnt:,} cases ({pct:.1f}% of total service volume), "
            f"followed by {second_prod} with {second_cnt:,} cases."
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
            f"{top_fail} is the most common failure mode across the dataset, with {top_cnt:,} cases "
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
                f"{top_fail} is the most common failure mode for {target_product}, "
                f"accounting for {top_fail_cnt:,} cases ({fail_pct:.1f}% of all {target_product} service cases)."
            )
            return sanitize_text(res)
            
        elif is_count_query or "case" in q or "record" in q or "volume" in q or not is_fail_query:
            top_fail = p_df['failure_mode'].value_counts().idxmax() if not p_df.empty else "N/A"
            
            note_str = " (including merged Smartwatch records)" if target_product == "Apple Watch" else ""
            res = (
                f"There are {p_cnt:,} {target_product} service cases{note_str} in the current dataset "
                f"({p_pct:.1f}% of total dataset volume). The main failure mode for {target_product} is {top_fail}."
            )
            return sanitize_text(res)

    # General failure mode inquiry (e.g. "battery failure", "display failure", "keyboard failure")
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
                f"{f_mode} accounts for {f_cnt:,} service cases ({f_pct:.1f}% of all records). "
                f"{top_affected} is the most affected product with {top_affected_cnt:,} cases."
            )
            return sanitize_text(res)

    # Unrelated question fallback
    return "I don't have enough verified information in the current service records to answer that accurately."

if __name__ == "__main__":
    df = load_data()
    test_questions = [
        "Which product has the highest failure rate?",
        "Which product has the most service cases?",
        "How many MacBook Pro cases are there?",
        "How many MacBook Air cases are there?",
        "What is the main failure for MacBook Pro?",
        "What is the main failure for Apple Watch?",
        "Compare MacBook Pro and MacBook Air.",
        "What is the most common failure mode?",
        "How many Apple Watch cases are there?",
        "What is the capital of France?",
        "What is its main failure?",
        "Compare that with MacBook Air"
    ]
    history = []
    for tq in test_questions:
        print(f"Q: {tq}")
        ans = process_copilot_query(tq, history, df)
        print(f"A: {ans}\n")
        if "capital" not in tq:
            history.append({"role": "user", "content": tq})
            history.append({"role": "assistant", "content": ans})
