import pandas as pd
import numpy as np
import random
import uuid
import string
from datetime import datetime, timedelta
import os

def generate_synthetic_data(num_records=12000):
    products = {
        'MacBook Air': 0.15,
        'MacBook Pro': 0.20,
        'iPhone': 0.35,
        'iPad Pro': 0.12,
        'Apple Watch': 0.10,
        'AirPods': 0.08
    }

    # Model definition with relative weights (higher weight = older/more common)
    models = {
        'MacBook Air': [
            {'name': 'MacBook Air 13-inch (2010)', 'weight': 0.05, 'warranty_prob': 0.01},
            {'name': 'MacBook Air 13-inch (2015)', 'weight': 0.15, 'warranty_prob': 0.05},
            {'name': 'MacBook Air 13-inch Retina (2018)', 'weight': 0.20, 'warranty_prob': 0.10},
            {'name': 'MacBook Air 13-inch Intel (2020)', 'weight': 0.25, 'warranty_prob': 0.20},
            {'name': 'MacBook Air 13-inch M1 (2020)', 'weight': 0.20, 'warranty_prob': 0.30},
            {'name': 'MacBook Air 13-inch M2 (2022)', 'weight': 0.10, 'warranty_prob': 0.60},
            {'name': 'MacBook Air 15-inch M3 (2024)', 'weight': 0.04, 'warranty_prob': 0.90},
            {'name': 'MacBook Air 13-inch M4 (2025)', 'weight': 0.01, 'warranty_prob': 0.98}
        ],
        'MacBook Pro': [
            {'name': 'MacBook Pro 15-inch Intel (2009)', 'weight': 0.02, 'warranty_prob': 0.00},
            {'name': 'MacBook Pro 13-inch Intel (2020)', 'weight': 0.25, 'warranty_prob': 0.15},
            {'name': 'MacBook Pro 13-inch M1 (2020)', 'weight': 0.25, 'warranty_prob': 0.25},
            {'name': 'MacBook Pro 14-inch M1 Pro/Max (2021)', 'weight': 0.20, 'warranty_prob': 0.35},
            {'name': 'MacBook Pro 16-inch M1 Pro/Max (2021)', 'weight': 0.15, 'warranty_prob': 0.35},
            {'name': 'MacBook Pro 14-inch M2 Pro/Max (2023)', 'weight': 0.10, 'warranty_prob': 0.70},
            {'name': 'MacBook Pro 14-inch M4 Pro/Max (2024)', 'weight': 0.02, 'warranty_prob': 0.90},
            {'name': 'MacBook Pro 14-inch M5 Pro/Max (2026*)', 'weight': 0.01, 'warranty_prob': 1.0}
        ],
        'iPhone': [
            {'name': 'iPhone 11 (2019)', 'weight': 0.20, 'warranty_prob': 0.05},
            {'name': 'iPhone 12 (2020)', 'weight': 0.22, 'warranty_prob': 0.10},
            {'name': 'iPhone 13 (2021)', 'weight': 0.25, 'warranty_prob': 0.20},
            {'name': 'iPhone 14 (2022)', 'weight': 0.18, 'warranty_prob': 0.45},
            {'name': 'iPhone 15 (2023)', 'weight': 0.10, 'warranty_prob': 0.80},
            {'name': 'iPhone 16 (2024)', 'weight': 0.04, 'warranty_prob': 0.95},
            {'name': 'iPhone 17 (2025)', 'weight': 0.01, 'warranty_prob': 0.99}
        ],
        'iPad Pro': [
            {'name': 'iPad Pro 12.9-inch (1st generation) (2015)', 'weight': 0.15, 'warranty_prob': 0.02},
            {'name': 'iPad Pro 10.5-inch (2017)', 'weight': 0.20, 'warranty_prob': 0.05},
            {'name': 'iPad Pro 11-inch (1st generation) (2018)', 'weight': 0.25, 'warranty_prob': 0.10},
            {'name': 'iPad Pro 12.9-inch (5th generation, M1) (2021)', 'weight': 0.25, 'warranty_prob': 0.30},
            {'name': 'iPad Pro 11-inch (M4) (2024)', 'weight': 0.10, 'warranty_prob': 0.90},
            {'name': 'iPad Pro 13-inch (M5) (2025*)', 'weight': 0.05, 'warranty_prob': 0.99}
        ],
        'Apple Watch': [
            {'name': 'Apple Watch (1st generation) (2015)', 'weight': 0.05, 'warranty_prob': 0.00},
            {'name': 'Apple Watch Series 3 (2017)', 'weight': 0.20, 'warranty_prob': 0.02},
            {'name': 'Apple Watch Series 5 (2019)', 'weight': 0.25, 'warranty_prob': 0.10},
            {'name': 'Apple Watch Series 6 (2020)', 'weight': 0.25, 'warranty_prob': 0.15},
            {'name': 'Apple Watch Series 8 (2022)', 'weight': 0.15, 'warranty_prob': 0.50},
            {'name': 'Apple Watch Series 9 (2023)', 'weight': 0.08, 'warranty_prob': 0.85},
            {'name': 'Apple Watch Series 10 (2024)', 'weight': 0.02, 'warranty_prob': 0.95}
        ],
        'AirPods': [
            {'name': 'AirPods (1st generation) (2016)', 'weight': 0.10, 'warranty_prob': 0.02},
            {'name': 'AirPods (2nd generation) (2019)', 'weight': 0.30, 'warranty_prob': 0.10},
            {'name': 'AirPods (3rd generation) (2021)', 'weight': 0.25, 'warranty_prob': 0.30},
            {'name': 'AirPods Pro (1st generation) (2019)', 'weight': 0.20, 'warranty_prob': 0.15},
            {'name': 'AirPods Pro 2 with USB-C (2023)', 'weight': 0.10, 'warranty_prob': 0.80},
            {'name': 'AirPods 4 (2024)', 'weight': 0.03, 'warranty_prob': 0.95},
            {'name': 'AirPods 4 with Active Noise Cancellation (2024)', 'weight': 0.02, 'warranty_prob': 0.95}
        ]
    }

    failure_modes_distribution = {
        'MacBook Pro': {'Display Failure': 0.3, 'Battery Failure': 0.25, 'Keyboard Failure': 0.2, 'Thermal/Overheating': 0.1, 'Motherboard Failure': 0.1, 'Other': 0.05},
        'MacBook Air': {'Battery Failure': 0.35, 'Display Failure': 0.2, 'Keyboard Failure': 0.15, 'Thermal/Overheating': 0.1, 'Storage Failure': 0.1, 'Other': 0.1},
        'iPhone': {'Battery Failure': 0.4, 'Display Failure': 0.25, 'Camera Failure': 0.1, 'Charging Failure': 0.1, 'Connectivity Failure': 0.05, 'Software Issue': 0.05, 'Other': 0.05},
        'iPad Pro': {'Display Failure': 0.35, 'Battery Failure': 0.3, 'Charging Failure': 0.15, 'Touch Issue': 0.1, 'Connectivity Failure': 0.05, 'Other': 0.05},
        'Apple Watch': {'Battery Failure': 0.45, 'Display Failure': 0.2, 'Sensor Failure': 0.15, 'Charging Failure': 0.1, 'Connectivity Failure': 0.05, 'Other': 0.05},
        'AirPods': {'Battery Failure': 0.4, 'Audio Failure': 0.35, 'Connectivity Failure': 0.15, 'Charging Failure': 0.05, 'Other': 0.05}
    }
    
    symptoms_map = {
        'Display Failure': ["Screen flickers intermittently", "Horizontal lines on display", "Black screen on wake", "Dead pixels near edge", "Cracked screen", "Touch unresponsive in areas"],
        'Battery Failure': ["Battery drains quickly", "Device shuts down at 20%", "Battery swelling", "Won't hold charge", "Service battery warning"],
        'Keyboard Failure': ["Keys sticking", "Spacebar unresponsive", "Multiple key inputs on single press", "Keys feel mushy"],
        'Thermal/Overheating': ["Device gets extremely hot", "Fans running at max RPM constantly", "Thermal throttling under low load"],
        'Motherboard Failure': ["No power", "Kernel panics frequently", "Fails to POST"],
        'Storage Failure': ["Flashing folder on boot", "Cannot read from SSD", "Corrupted file system"],
        'Camera Failure': ["Camera app black screen", "Focus not working", "Blurry images", "OIS rattling noise"],
        'Charging Failure': ["Only charges at specific angle", "Port feels loose", "Not recognizing charger", "Wireless charging not engaging"],
        'Audio Failure': ["Distorted sound from left speaker", "No sound from right pod", "Microphone not picking up voice", "ANC not working properly"],
        'Connectivity Failure': ["Bluetooth drops randomly", "Cannot connect to WiFi", "AirDrop not finding devices", "No cellular service"],
        'Sensor Failure': ["Heart rate not tracking", "Step counter frozen", "ECG fails to read", "Face ID not available"],
        'Touch Issue': ["Ghost touching", "Apple Pencil skipping", "Unresponsive to touch gestures"],
        'Software Issue': ["Boot loop", "Stuck on Apple logo", "Apps crashing frequently"],
        'Other': ["Scratched casing", "Software update failed", "Customer states device feels slow"]
    }
    
    fixes_map = {
        'Display Failure': ["Replaced display assembly", "Reseated display cable", "Replaced clamshell"],
        'Battery Failure': ["Replaced battery module", "Replaced top case with battery", "Battery calibration performed"],
        'Keyboard Failure': ["Replaced top case", "Cleaned under keycaps", "Replaced butterfly mechanism"],
        'Thermal/Overheating': ["Applied new thermal paste", "Replaced fan assembly", "Cleaned vents"],
        'Motherboard Failure': ["Replaced logic board", "Performed component level repair"],
        'Storage Failure': ["Replaced SSD logic board", "Erased and reinstalled macOS"],
        'Camera Failure': ["Replaced camera module", "Replaced rear glass and camera system"],
        'Charging Failure': ["Replaced lightning port/USB-C board", "Cleaned charging port"],
        'Audio Failure': ["Replaced speaker module", "Replaced right AirPod", "Cleaned speaker mesh"],
        'Connectivity Failure': ["Replaced antenna module", "Reset network settings"],
        'Sensor Failure': ["Replaced sensor array", "Replaced logic board"],
        'Touch Issue': ["Replaced display assembly", "Reseated digitizer cable"],
        'Software Issue': ["DFU restore completed", "Flashed firmware"],
        'Other': ["Cosmetic repair", "OS restore completed", "Cannot reproduce issue"]
    }
    
    outcomes = ["Repaired", "Replaced", "Returned Unrepaired", "Pending Parts"]
    delay_reasons = ["None", "Awaiting Customer Approval", "Part Backordered", "Escalated to Engineering"]

    def generate_serial():
        chars = string.ascii_uppercase + string.digits
        return ''.join(random.choices(chars, k=10))

    start_date = datetime(2025, 1, 1)
    end_date = datetime(2026, 8, 15)
    days_range = (end_date - start_date).days

    records = []
    
    for i in range(num_records):
        record_id = f"SR-{uuid.uuid4().hex[:8].upper()}"
        
        # Select category
        prod_cats = list(products.keys())
        prod_weights = list(products.values())
        category = random.choices(prod_cats, weights=prod_weights, k=1)[0]
        
        # Select specific model
        model_list = models[category]
        m_names = [m['name'] for m in model_list]
        m_weights = [m['weight'] for m in model_list]
        selected_model_dict = random.choices(model_list, weights=m_weights, k=1)[0]
        specific_model = selected_model_dict['name']
        warranty_prob = selected_model_dict['warranty_prob']
        
        # Warranty determination
        warranty_status = "In Warranty" if random.random() < warranty_prob else "Out of Warranty"
        
        # Serial Number
        serial_range = generate_serial()
        
        # Date selection
        date_offset = random.randint(0, days_range)
        service_date = start_date + timedelta(days=date_offset)
        
        # Adjust failure mode probabilities based on model age/type
        modes = list(failure_modes_distribution[category].keys())
        weights = list(failure_modes_distribution[category].values())
        
        if "Intel" in specific_model or "2015" in specific_model or "2018" in specific_model:
            if 'Keyboard Failure' in modes:
                idx = modes.index('Keyboard Failure')
                weights[idx] += 0.3
            if 'Thermal/Overheating' in modes:
                idx = modes.index('Thermal/Overheating')
                weights[idx] += 0.2
                
        if "2015" in specific_model or "2016" in specific_model or "2017" in specific_model or "2018" in specific_model or "2019" in specific_model:
            if 'Battery Failure' in modes:
                idx = modes.index('Battery Failure')
                weights[idx] += 0.4
                
        total = sum(weights)
        weights = [w/total for w in weights]
                
        failure_mode = random.choices(modes, weights=weights, k=1)[0]
        symptom = random.choice(symptoms_map.get(failure_mode, symptoms_map['Other']))
        fix = random.choice(fixes_map.get(failure_mode, fixes_map['Other']))
        
        if failure_mode in ['Motherboard Failure', 'Thermal/Overheating', 'Battery Failure']:
            severity = random.choices(['High', 'Critical'], weights=[0.7, 0.3])[0]
        else:
            severity = random.choices(['Low', 'Medium', 'High'], weights=[0.3, 0.5, 0.2])[0]
            
        repair_status = random.choices(['Resolved', 'In Progress', 'Open'], weights=[0.8, 0.1, 0.1])[0]
        
        service_outcome = random.choices(outcomes, weights=[0.75, 0.15, 0.05, 0.05])[0]
        if repair_status != "Resolved":
            service_outcome = "Pending Parts"
            
        delay_reason = "None"
        if service_outcome == "Pending Parts" or repair_status == "In Progress":
            delay_reason = random.choices(delay_reasons[1:], weights=[0.4, 0.5, 0.1])[0]
        
        records.append({
            'record_id': record_id,
            'product_category': category,
            'product_model': specific_model,
            'serial_range': serial_range,
            'service_date': service_date.strftime('%Y-%m-%d'),
            'symptom_text': f"Customer reports: {symptom}.",
            'failure_mode': failure_mode,
            'warranty_status': warranty_status,
            'fix_text': f"Technician notes: {fix}.",
            'service_outcome': service_outcome,
            'delay_reason': delay_reason,
            'severity': severity,
            'repair_status': repair_status
        })
        
    df = pd.DataFrame(records)
    # Sort by date
    df = df.sort_values(by='service_date').reset_index(drop=True)
    
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/service_notes.csv', index=False)
    print(f"Generated {len(df)} records at data/service_notes.csv")

if __name__ == '__main__':
    generate_synthetic_data(12000)
