"""
Enhanced sample data generator with multiple Indian states and districts
"""

import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import random
import numpy as np

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

# Define multiple Indian states with their major districts
STATES_DISTRICTS = {
    "Karnataka": [
        ("Bangalore Urban", "560001"), ("Mysore", "570001"), ("Hubli-Dharwad", "580001"),
        ("Mangalore", "575001"), ("Belgaum", "590001"), ("Gulbarga", "585001")
    ],
    "Tamil Nadu": [
        ("Chennai", "600001"), ("Coimbatore", "641001"), ("Madurai", "625001"),
        ("Salem", "636001"), ("Tiruchirappalli", "620001"), ("Tirunelveli", "627001")
    ],
    "Maharashtra": [
        ("Mumbai", "400001"), ("Pune", "411001"), ("Nagpur", "440001"),
        ("Nashik", "422001"), ("Aurangabad", "431001"), ("Solapur", "413001")
    ],
    "Gujarat": [
        ("Ahmedabad", "380001"), ("Surat", "395001"), ("Vadodara", "390001"),
        ("Rajkot", "360001"), ("Bhavnagar", "364001"), ("Jamnagar", "361001")
    ],
    "Uttar Pradesh": [
        ("Lucknow", "226001"), ("Kanpur", "208001"), ("Ghaziabad", "201001"),
        ("Agra", "282001"), ("Meerut", "250001"), ("Varanasi", "221001")
    ],
    "West Bengal": [
        ("Kolkata", "700001"), ("Howrah", "711001"), ("Durgapur", "713201"),
        ("Asansol", "713301"), ("Siliguri", "734001"), ("Malda", "732101")
    ],
    "Rajasthan": [
        ("Jaipur", "302001"), ("Jodhpur", "342001"), ("Kota", "324001"),
        ("Bikaner", "334001"), ("Udaipur", "313001"), ("Ajmer", "305001")
    ],
    "Andhra Pradesh": [
        ("Visakhapatnam", "530001"), ("Vijayawada", "520001"), ("Guntur", "522001"),
        ("Nellore", "524001"), ("Kurnool", "518001"), ("Rajahmundry", "533001")
    ]
}

def generate_multi_state_data():
    """Generate comprehensive sample data with multiple states"""
    
    print("Generating enhanced sample data with multiple Indian states...")
    
    # Ensure datasets directory exists
    datasets_dir = Path("datasets")
    datasets_dir.mkdir(exist_ok=True)
    
    # Generate data for 45 days
    start_date = datetime(2024, 1, 1)
    num_days = 45
    
    enrol_data = []
    demo_data = []
    bio_data = []
    
    for day in range(num_days):
        current_date = start_date + timedelta(days=day)
        date_str = current_date.strftime("%Y-%m-%d")
        
        for state, districts in STATES_DISTRICTS.items():
            for district, pincode in districts:
                # Base values with state-specific multipliers
                state_multiplier = {
                    "Maharashtra": 1.5,   # Higher activity in Maharashtra
                    "Uttar Pradesh": 1.4,
                    "Karnataka": 1.2,
                    "Tamil Nadu": 1.3,
                    "Gujarat": 1.1,
                    "West Bengal": 1.0,
                    "Rajasthan": 0.9,
                    "Andhra Pradesh": 0.8
                }.get(state, 1.0)
                
                # District size factor
                major_cities = ["Mumbai", "Chennai", "Bangalore Urban", "Kolkata", "Ahmedabad", "Pune"]
                district_factor = 2.0 if district in major_cities else 1.0
                
                # Add some randomness and trends
                trend_factor = 1 + (day * 0.002)  # Slight upward trend
                noise = random.uniform(0.8, 1.2)  # ±20% noise
                
                base_multiplier = state_multiplier * district_factor * trend_factor * noise
                
                # Generate enrolment data
                age_0_5 = max(10, int(45 * base_multiplier + random.randint(-10, 15)))
                age_5_17 = max(20, int(112 * base_multiplier + random.randint(-25, 35)))
                age_18_greater = max(50, int(203 * base_multiplier + random.randint(-40, 60)))
                
                enrol_data.append({
                    "date": date_str,
                    "state": state,
                    "district": district,
                    "pincode": pincode,
                    "age_0_5": age_0_5,
                    "age_5_17": age_5_17,
                    "age_18_greater": age_18_greater
                })
                
                # Generate demographic data
                demo_age_5_17 = max(10, int(34 * base_multiplier + random.randint(-8, 12)))
                demo_age_17_ = max(20, int(156 * base_multiplier + random.randint(-30, 40)))
                
                demo_data.append({
                    "date": date_str,
                    "state": state,
                    "district": district,
                    "pincode": pincode,
                    "demo_age_5_17": demo_age_5_17,
                    "demo_age_17_": demo_age_17_
                })
                
                # Generate biometric data
                bio_age_5_17 = max(5, int(12 * base_multiplier + random.randint(-3, 8)))
                bio_age_17_ = max(15, int(87 * base_multiplier + random.randint(-15, 25)))
                
                bio_data.append({
                    "date": date_str,
                    "state": state,
                    "district": district,
                    "pincode": pincode,
                    "bio_age_5_17": bio_age_5_17,
                    "bio_age_17_": bio_age_17_
                })
    
    # Add some anomalies for testing
    print("Injecting anomalies for testing...")
    
    # Inject spike in Mumbai on day 15
    mumbai_rows = [row for row in enrol_data if row["district"] == "Mumbai" and row["date"] == "2024-01-15"]
    for row in mumbai_rows:
        row["age_5_17"] = int(row["age_5_17"] * 3.5)  # Major spike
    
    # Inject drop in Chennai on day 20
    chennai_rows = [row for row in demo_data if row["district"] == "Chennai" and row["date"] == "2024-01-20"]
    for row in chennai_rows:
        row["demo_age_5_17"] = int(row["demo_age_5_17"] * 0.3)  # Major drop
    
    # Inject bio failure loop in Bangalore on days 25-30
    for day_offset in range(5):
        date = (datetime(2024, 1, 25) + timedelta(days=day_offset)).strftime("%Y-%m-%d")
        blr_rows = [row for row in bio_data if row["district"] == "Bangalore Urban" and row["date"] == date]
        for row in blr_rows:
            row["bio_age_5_17"] = int(row["bio_age_5_17"] * 2.5)  # Bio failure spike
    
    # Save to CSV files
    enrol_df = pd.DataFrame(enrol_data)
    demo_df = pd.DataFrame(demo_data)
    bio_df = pd.DataFrame(bio_data)
    
    enrol_file = datasets_dir / "api_data_aadhar_enrolment_sample.csv"
    demo_file = datasets_dir / "api_data_aadhar_demographic_sample.csv"
    bio_file = datasets_dir / "api_data_aadhar_biometric_sample.csv"
    
    enrol_df.to_csv(enrol_file, index=False)
    demo_df.to_csv(demo_file, index=False)
    bio_df.to_csv(bio_file, index=False)
    
    print(f"✅ Generated {len(enrol_df)} rows of enrolment data → {enrol_file}")
    print(f"✅ Generated {len(demo_df)} rows of demographic data → {demo_file}")
    print(f"✅ Generated {len(bio_df)} rows of biometric data → {bio_file}")
    
    # Summary statistics
    print(f"\n📊 Data Summary:")
    print(f"   • States: {len(STATES_DISTRICTS)} ({', '.join(STATES_DISTRICTS.keys())})")
    print(f"   • Districts: {sum(len(districts) for districts in STATES_DISTRICTS.values())}")
    print(f"   • Date range: {start_date.strftime('%Y-%m-%d')} to {(start_date + timedelta(days=num_days-1)).strftime('%Y-%m-%d')}")
    print(f"   • Total rows per dataset: {len(enrol_df):,}")
    print(f"   • Anomalies injected: 3 (Mumbai spike, Chennai drop, Bangalore bio-failure)")

if __name__ == "__main__":
    generate_multi_state_data()
    print("\n🎉 Enhanced sample data generation complete!")
    print("Restart the Streamlit app to see all states in the filter.")