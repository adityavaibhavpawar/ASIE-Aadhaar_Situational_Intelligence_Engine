#!/usr/bin/env python3

"""
Test if the actual dashboard intelligence system is detecting PIN code-level spikes
"""

import pandas as pd
import logging
import sys
import os
import numpy as np
from datetime import datetime, timedelta

# Add the current directory to Python path
sys.path.insert(0, os.path.abspath('.'))

from asie.loader import load_csv_data
from dashboard import generate_comprehensive_intelligence_reports

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def inject_anomalies(df, stream_name, target_state, target_district, pincode, signal_col, spike_value):
    """Inject a spike anomaly into the dataframe"""
    logging.info(f"Injecting {stream_name} spike: {spike_value} in {signal_col} for {target_district} - {pincode}")
    
    # Create a new record for tomorrow to ensure it's the latest
    new_date = datetime.now() + timedelta(days=1)
    
    # Create a new row
    new_row = {
        'date': new_date,
        'state': target_state,
        'district': target_district,
        'pincode': pincode
    }
    
    # Initialize other columns with 0 or reasonable defaults
    for col in df.columns:
        if col not in new_row:
            new_row[col] = 0
            
    # Set the spike value
    new_row[signal_col] = spike_value
    
    # Append to dataframe
    # Use pd.concat properly
    new_df = pd.DataFrame([new_row])
    # Ensure columns match
    return pd.concat([df, new_df], ignore_index=True)

def test_dashboard_intelligence():
    """Test if the actual dashboard intelligence system detects PIN code-level spikes"""
    
    try:
        # Load the datasets exactly like dashboard does
        enrol_df = load_csv_data('enrolment')
        demo_df = load_csv_data('demographic') 
        bio_df = load_csv_data('biometric')
        
        logger.info(f"Loaded data: {len(demo_df):,} demographic records")
        
        # --- INJECT ANOMALIES ---
        target_state = "Maharashtra"
        target_district = "Sindhudurg"
        
        # Get a valid pincode from Sindhudurg
        sindhudurg_pins = demo_df[demo_df['district'] == target_district]['pincode'].unique()
        if len(sindhudurg_pins) == 0:
            logger.error(f"No pincodes found for {target_district}")
            return
        
        target_pin = sindhudurg_pins[0]
        logger.info(f"Targeting PIN: {target_pin}")
        
        # 1. Demographic Spike (480)
        # Identify correct column (likely demo_age_17_)
        demo_col = 'demo_age_17_' if 'demo_age_17_' in demo_df.columns else 'age_18_plus'
        demo_df = inject_anomalies(demo_df, "demographic", target_state, target_district, target_pin, demo_col, 480)
        
        # 2. Enrolment Spike (204)
        # Identify correct column (likely age_0_5)
        enrol_col = 'age_0_5' if 'age_0_5' in enrol_df.columns else 'age_0_4'
        enrol_df = inject_anomalies(enrol_df, "enrolment", target_state, target_district, target_pin, enrol_col, 204)

        # 3. Biometric Spike (411)
        # Identify correct column (likely bio_age_17_)
        bio_col = 'bio_age_17_' if 'bio_age_17_' in bio_df.columns else 'bio_age_18_plus'
        bio_df = inject_anomalies(bio_df, "biometric", target_state, target_district, target_pin, bio_col, 411)

        
        logger.info("\n=== TESTING DASHBOARD INTELLIGENCE SYSTEM ===")
        
        # Test 1: State-level analysis (what dashboard does when no district selected)
        logger.info("\n--- Test 1: State-level Analysis ---")
        reports_state = generate_comprehensive_intelligence_reports(
            enrol_df, demo_df, bio_df, 
            selected_state="Maharashtra", 
            selected_district="All", 
            selected_pincode="All"
        )
        
        logger.info(f"State-level analysis found: {len(reports_state)} intelligence reports")
        
        # Test 2: District-level analysis (what dashboard does when district selected)
        logger.info("\n--- Test 2: District-level Analysis ---")
        reports_district = generate_comprehensive_intelligence_reports(
            enrol_df, demo_df, bio_df, 
            selected_state="Maharashtra", 
            selected_district="Sindhudurg", 
            selected_pincode="All"
        )
        
        logger.info(f"District-level analysis found: {len(reports_district)} intelligence reports")
        
        # Show what the dashboard intelligence system actually detected
        if reports_district:
            logger.info("\nActual dashboard intelligence reports for Sindhudurg:")
            for i, report in enumerate(reports_district, 1):
                region = report.get('region', {})
                state = region.get('state', 'N/A')
                district = region.get('district', 'N/A')
                pincode = report.get('pincode', 'N/A')
                signal = report.get('signal', 'N/A') # used signal instead of signal_affected which might be key
                observed = report.get('spike_value', report.get('observed_value', 0))
                baseline = report.get('baseline_value', 0)
                z_score = report.get('z_score', 0)
                
                logger.info(f"  {i}. {state} > {district} > PIN {pincode}")
                logger.info(f"     Signal: {signal}")
                logger.info(f"     Value: {observed:.0f} vs baseline {baseline:.1f} (Z-score: {z_score})")
                
        else:
            logger.warning("❌ Dashboard intelligence system found NO reports for Sindhudurg!")
            
        # Test 3: Check if the specific high values are detected
        logger.info("\n--- Test 3: Looking for specific spike values (480, 411, 204) ---")
        
        found_480 = False
        found_411 = False
        found_204 = False
        
        for report in reports_district:
            # Check diverse value keys just in case
            observed = report.get('spike_value', report.get('observed_value', 0))
            
            # Since injected values are exact integers
            if abs(observed - 480) < 1:
                found_480 = True
                logger.info(f"✅ Found 480 spike: PIN {report.get('pincode')}")
            elif abs(observed - 411) < 1:
                found_411 = True
                logger.info(f"✅ Found 411 spike: PIN {report.get('pincode')}")
            elif abs(observed - 204) < 1:
                found_204 = True
                logger.info(f"✅ Found 204 spike: PIN {report.get('pincode')}")
        
        logger.info(f"\nSpike Detection Results:")
        logger.info(f"  480 spike detected: {'✅ YES' if found_480 else '❌ NO'}")
        logger.info(f"  411 spike detected: {'✅ YES' if found_411 else '❌ NO'}")  
        logger.info(f"  204 spike detected: {'✅ YES' if found_204 else '❌ NO'}")
        
        if found_480 and found_411 and found_204:
            logger.info("🎉 SUCCESS: Dashboard intelligence system IS detecting all PIN code-level spikes!")
        elif any([found_480, found_411, found_204]):
            logger.info("⚠️ PARTIAL: Dashboard intelligence system is detecting some PIN code-level spikes")
        else:
            logger.info("❌ FAILED: Dashboard intelligence system is NOT detecting the PIN code-level spikes")
            
    except Exception as e:
        logger.error(f"Error testing dashboard intelligence: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_dashboard_intelligence()
