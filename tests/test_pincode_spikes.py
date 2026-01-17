#!/usr/bin/env python3

"""
Test PIN code-level spike detection for Sindhudurg district
"""

import pandas as pd
import logging
from asie.loader import load_csv_data

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_sindhudurg_pincode_spikes():
    """Test PIN code-level spike detection for Sindhudurg"""
    
    try:
        # Load demographic data
        demo_df = load_csv_data('demographic')
        logger.info(f"Loaded {len(demo_df):,} demographic records")
        
        # Filter for Maharashtra Sindhudurg
        maharashtra_data = demo_df[demo_df['state'].str.contains('Maharashtra', case=False, na=False)]
        sindhudurg_data = maharashtra_data[maharashtra_data['district'].str.contains('Sindhudurg', case=False, na=False)]
        
        logger.info(f"Found {len(sindhudurg_data):,} records for Maharashtra Sindhudurg")
        
        if len(sindhudurg_data) == 0:
            logger.warning("No Sindhudurg data found!")
            return
        
        # Check available PIN codes
        if 'pincode' in sindhudurg_data.columns:
            pincodes = sindhudurg_data['pincode'].dropna().unique()
            logger.info(f"PIN codes in Sindhudurg: {len(pincodes)} unique codes")
            
            # Analyze each PIN code separately
            demographic_signals = ['demo_age_5_17', 'demo_age_17_']
            
            all_spikes = []
            
            for pincode in pincodes:
                if str(pincode) in ['nan', 'None', ''] or len(str(pincode)) < 4:
                    continue
                    
                pincode_data = sindhudurg_data[sindhudurg_data['pincode'] == pincode]
                
                if len(pincode_data) < 3:
                    continue
                
                logger.info(f"\n=== Analyzing PIN code {pincode} ===")
                logger.info(f"Records for PIN {pincode}: {len(pincode_data)}")
                
                for signal in demographic_signals:
                    if signal in pincode_data.columns:
                        signal_data = pincode_data[signal].dropna()
                        
                        if len(signal_data) == 0:
                            continue
                        
                        # Calculate spike metrics
                        max_val = signal_data.max()
                        mean_val = signal_data.mean()
                        median_val = signal_data.median()
                        std_val = signal_data.std()
                        
                        # Spike detection criteria
                        is_spike = (max_val > mean_val * 3) or (max_val > 50) or (max_val > median_val * 5)
                        
                        if is_spike:
                            spike_info = {
                                'pincode': pincode,
                                'signal': signal,
                                'max_value': max_val,
                                'mean_value': mean_val,
                                'median_value': median_val,
                                'std_value': std_val,
                                'spike_ratio': max_val / mean_val if mean_val > 0 else float('inf'),
                                'z_score': (max_val - mean_val) / std_val if std_val > 0 else 0
                            }
                            all_spikes.append(spike_info)
                            
                            logger.info(f"🚨 SPIKE DETECTED in PIN {pincode}:")
                            logger.info(f"   Signal: {signal}")
                            logger.info(f"   Max Value: {max_val}")
                            logger.info(f"   Mean Value: {mean_val:.1f}")
                            logger.info(f"   Spike Ratio: {max_val/mean_val:.1f}x" if mean_val > 0 else "   Spike Ratio: ∞")
                            logger.info(f"   Z-Score: {(max_val - mean_val) / std_val:.1f}" if std_val > 0 else "   Z-Score: ∞")
                        else:
                            logger.info(f"   {signal} PIN {pincode}: Max={max_val}, Mean={mean_val:.1f} - No spike")
            
            # Summary
            logger.info(f"\n=== SINDHUDURG SPIKE SUMMARY ===")
            logger.info(f"Total spikes found across all PIN codes: {len(all_spikes)}")
            
            if all_spikes:
                logger.info("\nAll detected spikes:")
                for spike in sorted(all_spikes, key=lambda x: x['max_value'], reverse=True):
                    logger.info(f"  PIN {spike['pincode']}: {spike['signal']} = {spike['max_value']} (↑{spike['spike_ratio']:.1f}x)")
            
            # Specifically check for the reported values (480, 411, 204)
            target_values = [480, 411, 204]
            logger.info(f"\n=== CHECKING FOR REPORTED VALUES {target_values} ===")
            
            for target in target_values:
                found_matches = []
                for pincode in pincodes:
                    if str(pincode) in ['nan', 'None', ''] or len(str(pincode)) < 4:
                        continue
                    
                    pincode_data = sindhudurg_data[sindhudurg_data['pincode'] == pincode]
                    
                    for signal in demographic_signals:
                        if signal in pincode_data.columns:
                            signal_data = pincode_data[signal].dropna()
                            if len(signal_data) > 0:
                                max_val = signal_data.max()
                                if abs(max_val - target) < 5:  # Allow small variance
                                    found_matches.append({
                                        'pincode': pincode,
                                        'signal': signal,
                                        'value': max_val
                                    })
                
                if found_matches:
                    logger.info(f"  Found value ~{target}:")
                    for match in found_matches:
                        logger.info(f"    PIN {match['pincode']}: {match['signal']} = {match['value']}")
                else:
                    logger.info(f"  Value {target} not found in any PIN code")
        else:
            logger.warning("No 'pincode' column found in Sindhudurg data")
        
    except Exception as e:
        logger.error(f"Error in spike detection test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_sindhudurg_pincode_spikes()