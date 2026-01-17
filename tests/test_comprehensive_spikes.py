#!/usr/bin/env python3
"""
ASIE Comprehensive Spike Detection Test
Check for spikes across multiple Maharashtra districts
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__)))

from asie.loader import load_csv_data
import pandas as pd

def test_maharashtra_comprehensive():
    """Test for spikes across Maharashtra districts"""
    print("🔍 ASIE Comprehensive Maharashtra Spike Detection")
    print("=" * 60)
    
    try:
        # Load all datasets
        print("📊 Loading all datasets...")
        demo_df = load_csv_data('demographic')
        enrol_df = load_csv_data('enrolment') 
        bio_df = load_csv_data('biometric')
        
        print(f"✅ Loaded demographic: {len(demo_df):,} records")
        print(f"✅ Loaded enrolment: {len(enrol_df):,} records") 
        print(f"✅ Loaded biometric: {len(bio_df):,} records")
        
        # Filter for Maharashtra
        datasets = {
            'demographic': demo_df,
            'enrolment': enrol_df,
            'biometric': bio_df
        }
        
        all_spikes = []
        
        for dataset_name, df in datasets.items():
            print(f"\n🎯 Analyzing {dataset_name} data for Maharashtra...")
            
            mh_data = df[df['state'].str.contains('maharashtra', case=False, na=False)]
            if mh_data.empty:
                continue
                
            districts = mh_data['district'].unique()[:5]  # Check first 5 districts
            print(f"📍 Checking districts: {list(districts)}")
            
            for district in districts:
                district_data = mh_data[mh_data['district'].str.contains(district, case=False, na=False)]
                if district_data.empty:
                    continue
                    
                # Get all numeric signals for this dataset
                numeric_cols = [col for col in district_data.columns 
                              if col not in ['date', 'state', 'district'] 
                              and district_data[col].dtype in ['int64', 'float64']]
                
                district_spikes = []
                
                for signal in numeric_cols:
                    signal_data = district_data[signal].dropna()
                    if len(signal_data) < 3:
                        continue
                        
                    mean_val = signal_data.mean()
                    max_val = signal_data.max()
                    std_val = signal_data.std()
                    
                    # Skip if no variance
                    if max_val == 0 or mean_val == 0:
                        continue
                    
                    z_score = abs(max_val - mean_val) / std_val if std_val > 0 else 0
                    
                    # Spike detection criteria
                    spike_detected = False
                    reasons = []
                    
                    if max_val > mean_val * 3:
                        spike_detected = True
                        reasons.append(f"3x baseline ({max_val:.0f} > {mean_val:.1f})")
                        
                    if max_val > 50:
                        spike_detected = True
                        reasons.append(f"High absolute ({max_val:.0f})")
                        
                    if z_score > 3:
                        spike_detected = True
                        reasons.append(f"Statistical outlier ({z_score:.1f}σ)")
                    
                    if spike_detected:
                        spike_info = {
                            'dataset': dataset_name,
                            'district': district,
                            'signal': signal,
                            'max_value': max_val,
                            'mean_value': mean_val,
                            'z_score': z_score,
                            'spike_ratio': max_val / mean_val,
                            'reasons': reasons
                        }
                        district_spikes.append(spike_info)
                        all_spikes.append(spike_info)
                
                if district_spikes:
                    print(f"\n   🚨 {district}: {len(district_spikes)} spikes found")
                    for spike in district_spikes[:3]:  # Show top 3
                        print(f"      • {spike['signal']}: {spike['max_value']:.0f} (↑{spike['spike_ratio']:.1f}x, Z={spike['z_score']:.1f}σ)")
        
        # Overall summary
        print(f"\n🎯 COMPREHENSIVE SUMMARY:")
        print(f"   🚨 Total spikes found: {len(all_spikes)}")
        
        if all_spikes:
            # Group by dataset
            by_dataset = {}
            for spike in all_spikes:
                dataset = spike['dataset']
                if dataset not in by_dataset:
                    by_dataset[dataset] = []
                by_dataset[dataset].append(spike)
            
            print(f"\n📊 SPIKES BY DATASET:")
            for dataset, spikes in by_dataset.items():
                print(f"   {dataset}: {len(spikes)} spikes")
                
                # Show top spikes
                top_spikes = sorted(spikes, key=lambda x: x['spike_ratio'], reverse=True)[:3]
                for spike in top_spikes:
                    print(f"      • {spike['district']} - {spike['signal']}: {spike['max_value']:.0f} (↑{spike['spike_ratio']:.1f}x)")
            
            # Show biggest spikes overall
            print(f"\n🔥 TOP 10 BIGGEST SPIKES:")
            top_all = sorted(all_spikes, key=lambda x: x['spike_ratio'], reverse=True)[:10]
            for i, spike in enumerate(top_all, 1):
                print(f"   {i}. {spike['district']} - {spike['signal']} ({spike['dataset']})")
                print(f"      Value: {spike['max_value']:.0f}, Ratio: ↑{spike['spike_ratio']:.1f}x, Z-score: {spike['z_score']:.1f}σ")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_maharashtra_comprehensive()