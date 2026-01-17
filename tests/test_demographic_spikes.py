#!/usr/bin/env python3
"""
ASIE Demographic Spike Validation Test
Quick test to verify demographic spike detection for Sindhudurg district
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__)))

from asie.loader import load_csv_data
import pandas as pd

def test_sindhudurg_spikes():
    """Test demographic spikes specifically for Sindhudurg district"""
    print("🔍 ASIE Demographic Spike Detection Test")
    print("=" * 50)
    
    try:
        # Load demographic data
        print("📊 Loading demographic data...")
        demo_df = load_csv_data('demographic')
        print(f"✅ Loaded {len(demo_df):,} demographic records")
        
        # Filter for Maharashtra > Sindhudurg
        print("\n🎯 Filtering for Maharashtra > Sindhudurg...")
        sindhudurg_data = demo_df[
            (demo_df['state'].str.contains('maharashtra', case=False, na=False)) &
            (demo_df['district'].str.contains('sindhudurg', case=False, na=False))
        ]
        
        if sindhudurg_data.empty:
            print("❌ No data found for Maharashtra > Sindhudurg")
            print("\n🔍 Available Maharashtra districts:")
            mh_data = demo_df[demo_df['state'].str.contains('maharashtra', case=False, na=False)]
            if not mh_data.empty:
                districts = mh_data['district'].unique()[:10]  # Show first 10
                for district in districts:
                    print(f"   • {district}")
            return
        
        print(f"✅ Found {len(sindhudurg_data)} records for Sindhudurg")
        
        # Analyze demographic signals
        print("\n📈 Analyzing ALL demographic signals for spikes...")
        
        # Get all demographic columns (not just age-related)
        demo_signals = [col for col in sindhudurg_data.columns 
                       if col not in ['date', 'state', 'district'] and col.startswith('demo_')]
        print(f"📊 Found {len(demo_signals)} demographic signals")
        
        spikes_found = []
        
        for signal in demo_signals:
            signal_data = sindhudurg_data[signal].dropna()
            if len(signal_data) < 3:
                continue
                
            # Calculate comprehensive statistics
            mean_val = signal_data.mean()
            std_val = signal_data.std()
            max_val = signal_data.max()
            recent_vals = signal_data.tail(3).tolist()
            recent_max = max(recent_vals) if recent_vals else 0
            
            # Enhanced Z-score calculation
            z_score = abs(max_val - mean_val) / std_val if std_val > 0 else 0
            
            # Multiple spike detection criteria
            spike_detected = False
            reasons = []
            
            # Criterion 1: 3x baseline spike
            if max_val > mean_val * 3:
                spike_detected = True
                reasons.append(f"3x baseline: {max_val:.0f} > {mean_val:.1f}")
                
            # Criterion 2: High absolute value (>30 for any demographic signal)
            if max_val > 30:
                spike_detected = True
                reasons.append(f"High absolute: {max_val:.0f}")
            
            # Criterion 3: Statistical outlier (Z-score > 2)
            if z_score > 2:
                spike_detected = True
                reasons.append(f"Statistical outlier: {z_score:.1f}σ")
                
            # Criterion 4: Recent spike (any recent value > 2x mean)
            if any(val > mean_val * 2 for val in recent_vals if val > 0):
                spike_detected = True
                reasons.append("Recent spike detected")
            
            # Always show signals with any activity
            if max_val > 0:
                print(f"\n   📊 {signal}:")
                print(f"      Mean: {mean_val:.1f}, Max: {max_val:.0f}, Std: {std_val:.1f}")
                print(f"      Z-score: {z_score:.2f}, Recent 3: {recent_vals}")
                
                if spike_detected:
                    spikes_found.append({
                        'signal': signal,
                        'max_value': max_val,
                        'mean_value': mean_val,
                        'z_score': z_score,
                        'spike_ratio': max_val / mean_val if mean_val > 0 else 0,
                        'reasons': reasons,
                        'recent_values': recent_vals
                    })
                    print(f"      🚨 SPIKE DETECTED: {'; '.join(reasons)}")
                else:
                    print(f"      ✅ No spike (max={max_val:.0f}, mean={mean_val:.1f})")
        
        # Summary
        print(f"\n🎯 SUMMARY:")
        print(f"   📊 Signals analyzed: {len(demo_signals)}")
        print(f"   🚨 Spikes detected: {len(spikes_found)}")
        
        if spikes_found:
            print(f"\n🔥 DETECTED SPIKES:")
            for i, spike in enumerate(spikes_found, 1):
                print(f"   {i}. {spike['signal']}: {spike['max_value']:.0f} (↑{spike['spike_ratio']:.1f}x, Z={spike['z_score']:.1f}σ)")
                print(f"      Reasons: {', '.join(spike['reasons'])}")
                print(f"      Recent: {spike['recent_values']}")
        else:
            print(f"   ℹ️  No demographic spikes detected with current criteria")
            
        print(f"\n📋 Detection criteria used:")
        print(f"   • Value > 3x baseline mean")
        print(f"   • Absolute value > 30")
        print(f"   • Z-score > 2.0")
        print(f"   • Recent value > 2x mean")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_sindhudurg_spikes()