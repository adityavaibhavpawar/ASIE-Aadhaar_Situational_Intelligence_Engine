"""
Performance Test for ASIE Pipeline

Tests performance on larger dataset and identifies bottlenecks.
"""

import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import cProfile
import pstats
import io

from asie.aggregate import create_canonical_dataset
from asie.baseline import train_all_baselines
from asie.anomaly import detect_all_anomalies
from asie.config import RANDOM_SEED


def generate_large_dataset(num_days=100, num_regions=20, num_anomalies=10):
    """Generate a larger synthetic dataset for performance testing"""
    np.random.seed(RANDOM_SEED)
    
    # Create date range
    dates = pd.date_range('2024-01-01', periods=num_days, freq='D')
    
    # Create region combinations
    states = [f'State_{i//5}' for i in range(num_regions)]
    districts = [f'District_{i%5}' for i in range(num_regions)]
    
    # Generate data for each date and region
    rows_enrol = []
    rows_demo = []
    rows_bio = []
    
    for date in dates:
        for i in range(num_regions):
            state = states[i]
            district = districts[i]
            
            # Normal ranges with some variation
            base_age_0_5 = np.random.randint(10, 30)
            base_age_5_17 = np.random.randint(40, 80)
            base_age_18_greater = np.random.randint(60, 120)
            base_demo_5_17 = np.random.randint(15, 35)
            base_demo_17_ = np.random.randint(20, 40)
            base_bio_5_17 = np.random.randint(10, 25)
            base_bio_17_ = np.random.randint(15, 30)
            
            # Inject some anomalies randomly
            if np.random.random() < (num_anomalies / (num_days * num_regions)):
                anomaly_type = np.random.choice(['spike', 'drop'])
                signal_type = np.random.choice(['age_5_17', 'demo_5_17', 'bio_5_17'])
                
                if anomaly_type == 'spike':
                    if signal_type == 'age_5_17':
                        base_age_5_17 *= 5
                    elif signal_type == 'demo_5_17':
                        base_demo_5_17 *= 4
                    elif signal_type == 'bio_5_17':
                        base_bio_5_17 *= 6
                else:  # drop
                    if signal_type == 'age_5_17':
                        base_age_5_17 = max(1, base_age_5_17 // 10)
                    elif signal_type == 'demo_5_17':
                        base_demo_5_17 = max(1, base_demo_5_17 // 8)
                    elif signal_type == 'bio_5_17':
                        base_bio_5_17 = max(1, base_bio_5_17 // 12)
            
            # Create rows
            rows_enrol.append({
                'date': date,
                'state': state,
                'district': district,
                'age_0_5': base_age_0_5,
                'age_5_17': base_age_5_17,
                'age_18_greater': base_age_18_greater
            })
            
            rows_demo.append({
                'date': date,
                'state': state,
                'district': district,
                'demo_age_5_17': base_demo_5_17,
                'demo_age_17_': base_demo_17_
            })
            
            rows_bio.append({
                'date': date,
                'state': state,
                'district': district,
                'bio_age_5_17': base_bio_5_17,
                'bio_age_17_': base_bio_17_
            })
    
    return (
        pd.DataFrame(rows_enrol),
        pd.DataFrame(rows_demo),
        pd.DataFrame(rows_bio)
    )


def profile_pipeline_performance():
    """Profile the full pipeline performance"""
    print("Generating large test dataset...")
    enrol_df, demo_df, bio_df = generate_large_dataset(
        num_days=50,  # Smaller for quick test
        num_regions=10,
        num_anomalies=20
    )
    
    print(f"Dataset sizes: enrol={len(enrol_df)}, demo={len(demo_df)}, bio={len(bio_df)}")
    
    # Profile the pipeline
    pr = cProfile.Profile()
    
    start_time = time.time()
    pr.enable()
    
    # Run pipeline
    canonical_df = create_canonical_dataset(enrol_df, demo_df, bio_df)
    baseline_models = train_all_baselines(canonical_df)
    anomalies = detect_all_anomalies(canonical_df, baseline_models)
    
    pr.disable()
    end_time = time.time()
    
    print(f"Pipeline completed in {end_time - start_time:.2f} seconds")
    print(f"Canonical dataset: {len(canonical_df)} rows")
    print(f"Baseline models: {len(baseline_models)} regions")
    print(f"Anomalies detected: {len(anomalies)}")
    
    # Show profiling results
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats('cumulative')
    ps.print_stats(20)  # Top 20 functions
    print("\\nTop 20 functions by cumulative time:")
    print(s.getvalue())
    
    return {
        'execution_time': end_time - start_time,
        'canonical_rows': len(canonical_df),
        'anomalies_found': len(anomalies),
        'baseline_regions': len(baseline_models)
    }


def test_memory_usage():
    """Test memory usage during pipeline execution"""
    try:
        from memory_profiler import profile
        
        @profile
        def memory_test():
            enrol_df, demo_df, bio_df = generate_large_dataset(30, 5, 10)
            canonical_df = create_canonical_dataset(enrol_df, demo_df, bio_df)
            baseline_models = train_all_baselines(canonical_df)
            anomalies = detect_all_anomalies(canonical_df, baseline_models)
            return len(anomalies)
        
        result = memory_test()
        print(f"Memory test completed, found {result} anomalies")
        
    except ImportError:
        print("memory_profiler not installed, skipping memory test")


if __name__ == "__main__":
    print("=== ASIE Performance Test ===")
    
    # Basic performance test
    results = profile_pipeline_performance()
    
    print(f"\\n=== Results ===")
    print(f"Execution time: {results['execution_time']:.2f}s")
    print(f"Throughput: {results['canonical_rows'] / results['execution_time']:.0f} rows/sec")
    print(f"Detection rate: {results['anomalies_found'] / results['canonical_rows'] * 100:.1f}% anomalous rows")
    
    # Memory test
    print(f"\\n=== Memory Test ===")
    test_memory_usage()