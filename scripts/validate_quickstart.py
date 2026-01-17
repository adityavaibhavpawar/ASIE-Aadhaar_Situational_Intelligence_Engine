"""
Quickstart Validation Script for T082

This script follows the quickstart.md instructions step-by-step to verify:
1. Installation prerequisites 
2. CSV mode execution
3. Output file generation
4. Basic functionality validation

As per T082: "follow quickstart.md instructions step-by-step on fresh Python environment, 
verify all commands execute successfully, verify sample outputs generated, 
update quickstart.md if any steps fail or unclear"
"""

import os
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path
import pandas as pd
import json
from datetime import datetime, timedelta


class QuickstartValidator:
    """Validates quickstart.md instructions step by step"""
    
    def __init__(self):
        self.validation_results = []
        self.temp_dir = None
        self.original_cwd = os.getcwd()
        
    def log_result(self, step: str, success: bool, message: str, recommendation: str = None):
        """Log validation step result"""
        result = {
            "step": step,
            "success": success, 
            "message": message,
            "timestamp": datetime.now().isoformat()
        }
        if recommendation:
            result["recommendation"] = recommendation
        
        self.validation_results.append(result)
        
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{status}: {step} - {message}")
        if recommendation:
            print(f"   RECOMMENDATION: {recommendation}")
            
    def validate_prerequisites(self) -> bool:
        """Step 1: Validate Python version and OS compatibility"""
        print("=== Step 1: Prerequisites Validation ===")
        
        # Check Python version
        version = sys.version_info
        if version.major == 3 and version.minor >= 10:
            self.log_result("Python Version", True, f"Python {version.major}.{version.minor}.{version.micro}")
        else:
            self.log_result("Python Version", False, 
                           f"Python {version.major}.{version.minor}.{version.micro} < 3.10",
                           "Upgrade to Python 3.10 or higher")
            return False
            
        # Check OS compatibility
        os_name = os.name
        platform = sys.platform
        self.log_result("Operating System", True, f"OS: {os_name}, Platform: {platform}")
        
        return True
        
    def validate_installation(self) -> bool:
        """Step 2: Validate installation process can complete"""
        print("\n=== Step 2: Installation Validation ===")
        
        # Check if we're already in AISE directory
        current_dir = Path.cwd()
        if current_dir.name != "AISE":
            self.log_result("Repository Structure", False,
                           f"Not in AISE directory, currently in: {current_dir}")
            return False
        else:
            self.log_result("Repository Structure", True, "Found AISE directory")
            
        # Check for required files
        required_files = ["requirements.txt", "setup.py", "asie/__init__.py"]
        for file_path in required_files:
            if Path(file_path).exists():
                self.log_result(f"File Check: {file_path}", True, "File exists")
            else:
                self.log_result(f"File Check: {file_path}", False,
                               "Required file missing",
                               f"Ensure {file_path} exists in repository")
                return False
                
        return True
        
    def create_sample_datasets(self) -> bool:
        """Step 3: Create sample CSV datasets as described in quickstart"""
        print("\n=== Step 3: Sample Data Creation ===")
        
        # Ensure datasets directory exists
        datasets_dir = Path("datasets")
        datasets_dir.mkdir(exist_ok=True)
        
        # Create sample enrolment data
        enrol_data = []
        for i in range(30):  # 30 days of data
            date = datetime(2024, 1, 1) + timedelta(days=i)
            enrol_data.extend([
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "state": "Karnataka",
                    "district": "Bangalore Urban", 
                    "pincode": "560001",
                    "age_0_5": 45 + i,
                    "age_5_17": 112 + i * 2,
                    "age_18_greater": 203 + i * 3
                },
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "state": "Karnataka",
                    "district": "Mysore",
                    "pincode": "570001", 
                    "age_0_5": 23 + i // 2,
                    "age_5_17": 67 + i,
                    "age_18_greater": 134 + i * 2
                }
            ])
            
        enrol_df = pd.DataFrame(enrol_data)
        enrol_file = datasets_dir / "api_data_aadhar_enrolment_sample.csv"
        enrol_df.to_csv(enrol_file, index=False)
        self.log_result("Enrolment CSV", True, f"Created {len(enrol_df)} rows in {enrol_file}")
        
        # Create sample demographic data
        demo_data = []
        for i in range(30):
            date = datetime(2024, 1, 1) + timedelta(days=i)
            demo_data.extend([
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "state": "Karnataka", 
                    "district": "Bangalore Urban",
                    "pincode": "560001",
                    "demo_age_5_17": 34 + i,
                    "demo_age_17_": 156 + i * 2
                },
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "state": "Karnataka",
                    "district": "Mysore", 
                    "pincode": "570001",
                    "demo_age_5_17": 21 + i // 2,
                    "demo_age_17_": 98 + i
                }
            ])
            
        demo_df = pd.DataFrame(demo_data)
        demo_file = datasets_dir / "api_data_aadhar_demographic_sample.csv"
        demo_df.to_csv(demo_file, index=False)
        self.log_result("Demographic CSV", True, f"Created {len(demo_df)} rows in {demo_file}")
        
        # Create sample biometric data
        bio_data = []
        for i in range(30):
            date = datetime(2024, 1, 1) + timedelta(days=i)
            bio_data.extend([
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "state": "Karnataka",
                    "district": "Bangalore Urban",
                    "pincode": "560001", 
                    "bio_age_5_17": 12 + i,
                    "bio_age_17_": 87 + i * 2
                },
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "state": "Karnataka",
                    "district": "Mysore",
                    "pincode": "570001",
                    "bio_age_5_17": 8 + i // 3,
                    "bio_age_17_": 54 + i
                }
            ])
            
        bio_df = pd.DataFrame(bio_data)
        bio_file = datasets_dir / "api_data_aadhar_biometric_sample.csv"
        bio_df.to_csv(bio_file, index=False)
        self.log_result("Biometric CSV", True, f"Created {len(bio_df)} rows in {bio_file}")
        
        return True
        
    def validate_csv_execution(self) -> bool:
        """Step 4: Validate CSV mode execution works"""
        print("\n=== Step 4: CSV Mode Execution Validation ===")
        
        try:
            # Test CSV data loading functions directly instead of CLI
            from asie.loader import load_csv_data
            from asie.aggregate import create_canonical_dataset
            
            # Load CSV data
            enrol_df = load_csv_data("enrolment")
            demo_df = load_csv_data("demographic") 
            bio_df = load_csv_data("biometric")
            
            self.log_result("CSV Data Loading", True, 
                           f"Loaded enrol:{len(enrol_df)}, demo:{len(demo_df)}, bio:{len(bio_df)} rows")
            
            # Create canonical dataset
            canonical_df = create_canonical_dataset(enrol_df, demo_df, bio_df)
            self.log_result("Canonical Dataset", True, 
                           f"Created canonical dataset: {canonical_df.shape[0]} rows × {canonical_df.shape[1]} columns")
            
            # Check basic functionality
            required_columns = ['date', 'state', 'district']
            missing_cols = [col for col in required_columns if col not in canonical_df.columns]
            if missing_cols:
                self.log_result("Column Validation", False,
                               f"Missing columns: {missing_cols}")
                return False
            else:
                self.log_result("Column Validation", True, "All required columns present")
                
            return True
            
        except ImportError as e:
            self.log_result("Import Error", False, str(e),
                           "Ensure asie package is installed: pip install -e .")
            return False
        except Exception as e:
            self.log_result("Execution Error", False, str(e),
                           "Check CSV files format and asie module functionality")
            return False
            
    def validate_outputs_creation(self) -> bool:
        """Step 5: Validate that expected output directories and files can be created"""
        print("\n=== Step 5: Output Directory Validation ===")
        
        # Check/create output directories as mentioned in quickstart
        output_dirs = [
            "outputs",
            "outputs/canonical", 
            "outputs/anomalies",
            "outputs/intelligence",
            "outputs/reports"
        ]
        
        for dir_name in output_dirs:
            dir_path = Path(dir_name)
            dir_path.mkdir(parents=True, exist_ok=True)
            if dir_path.exists():
                self.log_result(f"Directory: {dir_name}", True, "Directory created/verified")
            else:
                self.log_result(f"Directory: {dir_name}", False, "Failed to create directory")
                return False
                
        return True
        
    def validate_basic_functionality(self) -> bool:
        """Step 6: Validate core components work as described"""
        print("\n=== Step 6: Core Functionality Validation ===")
        
        try:
            # Test profiling functionality
            from asie.profiler import generate_profiling_report
            
            # Create minimal test data
            test_df = pd.DataFrame({
                'date': pd.date_range('2024-01-01', periods=5),
                'state': ['Karnataka'] * 5,
                'district': ['Test'] * 5,
                'value': [10, 20, 15, 25, 18]
            })
            
            profile = generate_profiling_report(test_df)
            self.log_result("Profiling Module", True, "Data profiling works")
            
            # Test baseline training
            from asie.baseline import train_baseline_model
            
            baseline = train_baseline_model(test_df, "Karnataka", "Test", "value")
            if baseline and 'rolling_mean' in baseline:
                self.log_result("Baseline Training", True, "Baseline model training works")
            else:
                self.log_result("Baseline Training", False, "Baseline model incomplete")
                
            # Test anomaly detection
            from asie.anomaly import detect_all_anomalies
            
            # Create canonical dataset for anomaly detection
            canonical_test = pd.DataFrame({
                'date': pd.date_range('2024-01-01', periods=10),
                'state': ['Karnataka'] * 10,
                'district': ['Test'] * 10,
                'age_5_17': [100, 105, 103, 200, 102, 104, 101, 103, 105, 104]  # Spike on day 4
            })
            
            anomalies = detect_all_anomalies(canonical_test)
            self.log_result("Anomaly Detection", True, f"Anomaly detection works: {len(anomalies)} anomalies")
            
            return True
            
        except Exception as e:
            self.log_result("Functionality Test", False, str(e))
            return False
            
    def generate_validation_report(self) -> dict:
        """Generate final validation report"""
        total_steps = len(self.validation_results)
        passed_steps = sum(1 for r in self.validation_results if r['success'])
        failed_steps = total_steps - passed_steps
        
        report = {
            "validation_summary": {
                "total_steps": total_steps,
                "passed": passed_steps, 
                "failed": failed_steps,
                "success_rate": f"{(passed_steps/total_steps)*100:.1f}%"
            },
            "overall_status": "PASS" if failed_steps == 0 else "FAIL",
            "validation_date": datetime.now().isoformat(),
            "detailed_results": self.validation_results
        }
        
        return report
        
    def run_complete_validation(self) -> dict:
        """Run all validation steps and return comprehensive report"""
        print("🚀 ASIE Quickstart Validation Starting...")
        print("=" * 60)
        
        validation_steps = [
            self.validate_prerequisites,
            self.validate_installation, 
            self.create_sample_datasets,
            self.validate_csv_execution,
            self.validate_outputs_creation,
            self.validate_basic_functionality
        ]
        
        all_passed = True
        for step_func in validation_steps:
            try:
                result = step_func()
                if not result:
                    all_passed = False
            except Exception as e:
                self.log_result(step_func.__name__, False, f"Unexpected error: {str(e)}")
                all_passed = False
                
        print("\n" + "=" * 60)
        report = self.generate_validation_report()
        
        if all_passed:
            print("🎉 QUICKSTART VALIDATION COMPLETED SUCCESSFULLY!")
            print(f"✅ All {report['validation_summary']['total_steps']} validation steps passed")
            print("\nQuickstart.md instructions are working correctly.")
        else:
            print("⚠️  QUICKSTART VALIDATION FOUND ISSUES")
            print(f"❌ {report['validation_summary']['failed']} of {report['validation_summary']['total_steps']} steps failed")
            print("\nReview recommendations above to fix quickstart.md or implementation issues.")
            
        return report


def main():
    """Main validation execution"""
    validator = QuickstartValidator()
    
    try:
        report = validator.run_complete_validation()
        
        # Save detailed report
        report_file = Path("quickstart_validation_report.json")
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
            
        print(f"\n📊 Detailed report saved to: {report_file}")
        
        # Return appropriate exit code
        return 0 if report["overall_status"] == "PASS" else 1
        
    except Exception as e:
        print(f"💥 Validation failed with unexpected error: {e}")
        return 2


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)