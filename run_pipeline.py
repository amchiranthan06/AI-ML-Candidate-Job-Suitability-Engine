"""
End-to-End Master Pipeline Runner for CampusPe AI/ML Assessment.
Runs the entire workflow reproducibly:
1. Dataset Generation & Stratified Partitioning
2. Exploratory Data Analysis & Statistical Visualizations
3. Feature Engineering & Multi-Model Benchmarking (5-Fold CV)
4. In-Depth Error Analysis on Challenging Boundary Cases
5. Unit and Integration Test Verification
"""

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import sys
import subprocess
import time

def print_banner(msg):
    print("\n" + "=" * 75)
    print(f" {msg}")
    print("=" * 75)

def main():
    start_time = time.time()
    print_banner("STARTING CAMPUSPE CANDIDATE-JOB SUITABILITY END-TO-END PIPELINE")

    steps = [
        ("Step 1: Dataset Generation", [sys.executable, "-u", "src/dataset_generator.py"]),
        ("Step 2: Exploratory Data Analysis (EDA)", [sys.executable, "-u", "src/eda.py"]),
        ("Step 3: Model Training, 5-Fold CV & Benchmark", [sys.executable, "-u", "src/train_and_evaluate.py"]),
        ("Step 4: Error Analysis on 5 Challenging Cases", [sys.executable, "-u", "src/error_analysis.py"]),
        ("Step 5: Automated Test Suite Verification", [sys.executable, "-u", "tests/run_tests.py"])
    ]

    for step_title, cmd in steps:
        print_banner(step_title)
        res = subprocess.run(cmd)
        if res.returncode != 0:
            print(f"\n[ERROR] {step_title} failed with return code {res.returncode}. Aborting.")
            sys.exit(res.returncode)

    elapsed = round(time.time() - start_time, 1)
    print_banner(f"PIPELINE COMPLETED SUCCESSFULLY IN {elapsed}s!")
    print("\nNext steps:")
    print("  • Launch UI: streamlit run app.py")
    print("  • Direct API usage:")
    print("      from predict import predict")
    print("      result = predict(resume_text, job_description_text)")

if __name__ == "__main__":
    main()
