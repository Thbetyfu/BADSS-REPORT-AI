#!/usr/bin/env python3
"""
Komprehensif Testing Script untuk FER2013 ONNX Evaluation Pipeline
Demonstrasi semua fitur yang telah dibuat
"""

import os
import sys
import subprocess
from pathlib import Path

def run_command(command, description, working_dir=None):
    """Execute command dengan description"""
    print(f"\n{'='*60}")
    print(f"🔧 {description}")
    print(f"📝 Command: {command}")
    print('='*60)
    
    try:
        if working_dir:
            subprocess.run(command, shell=True, check=True, cwd=working_dir)
        else:
            subprocess.run(command, shell=True, check=True)
        print(f"✅ {description} - SUCCESS")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - FAILED with code {e.returncode}")
        return False

def main():
    """Main testing function"""
    print("🎬 Starting Comprehensive FER2013 ONNX Pipeline Demo")
    print("🎯 Demonstrasi semua fitur evaluation pipeline")
    
    # Check current directory
    current_dir = Path.cwd()
    print(f"📂 Working directory: {current_dir}")
    
    scripts = [
        ("python scripts/create_dummy_dataset.py", "Dummy Dataset Creation"),
        ("python scripts/prepare_fer2013.py", "Data Preparation (Splits & Analysis)"),
        ("python scripts/visualize_distribution.py", "Distribution Visualization"),
        ("python scripts/create_dummy_onnx.py", "Dummy ONNX Model Creation"),
        ("python scripts/evaluate_fer2013_onnx.py --csv data/fer2013.csv --onnx artifacts/dummy_fer2013_model.onnx --outdir artifacts/eval_demo --subset 30", "ONNX Model Evaluation (30 samples)"),
        ("python scripts/verify_hash.py data/fer2013.csv", "Data Integrity Check (SHA256)"),
    ]
    
    results = []
    
    for command, description in scripts:
        success = run_command(command, description)
        results.append((description, success))
    
    # Final Summary
    print(f"\n{'='*80}")
    print("🏆 COMPREHENSIVE PIPELINE DEMO SUMMARY")
    print('='*80)
    
    success_count = 0
    for description, success in results:
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"  {status:12} | {description}")
        if success:
            success_count += 1
    
    print(f"\n📊 Overall Success Rate: {success_count}/{len(results)} ({100*success_count/len(results):.1f}%)")
    
    if success_count == len(results):
        print("\n🎉 ALL TESTS PASSED! Pipeline fully functional!")
        print("\n📁 Generated Artifacts:")
        print("  📊 artifacts/class_distribution.csv")
        print("  📈 artifacts/figures/class_distribution_analysis.png")
        print("  🔐 SHA256SUMS.txt")
        print("  🤖 artifacts/dummy_fer2013_model.onnx")
        print("  📊 data/fer2013.csv")
        print("  📋 artifacts/eval_demo/metrics.json")
        print("  🖼️  artifacts/eval_demo/confusion_matrix.png")
        print("  ✅ artifacts/eval_demo/acceptance_check.json")
        
        print("\n🎯 READY FOR PRODUCTION:")
        print("  python scripts/evaluate_fer2013_onnx.py \\")
        print("    --csv data/real_fer2013.csv \\")
        print("    --onnx path/to/your/model.onnx \\")
        print("    --outdir artifacts/evaluation")
    else:
        print(f"\n⚠️  {len(results) - success_count} components failed. Check logs above.")
    
    return success_count == len(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
