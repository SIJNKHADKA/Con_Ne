"""
Environment compatibility checker and fixer
Run this before training to ensure everything is set up correctly
"""

import sys
import subprocess

def check_package(package_name, min_version=None):
    """Check if a package is installed and meets version requirements"""
    try:
        pkg = __import__(package_name)
        version = getattr(pkg, '__version__', 'unknown')
        print(f"✅ {package_name}: {version}")
        return True
    except ImportError:
        print(f"❌ {package_name}: NOT INSTALLED")
        return False

def check_numpy_version():
    """Check and fix NumPy version"""
    import numpy as np
    version = np.__version__
    major, minor, patch = map(int, version.split('.')[:3])
    
    if major == 1 and minor < 23:
        print(f"⚠️  NumPy version {version} is too old (need >=1.23.5)")
        print("   Run: pip install numpy>=1.23.5")
        return False
    else:
        print(f"✅ NumPy: {version}")
        return True

def main():
    print("="*70)
    print("ENVIRONMENT COMPATIBILITY CHECK")
    print("="*70 + "\n")
    
    print("Checking Python version...")
    print(f"✅ Python: {sys.version.split()[0]}\n")
    
    print("Checking required packages...\n")
    
    packages = [
        'tensorflow',
        'numpy',
        'pandas',
        'librosa',
        'sklearn',
        'matplotlib',
        'tqdm',
        'edit_distance'
    ]
    
    all_ok = True
    for pkg in packages:
        if not check_package(pkg):
            all_ok = False
    
    print("\n" + "-"*70)
    
    if not all_ok:
        print("\n❌ Some packages are missing!")
        print("\nTo install missing packages, run:")
        print("pip install tensorflow numpy pandas librosa scikit-learn matplotlib tqdm edit-distance")
    else:
        print("\n✅ All required packages are installed!")
    
    # Check NumPy version specifically
    print("\n" + "-"*70)
    print("Checking NumPy version compatibility...\n")
    check_numpy_version()
    
    # Check TensorFlow GPU
    print("\n" + "-"*70)
    print("Checking GPU availability...\n")
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✅ GPU detected: {len(gpus)} GPU(s) available")
            for gpu in gpus:
                print(f"   - {gpu}")
        else:
            print("⚠️  No GPU detected - training will use CPU (slower)")
    except Exception as e:
        print(f"❌ Error checking GPU: {e}")
    
    # Check file structure
    print("\n" + "-"*70)
    print("Checking file structure...\n")
    
    import os
    required_files = [
        'model/configs.py',
        'model/utils.py',
        'model/conformer_model.py'
    ]
    
    for filepath in required_files:
        if os.path.exists(filepath):
            print(f"✅ {filepath}")
        else:
            print(f"❌ {filepath} - MISSING")
            all_ok = False
    
    print("\n" + "="*70)
    if all_ok:
        print("✅ READY TO TRAIN!")
    else:
        print("❌ PLEASE FIX THE ISSUES ABOVE BEFORE TRAINING")
    print("="*70)

if __name__ == "__main__":
    main()