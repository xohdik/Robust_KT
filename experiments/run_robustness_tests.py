"""Run comprehensive robustness tests."""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import subprocess
import argparse
import time


def run_robustness_tests():
    """Run experiments with different robustness settings."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='assist2012')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--dry-run', action='store_true', help='Print commands without running')
    args = parser.parse_args()
    
    # Test different missing rates
    missing_rates = [0.0, 0.1, 0.3, 0.5]
    
    print("\n" + "="*60)
    print("Running Missing Rate Experiments")
    print("="*60)
    
    for rate in missing_rates:
        cmd = (f"python train.py --config configs/default.yaml --dataset {args.dataset} "
               f"--gpu {args.gpu} --missing_rate {rate} --tag missing_rate_{rate}")
        
        print(f"\nRunning: {cmd}")
        
        if not args.dry_run:
            # Wait a bit between runs to let GPU memory clear
            if rate > 0:
                time.sleep(5)
            subprocess.run(cmd, shell=True)
    
    # Test different noise levels
    noise_rates = [0.0, 0.1, 0.2, 0.3]
    
    print("\n" + "="*60)
    print("Running Noise Rate Experiments")
    print("="*60)
    
    for rate in noise_rates:
        cmd = (f"python train.py --config configs/default.yaml --dataset {args.dataset} "
               f"--gpu {args.gpu} --noise_rate {rate} --tag noise_rate_{rate}")
        
        print(f"\nRunning: {cmd}")
        
        if not args.dry_run:
            time.sleep(5)
            subprocess.run(cmd, shell=True)


if __name__ == '__main__':
    run_robustness_tests()