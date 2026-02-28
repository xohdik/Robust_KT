"""Run baseline experiments."""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import main as train_main
import argparse


def run_baseline():
    """Run baseline model without robustness features."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='assist2012')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    
    # Modify config to disable robustness features
    import yaml
    
    with open('configs/default.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Disable robustness features
    config['missing_modality']['enabled'] = False
    config['uncertainty']['enabled'] = False
    config['robustness']['noise']['enabled'] = False
    
    # Save temporary config
    temp_config = 'configs/temp_baseline.yaml'
    with open(temp_config, 'w') as f:
        yaml.dump(config, f)
    
    # Run training
    import subprocess
    cmd = f"python train.py --config {temp_config} --dataset {args.dataset} --gpu {args.gpu} --tag baseline"
    subprocess.run(cmd, shell=True)
    
    # Clean up
    os.remove(temp_config)


if __name__ == '__main__':
    run_baseline()