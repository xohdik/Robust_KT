"""Main training script for Robust Multimodal GKT."""

import argparse
import os
import sys
import pickle

import torch
import pandas as pd

from utils.helpers import load_config, set_seed, get_device, setup_logging, count_parameters
from data.preprocessing import preprocess_dataset
from data.dataloader import build_dataloaders
from models.robust_multimodal_gkt import RobustMultimodalGKT
from training.trainer import RobustTrainer


def parse_args():
    parser = argparse.ArgumentParser(description='Robust Multimodal GKT Training')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--dataset', type=str, default='assist2012')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--embed_dim', type=int, default=None)
    parser.add_argument('--hidden_dim', type=int, default=None)
    parser.add_argument('--missing_rate', type=float, default=None)
    parser.add_argument('--noise_rate', type=float, default=None)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tag', type=str, default='', help='Experiment tag')
    # ADD THIS LINE
    parser.add_argument('--force_preprocess', action='store_true', help='Force reprocessing even if cached data exists')
    return parser.parse_args()


def update_config_with_args(cfg, args):
    """Safely update config with command line arguments."""
    if args.epochs:
        cfg['training']['epochs'] = args.epochs
        if 'scheduler_params' in cfg['training']:
            cfg['training']['scheduler_params']['T_max'] = args.epochs
    if args.batch_size:
        cfg['training']['batch_size'] = args.batch_size
    if args.lr:
        cfg['training']['learning_rate'] = args.lr
    if args.embed_dim:
        cfg['model']['embed_dim'] = args.embed_dim
    if args.hidden_dim:
        cfg['model']['hidden_dim'] = args.hidden_dim
    
    # Handle missing_rate
    if args.missing_rate is not None:
        if 'missing_modality' in cfg['model']:
            cfg['model']['missing_modality']['missing_rate_train'] = args.missing_rate
        else:
            print(f"Warning: 'missing_modality' not in config, creating it")
            cfg['model']['missing_modality'] = {
                'enabled': True,
                'missing_rate_train': args.missing_rate,
                'mask_token': 'learnable',
                'imputation': 'variational'
            }
    
    # Handle noise_rate
    if args.noise_rate is not None:
        if 'robustness' in cfg and 'noise' in cfg['robustness']:
            cfg['robustness']['noise']['train_noise_rate'] = args.noise_rate
        else:
            print(f"Warning: 'robustness.noise' not in config")
    
    return cfg


def load_cached_data(cache_path):
    """Load cached preprocessed data."""
    if os.path.exists(cache_path):
        print(f"Loading cached data from {cache_path}")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    return None


def save_cached_data(cache_path, df_dict):
    """Save preprocessed data to cache."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    print(f"Saving cached data to {cache_path}")
    with open(cache_path, 'wb') as f:
        pickle.dump(df_dict, f)


def main():
    args = parse_args()
    
    # Load config
    cfg = load_config(args.config)
    
    # Update with CLI arguments
    cfg = update_config_with_args(cfg, args)
    
    # Experiment naming
    exp_name = f"RobustGKT_{args.dataset}"
    if args.missing_rate is not None:
        exp_name += f"_missing{args.missing_rate}"
    if args.noise_rate is not None:
        exp_name += f"_noise{args.noise_rate}"
    if args.tag:
        exp_name += f"_{args.tag}"
    
    # Update paths
    cfg['logging']['log_dir'] = os.path.join('./logs', exp_name)
    cfg['logging']['save_dir'] = os.path.join('./checkpoints', exp_name)
    cfg['logging']['results_dir'] = os.path.join('./results', exp_name)
    
    # Setup
    set_seed(args.seed)
    device = get_device(args.gpu)
    logger = setup_logging(cfg['logging']['log_dir'], exp_name)
    
    logger.info("="*60)
    logger.info(f"Robust Multimodal GKT - {exp_name}")
    logger.info(f"Device: {device}")
    logger.info("="*60)
    
    # Check for cached data
    cache_path = f'./data/cache/{args.dataset}_preprocessed.pkl'
    
    if not args.force_preprocess and os.path.exists(cache_path):
        logger.info(f"Loading cached preprocessed data from {cache_path}")
        with open(cache_path, 'rb') as f:
            df_dict = pickle.load(f)
        logger.info("Cached data loaded successfully!")
    else:
        if args.force_preprocess:
            logger.info("Force preprocessing enabled - reprocessing data...")
        else:
            logger.info("No cached data found - preprocessing...")
        
        # Data
        logger.info("Loading and preprocessing data...")
        try:
            df_dict = preprocess_dataset(cfg)
            
            # Cache the preprocessed data
            os.makedirs('./data/cache', exist_ok=True)
            with open(cache_path, 'wb') as f:
                pickle.dump(df_dict, f)
            logger.info(f"Preprocessed data cached to {cache_path}")
            
        except Exception as e:
            logger.error(f"Error in preprocessing: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    # Update model dimensions from data (use max ID + 1 across ALL splits)
    all_data = pd.concat([df_dict['train'], df_dict['val'], df_dict['test']], ignore_index=True)
    cfg['model']['num_students'] = int(all_data['student_id'].max()) + 1
    cfg['model']['num_questions'] = int(all_data['question_id'].max()) + 1
    cfg['model']['num_concepts'] = int(all_data['concept_id'].max()) + 1
    
    logger.info(f"Data: {len(df_dict['train']) + len(df_dict['val']) + len(df_dict['test'])} total interactions")
    logger.info(f"Train: {len(df_dict['train'])} interactions")
    logger.info(f"Val: {len(df_dict['val'])} interactions")
    logger.info(f"Test: {len(df_dict['test'])} interactions")
    logger.info(f"Students: {cfg['model']['num_students']}")
    logger.info(f"Questions: {cfg['model']['num_questions']}")
    logger.info(f"Concepts: {cfg['model']['num_concepts']}")
    
    # DataLoaders
    train_loader, val_loader, test_loader = build_dataloaders(df_dict, cfg)
    
    # Model
    model = RobustMultimodalGKT(cfg)
    n_params = count_parameters(model)
    logger.info(f"Model parameters: {n_params:,}")
    
    # Log robustness features
    missing_enabled = cfg['model'].get('missing_modality', {}).get('enabled', False)
    uncertainty_enabled = cfg['model'].get('uncertainty', {}).get('enabled', False)
    gnn_enabled = cfg['model'].get('gnn', {}).get('enabled', False)
    behavior_enabled = cfg['model'].get('behavior', {}).get('enabled', False)
    
    logger.info(f"Missing modality handling: {missing_enabled}")
    logger.info(f"Uncertainty estimation: {uncertainty_enabled}")
    logger.info(f"GNN enabled: {gnn_enabled}")
    logger.info(f"Behavior encoder: {behavior_enabled}")
    
    # Train
    trainer = RobustTrainer(model, train_loader, val_loader, test_loader, cfg, device)
    results = trainer.train()
    
    logger.info("*"*20)
    logger.info("TRAINING COMPLETE")
    logger.info("*"*20)
    logger.info(f"Best validation {cfg['training']['early_stopping']['metric']}: {results['best_val_metric']:.4f}")
    logger.info(f"Test AUC: {results['test_metrics']['auc']:.4f}")
    logger.info(f"Test AP: {results['test_metrics']['ap']:.4f}")
    logger.info(f"Test Acc: {results['test_metrics']['acc']:.4f}")
    
    if 'robustness' in results:
        logger.info("\nRobustness Results:")
        for test_name, test_results in results['robustness'].items():
            logger.info(f"  {test_name}: {test_results}")
    
    logger.info("*"*20)
    
    return results


if __name__ == '__main__':
    main()