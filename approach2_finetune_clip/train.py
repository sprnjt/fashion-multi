#!/usr/bin/env python3
"""
Train Fine-tuned Fashion CLIP.

Usage:
    python train.py --image-dir ./fashion-data --epochs 10
    python train.py --resume ./checkpoints/epoch_5
"""

import argparse
import sys
from pathlib import Path

import torch

from config import ModelConfig, TrainingConfig, DataConfig
from dataset import FashionDataset, HardNegativeDataset, create_dataloaders
from trainer import CLIPFineTuner


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune CLIP on fashion data")
    
    # Data arguments
    parser.add_argument(
        "--image-dir",
        type=str,
        default="./fashion-data",
        help="Path to fashion image directory"
    )
    parser.add_argument(
        "--annotations",
        type=str,
        default=None,
        help="Optional path to annotations JSON file"
    )
    
    # Model arguments
    parser.add_argument(
        "--model",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="Base CLIP model to fine-tune"
    )
    parser.add_argument(
        "--use-openclip",
        action="store_true",
        help="Use OpenCLIP instead of HuggingFace CLIP"
    )
    parser.add_argument(
        "--openclip-model",
        type=str,
        default="ViT-B-32",
        help="OpenCLIP model name"
    )
    parser.add_argument(
        "--openclip-pretrained",
        type=str,
        default="laion2b_s34b_b79k",
        help="OpenCLIP pretrained weights"
    )
    
    # Training arguments
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--warmup-steps", type=int, default=500, help="Warmup steps")
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Validation split ratio"
    )
    
    # Hard negative mining
    parser.add_argument(
        "--hard-negatives",
        action="store_true",
        help="Use hard negative mining"
    )
    parser.add_argument(
        "--hard-neg-ratio",
        type=float,
        default=0.3,
        help="Ratio of samples with hard negatives"
    )
    
    # Checkpointing
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./checkpoints",
        help="Directory for saving checkpoints"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from checkpoint"
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=1,
        help="Save checkpoint every N epochs"
    )
    
    # Logging
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging"
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="fashion-clip-finetune",
        help="W&B project name"
    )
    
    # Misc
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples for debugging"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Data loading workers"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Create configurations
    model_config = ModelConfig(
        clip_model_name=args.model,
        use_openclip=args.use_openclip,
        openclip_model=args.openclip_model,
        openclip_pretrained=args.openclip_pretrained
    )
    
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        gradient_accumulation_steps=args.grad_accum,
        use_hard_negatives=args.hard_negatives,
        hard_negative_ratio=args.hard_neg_ratio,
        checkpoint_dir=args.checkpoint_dir,
        save_every_n_epochs=args.save_every,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project
    )
    
    data_config = DataConfig(
        image_dir=args.image_dir,
        max_samples=args.max_samples,
        num_workers=args.num_workers
    )
    
    # Check image directory
    if not Path(args.image_dir).exists():
        print(f"Error: Image directory not found: {args.image_dir}")
        sys.exit(1)
    
    # Initialize trainer
    print("=" * 60)
    print("Fine-tuning CLIP for Fashion")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Image directory: {args.image_dir}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)
    
    trainer = CLIPFineTuner(
        model_config=model_config,
        training_config=training_config
    )
    
    # Load or resume model
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    else:
        trainer.load_model()
    
    # Create dataloaders
    print("Creating dataloaders...")
    
    train_loader, val_loader = create_dataloaders(
        image_dir=args.image_dir,
        processor=trainer.processor,
        config=data_config,
        batch_size=args.batch_size,
        val_split=args.val_split,
        use_openclip=args.use_openclip
    )
    
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    # Train
    trainer.train(train_loader, val_loader)
    
    print("\nTraining complete!")
    print(f"Checkpoints saved to: {args.checkpoint_dir}")


if __name__ == "__main__":
    main()
