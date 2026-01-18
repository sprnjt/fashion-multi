"""
CLIP Fine-tuning Trainer for Fashion Data.

This module implements:
1. Contrastive loss fine-tuning of CLIP
2. Hard negative mining for compositional learning
3. Training loop with proper scheduling and logging
4. Model checkpointing and evaluation
"""

import os
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import numpy as np

try:
    from transformers import (
        CLIPModel, 
        CLIPProcessor,
        get_linear_schedule_with_warmup,
        get_cosine_schedule_with_warmup
    )
except ImportError:
    print("Warning: transformers not installed")

try:
    import open_clip
except ImportError:
    print("Warning: open_clip not installed")

try:
    import wandb
except ImportError:
    wandb = None

from .config import ModelConfig, TrainingConfig


class CLIPContrastiveLoss(nn.Module):
    """
    Contrastive loss for CLIP fine-tuning.
    
    Implements symmetric cross-entropy loss over image-text pairs
    with temperature scaling.
    """
    
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss()
    
    def forward(
        self,
        image_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        hard_negative_embeddings: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute contrastive loss.
        
        Args:
            image_embeddings: (batch_size, embedding_dim)
            text_embeddings: (batch_size, embedding_dim)
            hard_negative_embeddings: Optional (batch_size, embedding_dim)
        
        Returns:
            Scalar loss tensor
        """
        batch_size = image_embeddings.size(0)
        
        # Normalize embeddings
        image_embeddings = F.normalize(image_embeddings, dim=-1)
        text_embeddings = F.normalize(text_embeddings, dim=-1)
        
        # Compute similarity matrix
        logits = torch.matmul(image_embeddings, text_embeddings.T) / self.temperature
        
        # Labels: diagonal elements are positives
        labels = torch.arange(batch_size, device=image_embeddings.device)
        
        # Symmetric loss
        loss_i2t = self.cross_entropy(logits, labels)
        loss_t2i = self.cross_entropy(logits.T, labels)
        
        loss = (loss_i2t + loss_t2i) / 2
        
        # Add hard negative loss if provided
        if hard_negative_embeddings is not None:
            hard_negative_embeddings = F.normalize(hard_negative_embeddings, dim=-1)
            
            # Hard negatives should have low similarity with their paired images
            hard_neg_logits = torch.sum(
                image_embeddings * hard_negative_embeddings, dim=-1
            ) / self.temperature
            
            # Push hard negatives away (margin loss)
            hard_neg_loss = F.relu(hard_neg_logits + 0.2).mean()
            
            loss = loss + 0.1 * hard_neg_loss
        
        return loss


class CLIPFineTuner:
    """
    Fine-tuning trainer for CLIP on fashion data.
    
    Supports:
    - HuggingFace CLIP models
    - OpenCLIP models
    - Mixed precision training
    - Gradient accumulation
    - Hard negative mining
    - Comprehensive logging
    """
    
    def __init__(
        self,
        model_config: ModelConfig,
        training_config: TrainingConfig,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model_config = model_config
        self.training_config = training_config
        self.device = device
        
        # Initialize model and processor
        self.model = None
        self.processor = None
        self.tokenizer = None
        
        # Training components
        self.optimizer = None
        self.scheduler = None
        self.scaler = GradScaler() if training_config.use_fp16 else None
        
        # Loss function
        self.loss_fn = CLIPContrastiveLoss(temperature=training_config.temperature)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # Logging
        if training_config.use_wandb and wandb is not None:
            wandb.init(
                project=training_config.wandb_project,
                config={
                    "model": asdict(model_config),
                    "training": asdict(training_config)
                }
            )
    
    def load_model(self):
        """Load the base CLIP model for fine-tuning."""
        print(f"Loading model on {self.device}...")
        
        if self.model_config.use_openclip:
            # Load OpenCLIP model
            self.model, _, self.processor = open_clip.create_model_and_transforms(
                self.model_config.openclip_model,
                pretrained=self.model_config.openclip_pretrained
            )
            self.tokenizer = open_clip.get_tokenizer(self.model_config.openclip_model)
        else:
            # Load HuggingFace CLIP model
            self.model = CLIPModel.from_pretrained(self.model_config.clip_model_name)
            self.processor = CLIPProcessor.from_pretrained(self.model_config.clip_model_name)
        
        self.model = self.model.to(self.device)
        
        # Configure which layers to freeze/unfreeze
        self._configure_trainable_params()
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")
    
    def _configure_trainable_params(self):
        """Configure which model parameters to train."""
        # First freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        if self.model_config.use_openclip:
            # OpenCLIP model structure
            if not self.model_config.freeze_vision_encoder:
                for name, param in self.model.visual.named_parameters():
                    if self._should_unfreeze(name):
                        param.requires_grad = True
            
            if not self.model_config.freeze_text_encoder:
                for name, param in self.model.transformer.named_parameters():
                    if self._should_unfreeze(name):
                        param.requires_grad = True
        else:
            # HuggingFace CLIP model structure
            if not self.model_config.freeze_vision_encoder:
                for name, param in self.model.vision_model.named_parameters():
                    if self._should_unfreeze(name):
                        param.requires_grad = True
            
            if not self.model_config.freeze_text_encoder:
                for name, param in self.model.text_model.named_parameters():
                    if self._should_unfreeze(name):
                        param.requires_grad = True
            
            # Always train projection layers
            for name, param in self.model.named_parameters():
                if "projection" in name:
                    param.requires_grad = True
    
    def _should_unfreeze(self, layer_name: str) -> bool:
        """Determine if a layer should be unfrozen based on config."""
        # Check if layer is in the last N layers
        layer_patterns = ["layer", "block", "encoder.layer"]
        
        for pattern in layer_patterns:
            if pattern in layer_name:
                try:
                    # Extract layer number
                    parts = layer_name.split(".")
                    for i, part in enumerate(parts):
                        if pattern.split(".")[-1] in part:
                            if i + 1 < len(parts) and parts[i + 1].isdigit():
                                layer_num = int(parts[i + 1])
                                # This is a heuristic - adjust based on model
                                return layer_num >= 8  # Unfreeze last 4 layers of 12
                except:
                    pass
        
        # Unfreeze if it's not a layer-specific param (e.g., final projection)
        return "layer" not in layer_name.lower()
    
    def setup_optimizer(self, train_dataloader: DataLoader):
        """Set up optimizer and learning rate scheduler."""
        # Collect trainable parameters
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay
        )
        
        # Calculate total training steps
        num_training_steps = (
            len(train_dataloader) * self.training_config.num_epochs // 
            self.training_config.gradient_accumulation_steps
        )
        
        # Create scheduler
        if self.training_config.lr_scheduler == "cosine":
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=self.training_config.warmup_steps,
                num_training_steps=num_training_steps
            )
        elif self.training_config.lr_scheduler == "linear":
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=self.training_config.warmup_steps,
                num_training_steps=num_training_steps
            )
        else:
            # Constant learning rate
            self.scheduler = None
    
    def train_step(self, batch: Dict) -> Dict[str, float]:
        """Perform a single training step."""
        self.model.train()
        
        if self.model_config.use_openclip:
            return self._train_step_openclip(batch)
        else:
            return self._train_step_huggingface(batch)
    
    def _train_step_huggingface(self, batch: Dict) -> Dict[str, float]:
        """Training step for HuggingFace CLIP."""
        pixel_values = batch["pixel_values"].to(self.device)
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        
        with autocast(enabled=self.training_config.use_fp16):
            # Forward pass
            outputs = self.model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
            
            image_embeds = outputs.image_embeds
            text_embeds = outputs.text_embeds
            
            # Check for hard negatives
            hard_neg_embeds = None
            if "hard_negative_text" in batch:
                # Encode hard negative texts
                hard_neg_inputs = self.processor(
                    text=batch["hard_negative_text"],
                    return_tensors="pt",
                    padding=True,
                    truncation=True
                ).to(self.device)
                
                hard_neg_outputs = self.model.get_text_features(**hard_neg_inputs)
                hard_neg_embeds = hard_neg_outputs
            
            # Compute loss
            loss = self.loss_fn(image_embeds, text_embeds, hard_neg_embeds)
            loss = loss / self.training_config.gradient_accumulation_steps
        
        # Backward pass
        if self.scaler:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        return {"loss": loss.item() * self.training_config.gradient_accumulation_steps}
    
    def _train_step_openclip(self, batch: Dict) -> Dict[str, float]:
        """Training step for OpenCLIP."""
        images = batch["image"].to(self.device)
        texts = batch["text"]
        
        # Tokenize texts
        text_tokens = self.tokenizer(texts).to(self.device)
        
        with autocast(enabled=self.training_config.use_fp16):
            # Encode images and texts
            image_features = self.model.encode_image(images)
            text_features = self.model.encode_text(text_tokens)
            
            # Compute loss
            loss = self.loss_fn(image_features, text_features)
            loss = loss / self.training_config.gradient_accumulation_steps
        
        # Backward pass
        if self.scaler:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        return {"loss": loss.item() * self.training_config.gradient_accumulation_steps}
    
    def optimizer_step(self):
        """Perform optimizer step with gradient clipping."""
        if self.scaler:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
        
        if self.scheduler:
            self.scheduler.step()
        
        self.optimizer.zero_grad()
        self.global_step += 1
    
    @torch.no_grad()
    def validate(self, val_dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate model on validation set."""
        self.model.eval()
        
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(val_dataloader, desc="Validation"):
            if self.model_config.use_openclip:
                images = batch["image"].to(self.device)
                texts = batch["text"]
                text_tokens = self.tokenizer(texts).to(self.device)
                
                image_features = self.model.encode_image(images)
                text_features = self.model.encode_text(text_tokens)
            else:
                pixel_values = batch["pixel_values"].to(self.device)
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                
                outputs = self.model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True
                )
                
                image_features = outputs.image_embeds
                text_features = outputs.text_embeds
            
            loss = self.loss_fn(image_features, text_features)
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        
        return {"val_loss": avg_loss}
    
    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None
    ):
        """
        Full training loop.
        
        Args:
            train_dataloader: Training data loader
            val_dataloader: Optional validation data loader
        """
        print(f"Starting training for {self.training_config.num_epochs} epochs...")
        print(f"Training samples: {len(train_dataloader.dataset)}")
        if val_dataloader:
            print(f"Validation samples: {len(val_dataloader.dataset)}")
        
        # Setup optimizer if not already done
        if self.optimizer is None:
            self.setup_optimizer(train_dataloader)
        
        # Training loop
        patience_counter = 0
        
        for epoch in range(self.training_config.num_epochs):
            self.current_epoch = epoch
            epoch_loss = 0
            num_steps = 0
            
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}")
            
            for step, batch in enumerate(progress_bar):
                # Training step
                step_metrics = self.train_step(batch)
                epoch_loss += step_metrics["loss"]
                num_steps += 1
                
                # Optimizer step (with gradient accumulation)
                if (step + 1) % self.training_config.gradient_accumulation_steps == 0:
                    self.optimizer_step()
                
                # Logging
                if self.global_step % self.training_config.log_every_n_steps == 0:
                    avg_loss = epoch_loss / num_steps
                    lr = self.optimizer.param_groups[0]["lr"]
                    
                    progress_bar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "lr": f"{lr:.2e}"
                    })
                    
                    if self.training_config.use_wandb and wandb:
                        wandb.log({
                            "train/loss": avg_loss,
                            "train/lr": lr,
                            "train/epoch": epoch,
                            "train/step": self.global_step
                        })
            
            # Epoch complete - compute averages
            avg_epoch_loss = epoch_loss / num_steps
            print(f"Epoch {epoch + 1} - Avg Loss: {avg_epoch_loss:.4f}")
            
            # Validation
            if val_dataloader:
                val_metrics = self.validate(val_dataloader)
                print(f"Validation Loss: {val_metrics['val_loss']:.4f}")
                
                if self.training_config.use_wandb and wandb:
                    wandb.log({"val/loss": val_metrics["val_loss"]})
                
                # Early stopping
                if val_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["val_loss"]
                    patience_counter = 0
                    self.save_checkpoint("best_model")
                else:
                    patience_counter += 1
                    if patience_counter >= self.training_config.early_stopping_patience:
                        print(f"Early stopping at epoch {epoch + 1}")
                        break
            
            # Regular checkpointing
            if (epoch + 1) % self.training_config.save_every_n_epochs == 0:
                self.save_checkpoint(f"epoch_{epoch + 1}")
        
        print("Training complete!")
        
        # Save final model
        self.save_checkpoint("final_model")
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint."""
        checkpoint_dir = Path(self.training_config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = checkpoint_dir / name
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        if self.model_config.use_openclip:
            torch.save(self.model.state_dict(), checkpoint_path / "model.pt")
        else:
            self.model.save_pretrained(checkpoint_path)
            self.processor.save_pretrained(checkpoint_path)
        
        # Save training state
        torch.save({
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer else None,
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
        }, checkpoint_path / "training_state.pt")
        
        print(f"Saved checkpoint to {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        
        if self.model_config.use_openclip:
            self.model.load_state_dict(torch.load(checkpoint_path / "model.pt"))
        else:
            self.model = CLIPModel.from_pretrained(checkpoint_path)
            self.processor = CLIPProcessor.from_pretrained(checkpoint_path)
        
        self.model = self.model.to(self.device)
        
        # Load training state if available
        training_state_path = checkpoint_path / "training_state.pt"
        if training_state_path.exists():
            state = torch.load(training_state_path)
            self.current_epoch = state["epoch"]
            self.global_step = state["global_step"]
            self.best_val_loss = state["best_val_loss"]
        
        print(f"Loaded checkpoint from {checkpoint_path}")


def compute_retrieval_metrics(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    k_values: List[int] = [1, 5, 10]
) -> Dict[str, float]:
    """
    Compute retrieval metrics (Recall@K) for evaluation.
    
    Args:
        image_embeddings: (N, D) image embeddings
        text_embeddings: (N, D) text embeddings
        k_values: List of K values for Recall@K
    
    Returns:
        Dictionary of metrics
    """
    # Normalize
    image_embeddings = F.normalize(image_embeddings, dim=-1)
    text_embeddings = F.normalize(text_embeddings, dim=-1)
    
    # Compute similarity
    similarity = torch.matmul(image_embeddings, text_embeddings.T)
    
    # Ground truth: diagonal elements
    num_samples = similarity.size(0)
    labels = torch.arange(num_samples)
    
    metrics = {}
    
    # Image-to-text retrieval
    i2t_ranks = similarity.argsort(dim=1, descending=True)
    for k in k_values:
        correct = (i2t_ranks[:, :k] == labels.unsqueeze(1)).any(dim=1).float().mean()
        metrics[f"i2t_R@{k}"] = correct.item()
    
    # Text-to-image retrieval
    t2i_ranks = similarity.T.argsort(dim=1, descending=True)
    for k in k_values:
        correct = (t2i_ranks[:, :k] == labels.unsqueeze(1)).any(dim=1).float().mean()
        metrics[f"t2i_R@{k}"] = correct.item()
    
    return metrics
