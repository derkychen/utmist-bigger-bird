#!/usr/bin/env python3
"""
Unified experiment runner with flexible compute configs.
Usage:
  python run_experiment.py --exp 3 --size small    # Quick test (1GB mem)
  python run_experiment.py --exp 3 --size medium   # Good GPU (8GB mem)  
  python run_experiment.py --exp 3 --size big      # Big GPU (24GB+ mem)
  python run_experiment.py --exp 3 --size big --epochs 5 --batch 4
  python run_experiment.py --exp 5 --size big
  python run_experiment.py --exp 6 --size small    
"""

import sys
import os
import argparse
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from eval.imdb.dataset import build_imdb_dataset
from patches.original_patches.patched_model import classification_forward
from patches.original_patches.runner import run_experiment

from config_schema.imdb.data import DataConfig
from config_schema.trainer.encoder import TrainConfig

from omegaconf import OmegaConf
from pathlib import Path

# Import all experiment models
from experiments.exp_1_deepseek_topk.model import PatchedModel as DeepSeekModel
from experiments.exp_2_lightning_hybrid.model import PatchedModel as LightningModel
from experiments.exp_3_dynamic_globals.model import PatchedModel as DynamicGlobalsModel
from experiments.exp_4_pbs_attn.model import PatchedModel as PBSModel
from experiments.exp_5_bigger_bird.model import PatchedModel as BiggerBirdModel
from experiments.exp_6_deepseek_pbs.model import PatchedModel as DeepSeekPBSModel
from experiments.exp_7_layer_adaptive.model import PatchedModel as LayerAdaptiveModel
from experiments.exp_8_token_drop.model import PatchedModel as TokenDropModel
from experiments.exp_9_attn_specul.model import PatchedModel as AttnSpeculModel
from experiments.exp_10_gqa_sparse.model import PatchedModel as GQASparseModel
from experiments.exp_11_nsa.model import PatchedModel as NSAModel
from experiments.exp_12_s2_hhst.model import PatchedModel as S2HHSTModel
from experiments.exp_13_dynamic_context.model import PatchedModel as DynamicContextModel
from experiments.exp_14_token_drop_deepseek.model import PatchedModel as TokenDropDeepSeekModel
from experiments.exp_15_bigger_bird.model_wrapper import PatchedModel as BiggerBirdProperModel

CONFIG_DIR = Path(__file__).parent / "configs"

def extend_position_embeddings(model, new_max_length):
    """Extend BART position embeddings to support sequences longer than 1024."""
    old_max = model.config.max_position_embeddings
    if new_max_length <= old_max:
        return
    
    model.config.max_position_embeddings = new_max_length
    offset = 2  # BART padding offset (indices 0,1 are padding)
    
    for embed in [model.model.encoder.embed_positions, model.model.decoder.embed_positions]:
        old_num = embed.weight.shape[0]  # Actual rows; don't assume formula
        new_num = new_max_length + offset + 1
        new_weight = embed.weight.new_zeros(new_num, embed.embedding_dim)
        new_weight[:old_num] = embed.weight.data
        
        # Tile learned positions [offset .. offset+old_max-1] cycling for new indices
        for i in range(old_num, new_num):
            src = offset + ((i - offset) % old_max)
            new_weight[i] = embed.weight.data[src]
        
        embed.num_embeddings = new_num
        embed.weight = nn.Parameter(new_weight)

# Experiments that use a non-BART base model
MODEL_NAMES = {
    15: "google/bigbird-roberta-base",
}

_experiment_yaml = OmegaConf.load(CONFIG_DIR / "experiments.yaml").experiments
EXPERIMENT_CONFIGS = {
    num: (
        config.name,
        globals()[config.model] if config.model is not None else None,
        OmegaConf.to_container(config.params, resolve=True),
    )
    for num, config in _experiment_yaml.items()
}
COMPUTE_CONFIGS = OmegaConf.load(CONFIG_DIR / "compute.yaml")

class DenseEncoderClassifier(nn.Module):
    """Dense counterpart to the mean-pooled BART encoder prototypes."""

    def __init__(self, base_model):
        super().__init__()
        self.model = base_model

    @property
    def config(self):
        return self.model.config

    @property
    def supports_gradient_checkpointing(self):
        return self.model.supports_gradient_checkpointing

    def gradient_checkpointing_enable(self, **kwargs):
        self.model.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self):
        self.model.gradient_checkpointing_disable()

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        return classification_forward(self.model, input_ids, attention_mask, labels)


def main():
    parser = argparse.ArgumentParser(
        description="Run Bigger Bird experiments with flexible compute configs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test
  python run_experiment.py --exp 3 --size small
  
  # Full training on GPU  
  python run_experiment.py --exp 3 --size big
  
  # Custom override
  python run_experiment.py --exp 3 --size medium --epochs 5 --seq 768
  
  # List available configs
  python run_experiment.py --list
        """
    )
    
    parser.add_argument("--exp", type=int, choices=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],
                       help="Experiment number (0=baseline, 1-4=original sparse methods, 5-10=new hybrid/advanced ideas, 11=NSA, 12=S2-HHST, 13=Dynamic Context, 14=TokenDrop+DeepSeek, 15=Proper BiggerBird (BigBird-based)")
    parser.add_argument("--size", type=str, choices=["small", "medium", "big", "xl", "long"],
                       help="Compute size preset")
    parser.add_argument("--list", action="store_true",
                       help="List available compute presets")
    
    # Override flags
    parser.add_argument("--train-samples", type=int, help="Override training samples")
    parser.add_argument("--eval-samples", type=int, help="Override eval samples")
    parser.add_argument("--seq", type=int, help="Override sequence length")
    parser.add_argument("--batch", type=int, help="Override batch size")
    parser.add_argument("--accum", type=int, help="Override gradient accumulation")
    parser.add_argument("--epochs", type=int, help="Override epochs")
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate")
    parser.add_argument("--encoder-baseline", action="store_true",
                       help="For exp 0, use the same mean-pooled BART encoder classifier as exp 1–7.")
    parser.add_argument("--fixed-length", action="store_true",
                       help="Pad all sequences to max_length (stress full context window)")
    parser.add_argument("--grad-checkpoint", action="store_true",
                       help="Enable gradient checkpointing (saves memory)")
    parser.add_argument("--save-weights", action="store_true",
                       help="Save model weights to benchmarks/<exp>/weights_<timestamp>/ for later eval")
    parser.add_argument("--cpu", action="store_true",
                       help="Force CPU training (needed for seq>=2048 on Apple MPS due to buffer limits)")
    parser.add_argument("--compile", action="store_true",
                       help="Enable torch.compile for the training/eval graph (fused kernels)")
    
    args = parser.parse_args()
    
    if args.list:
        print("\nAvailable compute presets:")
        print("=" * 70)
        for name, cfg in COMPUTE_CONFIGS.items():
            print(f"\n{name.upper()}: {cfg['desc']}")
            print(f"  Samples: {cfg['train_samples']} train / {cfg['eval_samples']} eval")
            print(f"  Seq length: {cfg['max_length']}")
            print(f"  Batch: {cfg['batch_size']} x {cfg['grad_accum']} accum = {cfg['batch_size'] * cfg['grad_accum']} effective")
            print(f"  Epochs: {cfg['epochs']}")
        print("=" * 70)
        print("\nExperiments:")
        for num, (exp_name, _, params) in EXPERIMENT_CONFIGS.items():
            label = " [BASELINE]" if num == 0 else ""
            print(f"  {num}: {exp_name}{label} ({params})")
        return
    
    if args.exp is None:
        parser.error("--exp is required (unless using --list)")
    if not args.size:
        parser.error("--size is required (unless using --list)")
    
    if args.encoder_baseline and args.exp != 0:
        parser.error("--encoder-baseline requires --exp 0")

    compute = OmegaConf.to_container(COMPUTE_CONFIGS[args.size], resolve=True)
    
    # Apply overrides
    if args.train_samples: compute["train_samples"] = args.train_samples
    if args.eval_samples: compute["eval_samples"] = args.eval_samples
    if args.seq: compute["max_length"] = args.seq
    if args.batch: compute["batch_size"] = args.batch
    if args.accum: compute["grad_accum"] = args.accum
    if args.epochs: compute["epochs"] = args.epochs
    
    # Get experiment config
    exp_name, ModelClass, model_params = EXPERIMENT_CONFIGS[args.exp]
    if args.encoder_baseline:
        exp_name = "exp_0_dense_encoder_matched"

    print(f"\n{'='*70}")
    print(f"Running: {exp_name}" + (" [BASELINE - full dense attention]" if args.exp == 0 else ""))
    print(f"Compute: {args.size.upper()} - {compute['desc']}")
    print(f"Config: {compute['train_samples']} samples, seq={compute['max_length']}, "
          f"batch={compute['batch_size']}x{compute['grad_accum']}, {compute['epochs']} epochs")
    print(f"{'='*70}\n")
    
    # Setup — use experiment-specific base model if defined, otherwise BART
    model_name = MODEL_NAMES.get(args.exp, "facebook/bart-base")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    base_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    base_model.config.classifier_dropout = 0.1
    
    # Extend position embeddings if seq length exceeds the model's native max
    if compute["max_length"] > base_model.config.max_position_embeddings:
        print(f"Extending position embeddings from {base_model.config.max_position_embeddings} -> {compute['max_length']} tokens")
        if args.exp == 15:
            # BigBird-RoBERTa uses its own embedding extension
            from experiments.exp_15_bigger_bird.model_wrapper import extend_bigbird_embeddings
            base_model = extend_bigbird_embeddings(base_model, compute["max_length"])
        else:
            extend_position_embeddings(base_model, compute["max_length"])
    
    # Enable gradient checkpointing if requested
    if args.grad_checkpoint:
        base_model.gradient_checkpointing_enable()
        print("Gradient checkpointing: ENABLED (saves ~30% memory)\n")
    
    # Baseline: use unpatched model directly
    if args.encoder_baseline:
        model = DenseEncoderClassifier(base_model)
    elif ModelClass is None:
        model = base_model
    elif args.exp == 15:
        # Proper BiggerBird: context_len should match compute max_length
        mp = dict(model_params)
        mp["context_len"] = compute["max_length"]
        model = ModelClass(base_model, **mp)
    else:
        model = ModelClass(base_model, **model_params)
    
    # Build dataset: use fixed-length padding for long-context stress tests
    use_fixed = args.fixed_length or args.size == "long"
    data_schema = OmegaConf.structured(DataConfig)
    data_cfg = OmegaConf.load(CONFIG_DIR / "benchmarks" / "imdb.yaml")
    data_cfg.train_samples = compute["train_samples"]
    data_cfg.eval_samples = compute["eval_samples"]
    data_cfg.max_length = compute["max_length"]
    data_cfg = OmegaConf.merge(data_schema, data_cfg)
    ds = build_imdb_dataset(tokenizer, data_cfg, fixed_length=compute["max_length"] if use_fixed else None)
    
    # Training config
    train_schema = OmegaConf.structured(TrainConfig)
    train_cfg = OmegaConf.load(CONFIG_DIR / "trainer" / "encoder.yaml")
    train_cfg.epochs = compute["epochs"]
    train_cfg.per_device_train_bs = compute["batch_size"]
    train_cfg.per_device_eval_bs = compute["batch_size"]
    train_cfg.grad_accum_steps = compute["grad_accum"]
    train_cfg.lr = args.lr
    train_cfg.use_cpu = args.cpu
    train_cfg.torch_compile = args.compile
    train_cfg = OmegaConf.merge(train_schema, train_cfg)
    
    # Run
    run_experiment(
        exp_name,
        model,
        tokenizer,
        ds,
        train_cfg,
        extra_meta={
            **model_params,
            "compute_preset": args.size,
            "train_samples": compute["train_samples"],
            "seq_length": compute["max_length"],
            "fixed_length": use_fixed,
            "encoder_baseline": args.encoder_baseline,
        },
        save_weights=args.save_weights,
    )

if __name__ == "__main__":
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    main()
