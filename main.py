## main.py
import argparse
import os
import json
import torch
from typing import Any, Dict, List, Optional

# Import configuration and utility modules
from config import Config
from utils import set_seed, create_optimizer, get_lr_scheduler, write_json

# Import data handling and model components
from tokenizer import Tokenizer
from model import PolicyModel
from data_loader import DatasetLoader
from trainer import SupervisedTrainer
from reward_model import RewardModel
from grpo_trainer import GRPOTrainer
from evaluator import Evaluator

def main():
    # --------------------------- #
    # 1. Argument Parsing & Config Loading
    # --------------------------- #
    parser = argparse.ArgumentParser(description="DeepSeekMath Reproduction Pipeline")
    parser.add_argument("--mode", choices=["sft", "grpo", "evaluate", "full"], required=True,
                        help="Execution mode: sft (supervised fine-tuning), grpo (reinforcement learning), evaluate (benchmark evaluation), full (full pipeline)")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration YAML file")
    args = parser.parse_args()

    # Load configuration
    cfg = Config(args.config)

    # Ensure required config sections exist (defensive)
    required_sections = ["model", "data", "sft", "grpo", "evaluation", "hardware", "logging"]
    for section in required_sections:
        if section not in cfg:
            raise ValueError(f"Missing required configuration section: {section}")

    # Set random seeds for reproducibility
    seed = cfg.get("logging.seed", 42)
    set_seed(seed)

    # --------------------------- #
    # 2. Tokenizer Setup
    # --------------------------- #
    tokenizer_path = cfg.tokenizer.model_path
    if os.path.isfile(tokenizer_path):
        # Load existing tokenizer
        tokenizer = Tokenizer(cfg.model.vocab_size)
        tokenizer.processor = torch.load(tokenizer_path, map_location="cpu")  # type: ignore
    else:
        # Train tokenizer on corpus (simplified placeholder)
        # In practice, this would use the corpus shards defined in cfg.data.corpus
        raise RuntimeError(f"Tokenizer model not found at {tokenizer_path}. Please ensure it exists or implement training.")

    # --------------------------- #
    # 3. Model Initialization
    # --------------------------- #
    # Load model from checkpoint if available
    checkpoint_dir = cfg.logging.checkpoint_dir
    model_path = os.path.join(checkpoint_dir, "final.safetensors")
    if os.path.isfile(model_path):
        model = PolicyModel.load_from_checkpoint(model_path, cfg)
    else:
        # Initialize model from scratch using config
        model = PolicyModel(cfg)

    # Move model to device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # --------------------------- #
    # 4. Data Preparation
    # --------------------------- #
    dataset_loader = DatasetLoader(cfg, tokenizer)

    # Ensure math corpus path is set (required for pretraining, though not used in sft/grpo)
    # This ensures dataset_loader can locate shards
    cfg["data"]["corpus"]["base_path"] = "./data/math_shards"

    # --------------------------- #
    # 5. Mode Execution
    # --------------------------- #
    if args.mode in ["sft", "full"]:
        # Supervised Fine-Tuning
        tasks = cfg.sft.tasks
        instruction_dataset = dataset_loader.load_instruction_data(tasks)
        train_loader = dataset_loader.create_dataloader(
            batch_size=cfg.sft.batch_size,
            shuffle=True
        )

        optimizer = create_optimizer(
            model=model,
            lr=cfg.sft.learning_rate,
            weight_decay=cfg.sft.optimizer.weight_decay
        )
        scheduler = get_lr_scheduler(
            optimizer=optimizer,
            warmup_steps=cfg.sft.warmup_steps,
            total_steps=cfg.sft.num_steps
        )
        sft_trainer = SupervisedTrainer(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            config=cfg
        )
        sft_trainer.train()

    if args.mode in ["grpo", "full"]:
        # Reinforcement Learning (GRPO)
        # Initialize reward model
        reward_model = RewardModel(cfg)
        # Create GRPO trainer (uses the same instruction data loader for questions)
        grpo_loader = dataset_loader.create_dataloader(
            batch_size=cfg.grpo.policy.max_context_length,
            shuffle=True
        )
        grpo_trainer = GRPOTrainer(
            policy_model=model,
            reward_model=reward_model,
            dataloader=grpo_loader,
            config=cfg
        )
        grpo_trainer.train()

    if args.mode in ["evaluate", "full"]:
        # Evaluation
        evaluator = Evaluator(model, tokenizer, cfg)

        # For demonstration, evaluate on a simple dummy benchmark
        # In practice, load real benchmark datasets (GSM8K, MATH, etc.)
        dummy_dataset = [
            {
                "question": "What is 2 + 2?",
                "answer": "4",
                "options": []  # No options for this simple example
            }
        ]
        metrics = evaluator.evaluate_cot(dummy_dataset)
        print("Evaluation Results:", json.dumps(metrics, indent=2))

    # --------------------------- #
    # 6. Final Checkpoint (optional)
    # --------------------------- #
    # Already saved during training; optionally save a final evaluation checkpoint
    # save_path = os.path.join(cfg.logging.checkpoint_dir, "final_evaluation.pt")
    # torch.save(model.state_dict(), save_path)

if __name__ == "__main__":
    main()
