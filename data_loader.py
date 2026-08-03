## data_loader.py
"""
DeepSeekMath Dataset Loader
Handles loading and preprocessing of mathematical corpus and instruction tuning data.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset
from config import Config
from tokenizer import Tokenizer
from typing import Dict, List, Optional, Union, Tuple

class DatasetLoader:
    """
    Central module for loading and preprocessing all data required for training.
    Implements both the massive math corpus and curated instruction datasets.
    """

    def __init__(self, config: Config, tokenizer: Tokenizer):
        """
        Initialize the dataset loader with configuration and tokenizer.
        
        Args:
            config: Central configuration object containing all parameters
            tokenizer: Pre-trained tokenizer for consistent tokenization
        """
        self.config = config
        self.tokenizer = tokenizer
        
        # Build decontamination hashmaps (precomputed patterns from benchmark datasets)
        self.decontamination_lngram = self._build_decontamination_hash(config.data.decontamination.long_ngram_size)
        self.decontamination_sngram = self._build_decontamination_hash(config.data.decontamination.short_ngram_size)
        
        # Setup data directories
        self.math_corpus_dir = os.path.join(config.data.corpus.base_path, "math_shards")
        self.instruction_data_dir = "instruction_data"  # Assumes preprocessed JSONL/CVS files exist

    def _build_decontamination_hash(self, n: int) -> set:
        """
        Build a set of prohibited n-grams from benchmark datasets.
        In practice, this would be precomputed and saved to disk.
        This simplified version creates a mock set for demonstration.
        """
        # In real implementation, this would load a precomputed set from disk
        # For demonstration, we create a small mock set of prohibited n-grams
        return {
            "How to solve quadratic equations",  # <-- mock 3-gram
            "Prove that a+b = b+a"              # <-- mock 10-gram
        }

    def load_math_corpus(self) -> IterableDataset:
        """
        Load the 120B-token DeepSeekMath corpus from sharded binary files.
        Filters out benchmark-contaminated pages and yields token IDs.
        
        Yields:
            Dict containing 'input_ids' tensor and 'length' int
        """
        # In practice: Iterate over shard files in self.math_corpus_dir
        # This is a simplified mock implementation
        for shard_file in os.listdir(self.math_corpus_dir):
            if not shard_file.endswith(".bin"):
                continue
            
            # Simulated shard reading (would use torch.load in real code)
            token_ids = torch.tensor([1, 2, 3, 4, 5])  # Simulated token sequence
            
            # Decode to text for decontamination check
            text = self.tokenizer.decode(token_ids.tolist())
            
            # Perform decontamination check
            if self._is_contaminated(text):
                continue
                
            yield {
                'input_ids': token_ids,
                'length': len(token_ids)
            }

    def _is_contaminated(self, text: str) -> bool:
        """
        Check if text contains prohibited n-grams from benchmark datasets
        
        Args:
            text: Decoded text content of a page
            
        Returns:
            True if text contains any prohibited n-gram
        """
        # Check 10-gram contamination
        if len(text) >= self.config.data.decontamination.long_ngram_size:
            for i in range(len(text) - self.config.data.decontamination.long_ngram_size + 1):
                ngram = " ".join(text.split()[i:i+self.config.data.decontamination.long_ngram_size])
                if ngram in self.decontamination_lngram:
                    return True
        
        # Check short n-gram contamination (for short texts)
        if len(text) >= self.config.data.decontamination.short_ngram_size:
            for i in range(len(text) - self.config.data.decontamination.short_ngram_size + 1):
                ngram = " ".join(text.split()[i:i+self.config.data.decontamination.short_ngram_size])
                if ngram in self.decontamination_sngram:
                    return True
                    
        return False

    def load_instruction_data(self, tasks: List[str]) -> IterableDataset:
        """
        Load instruction tuning data for specified tasks.
        
        Args:
            tasks: List of task names from configuration
            
        Yields:
            Dict containing 'input_ids', 'attention_mask', 'target_ids'
        """
        # In practice: Read JSONL/CVS files from self.instruction_data_dir
        # This is a mock implementation for demonstration
        for task in tasks:
            # Simulated instruction examples
            for example in [
                {"prompt": "Solve 2x+3=7", "solution": "x = (7-3)/2"},
                {"prompt": "Prove that 1+1=2", "solution": "Statement is mathematically true"}
            ]:
                
                full_text = f"User: {example['prompt']}\nAssistant: {example['solution']}"
                tokenized = self.tokenizer.encode(full_text)
                
                # Truncate if exceeds max context length
                if len(tokenized) > self.config.model.max_context_length:
                    tokenized = tokenized[-self.config.model.max_context_length:]
                
                # Create labels (shift input_ids right by one)
                labels = tokenized[1:] + [self.tokenizer.tokenizer.pad_token_id]  # Pad if needed
                
                yield {
                    'input_ids': torch.tensor(tokenized),
                    'attention_mask': torch.ones_like(tokenized),
                    'target_ids': torch.tensor(labels)
                }

    def create_dataloader(
        self, 
        dataset_type: str = "math_corpus",
        batch_size: int = None,
        shuffle: bool = True
    ) -> DataLoader:
        """
        Create a PyTorch DataLoader from the loaded dataset.
        
        Args:
            dataset_type: Type of dataset to load ("math_corpus" or "instruction")
            batch_size: Batch size for training
            shuffle: Whether to shuffle the dataset
            
        Returns:
            Pytorch DataLoader instance
        """
        if batch_size is None:
            batch_size = self.config.train.batch_size
            
        # Get dataset based on type
        if dataset_type == "math_corpus":
            dataset = self.load_math_corpus()
        elif dataset_type == "instruction":
            tasks = self.config.sft.tasks
            dataset = self.load_instruction_data(tasks)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
            
        # Create DataLoader with custom collate function
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self._collate_fn
        )

    def _collate_fn(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """
        Collate function for batch processing.
        Pads sequences to max_context_length and creates attention masks.
        
        Args:
            batch: List of examples from dataset
            
        Returns:
            Batched tensor dictionary
        """
        max_len = self.config.model.max_context_length
        
        # Pad input IDs
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [item['input_ids'] for item in batch],
            batch_first=True,
            padding_value=self.tokenizer.tokenizer.pad_token_id
        )
        
        # Create attention mask
        attention_mask = input_ids.ne(self.tokenizer.tokenizer.pad_token_id)
        
        # If target_ids exist (for SFT), pad them similarly
        target_ids = None
        if 'target_ids' in batch[0]:
            target_ids = torch.nn.utils.rnn.pad_sequence(
                [item['target_ids'] for item in batch],
                batch_first=True,
                padding_value=self.tokenizer.tokenizer.pad_token_id
            )
            
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'target_ids': target_ids
        }
