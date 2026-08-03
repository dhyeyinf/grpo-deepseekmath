## tokenizer.py
"""
SentencePiece tokenizer tailored for the DeepSeekMath corpus.
Provides training, encoding, decoding, and vocabulary size queries.
The class respects configuration parameters defined in config.yaml.
"""

import os
from typing import List, Union, Optional

from sentencepiece import SentencePieceProcessor, SentencePieceTrainer

from config import cfg


class Tokenizer:
    """
    SentencePiece BPE tokenizer.

    Designed to be used by the data loading pipeline (`dataset_loader.py`) and
    the evaluation module (`evaluator.py`).  The same tokenizer (same vocab and
    model file) must be employed for preprocessing and evaluation to guarantee
    consistent token IDs.
    """

    def __init__(self, vocab_size: int, **kwargs) -> None:
        """
        Initialize tokenizer configuration.

        Args:
            vocab_size: Target vocabulary size (100,000 as per the paper).
            **kwargs: Additional tokenizer settings. Recognized keys (overridden
                by values in config.yaml if not provided):
                - model_type (str): SentencePiece model type.  Defaults to the
                  value of ``tokenizer.model_type`` in ``config.yaml`` or ``"BPE"``.
                - byte_fallback (bool): Whether to use byte fallback.  Defaults
                  to ``tokenizer.byte_fallback`` in config or ``True``.
                - add_bos (bool): Whether to add a BOS token.  Defaults to
                  ``tokenizer.add_bos`` in config or ``False``.
                - add_eos (bool): Whether to add an EOS token.  Defaults to
                  ``tokenizer.add_eos`` in config or ``False``.
                - model_path (str): Path where the trained model will be saved.
                  Defaults to ``tokenizer.model_path`` in config or
                  ``"./tokenizer/spm.model"``.

        The constructor loads a pre‑trained model if the file already exists,
        otherwise ``self.processor`` stays ``None`` until ``train()`` is called.
        """
        self.vocab_size: int = vocab_size

        # ---- read configuration with fallback to defaults ----
        tokenizer_cfg = cfg.get("tokenizer", {})

        # model_type (BPE/UNIGRAM/etc.)
        self.model_type: str = kwargs.get(
            "model_type", tokenizer_cfg.get("model_type", "BPE")
        )
        # byte_fallback
        self.byte_fallback: bool = kwargs.get(
            "byte_fallback", tokenizer_cfg.get("byte_fallback", True)
        )
        # bos/eos handling
        self.add_bos: bool = kwargs.get(
            "add_bos", tokenizer_cfg.get("add_bos", False)
        )
        self.add_eos: bool = kwargs.get(
            "add_eos", tokenizer_cfg.get("add_eos", False)
        )
        # model save path
        self.model_path: str = kwargs.get(
            "model_path", tokenizer_cfg.get("model_path", "./tokenizer/spm.model")
        )

        self.processor: Optional[SentencePieceProcessor] = None

        # load existing model if present
        if os.path.isfile(self.model_path) and os.path.getsize(self.model_path) > 0:
            self.processor = SentencePieceProcessor()
            self.processor.Load(self.model_path)

    def train(self, corpus_paths: Union[str, List[str]]) -> None:
        """
        Train the tokenizer on the provided corpus files.

        Args:
            corpus_paths: A single file path (str) or a list of file paths
                containing raw text (e.g., shards of the DeepSeekMath corpus).

        Raises:
            RuntimeError: If the training data cannot be read or the SentencePiece
                trainer raises an exception.

        Side Effects:
            - Writes a temporary concatenated file ( ``model_path + ".txt"`` ) to
              disk.
            - Creates the parent directory for ``self.model_path`` if needed.
            - Stores the newly trained SentencePiece processor in ``self.processor``.
        """
        # ensure output directory exists
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)

        # gather input files
        if isinstance(corpus_paths, str):
            input_files = [corpus_paths]
        else:
            input_files = corpus_paths

        # SentencePiece expects a single file for training; we concatenate here.
        concat_path = self.model_path + ".txt"
        try:
            with open(concat_path, "w", encoding="utf-8") as out_f:
                for path in input_files:
                    with open(path, "r", encoding="utf-8") as in_f:
                        out_f.write(in_f.read())
        except Exception as e:
            raise RuntimeError(
                f"Failed to concatenate corpus files for tokenizer training: {e}"
            ) from e

        # build training arguments for SentencePiece
        # The model prefix is the path without the extension; SentencePiece
        # appends '.model' automatically.
        model_prefix = self.model_path
        train_args = [
            f"--input={concat_path}",
            f"--model_prefix={model_prefix}",
            f"--vocab_size={self.vocab_size}",
            f"--model_type={self.model_type}",
            f"--byte_fallback={int(self.byte_fallback)}",
        ]
        train_args.append("--bos_id=0" if self.add_bos else "--bos_id=-1")
        train_args.append("--eos_id=1" if self.add_eos else "--eos_id=-1")

        try:
            SentencePieceTrainer.train(" ".join(train_args))
        except Exception as e:
            # clean up temporary file on failure
            if os.path.isfile(concat_path):
                os.remove(concat_path)
            raise RuntimeError(f"SentencePiece training failed: {e}") from e

        # remove temporary concatenated file
        if os.path.isfile(concat_path):
            os.remove(concat_path)

        # load the newly trained model
        self.processor = SentencePieceProcessor()
        self.processor.Load(self.model_path)

    def encode(self, text: str) -> List[int]:
        """
        Encode a string into a list of token IDs.

        Args:
            text: Input string to tokenize.

        Returns:
            List of integer token IDs.

        Raises:
            RuntimeError: If ``self.processor`` is ``None`` (i.e., the tokenizer
                has not been trained or loaded).
        """
        if self.processor is None:
            raise RuntimeError(
                "Tokenizer has not been trained or loaded. Call train() first."
            )
        return self.processor.EncodeAsIds(text)

    def decode(self, ids: List[int]) -> str:
        """
        Decode a list of token IDs back to a string.

        Args:
            ids: Token IDs to decode.

        Returns:
            Decoded string.

        Raises:
            RuntimeError: If ``self.processor`` is ``None``.
        """
        if self.processor is None:
            raise RuntimeError(
                "Tokenizer has not been trained or loaded. Call train() first."
            )
        return self.processor.DecodeIds(ids)

    def vocab_size(self) -> int:
        """
        Return the configured vocabulary size.

        Returns:
            Vocabulary size (100,000 for DeepSeekMath).
        """
        return self.vocab_size
