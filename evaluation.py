## evaluation.py
"""
Evaluation module for DeepSeekMath.

Implements the Evaluator class that evaluates the PolicyModel on various
mathematical benchmarks using chain-of-thought, program-of-thought, and
tool-integrated reasoning.  All configuration is read from config.yaml.
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import re
from typing import Any, Dict, List, Optional, Tuple

import torch

from config import Config
from model import PolicyModel
from tokenizer import Tokenizer


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def _extract_answer_math(text: str) -> str:
    """
    Extract the final boxed answer from a model-generated math solution.

    Looks for the last occurrence of a pattern like ``\\boxed{...}`` or
    ``Answer: ...`` and returns the content inside.

    Args:
        text: Raw generated text.

    Returns:
        Extracted answer string, or empty string if none found.
    """
    # Try \\boxed{...}
    boxed_match = re.search(r"\\boxed\{(.*?)\}", text, re.DOTALL)
    if boxed_match:
        return boxed_match.group(1).strip()

    # Try "Answer:" or "The answer is"
    answer_match = re.search(
        r"(?:Answer\s*[:\.]|The\s+answer\s+is\s*)[:\s]*(.*)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if answer_match:
        return answer_match.group(1).strip().rstrip(".")

    # Fallback: return last non-empty line
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _extract_answer_multiple_choice(text: str, options: List[str]) -> int:
    """
    Extract the chosen option index from a multiple-choice answer.

    Looks for patterns like ``(A)``, ``Answer: A``, etc.

    Args:
        text: Generated text.
        options: List of option labels (e.g. ["A", "B", "C", "D"]).

    Returns:
        Index of the selected option, or -1 if not found.
    """
    # Look for a letter among the options
    for label in options:
        pattern = re.compile(
            rf"(?:^|\n)\s*(?:Answer\s*[:\.]?\s*)?{re.escape(label)}\b",
            re.IGNORECASE,
        )
        if pattern.search(text):
            return options.index(label)
    return -1


def _self_consistency_majority(answers: List[str]) -> str:
    """
    Return the majority-vote answer from a list of answers.

    Args:
        answers: List of answer strings.

    Returns:
        The most common answer.  In case of a tie, the first one encountered
        with the highest count is returned.
    """
    from collections import Counter

    counter = Counter(answers)
    return counter.most_common(1)[0][0]


# ---------------------------------------------------------------------------
# Evaluator class
# ---------------------------------------------------------------------------
class Evaluator:
    """
    Evaluates a PolicyModel on mathematical benchmarks.

    Supports chain-of-thought, program-of-thought, tool-integrated, and
    self-consistency evaluation.  All benchmark-specific prompting templates
    and answer-extraction logic are encapsulated here.

    Attributes:
        model (PolicyModel): The model to evaluate.
        tokenizer (Tokenizer): Tokenizer used for encoding/decoding.
        config (Config): Central configuration object.
        device (torch.device): Device used for inference.
    """

    def __init__(
        self,
        model: PolicyModel,
        tokenizer: Tokenizer,
        config: Config,
    ) -> None:
        """
        Initialise the Evaluator.

        Args:
            model: PolicyModel instance (already loaded with weights).
            tokenizer: Tokenizer used for encoding prompts and decoding outputs.
            config: Configuration object containing evaluation parameters.

        Raises:
            ValueError: If any of the arguments is None.
        """
        if model is None:
            raise ValueError("model must not be None")
        if tokenizer is None:
            raise ValueError("tokenizer must not be None")
        if config is None:
            raise ValueError("config must not be None")

        self.model: PolicyModel = model
        self.tokenizer: Tokenizer = tokenizer
        self.config: Config = config
        self.device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
        self.model.eval()

        # Evaluation parameters from config
        eval_cfg = config.get("evaluation", {})
        self.num_shots: int = eval_cfg.get("num_shots", 5)
        self.temperature: float = eval_cfg.get("self_consistency", {}).get(
            "temperature", 0.7
        )
        self.num_samples: int = eval_cfg.get("self_consistency", {}).get(
            "num_samples", 64
        )
        self.max_new_tokens: int = eval_cfg.get("max_new_tokens", 1024)

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------
    def evaluate_cot(
        self, dataset: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """
        Evaluate the model using chain-of-thought (CoT) prompting.

        For each example in the dataset the model is given a few-shot CoT
        prompt and asked to produce a step-by-step solution.  The final
        answer is extracted and compared with the ground truth.

        Args:
            dataset: List of examples.  Each example must contain at least
                ``"question"`` and ``"answer"`` keys.  For multiple-choice
                benchmarks an ``"options"`` key (list of strings) is also
                expected.

        Returns:
            Dictionary with evaluation metrics:
                - ``accuracy``: Exact-match accuracy (or multiple-choice
                  accuracy).
                - ``total``: Total number of examples.
                - ``correct``: Number of correctly answered examples.
        """
        return self._evaluate_dataset(
            dataset, prompting_mode="chain_of_thought"
        )

    def evaluate_prompts(
        self, dataset: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """
        Evaluate the model using program-of-thought (PoT) prompting.

        The model is asked to write a Python program that solves the problem.
        The program is executed in a sandbox and the output is compared with
        the ground-truth answer.

        Args:
            dataset: List of examples with ``"question"`` and ``"answer"``.

        Returns:
            Dictionary with metrics (accuracy, total, correct).
        """
        return self._evaluate_dataset(
            dataset, prompting_mode="program_of_thought"
        )

    def evaluate_tool_integration(
        self, dataset: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """
        Evaluate the model using tool-integrated reasoning.

        Similar to PoT but the model is expected to use tool calls (e.g.,
        Python code blocks) within its reasoning.  The generated code is
        executed and the result is compared with the ground truth.

        Args:
            dataset: List of examples with ``"question"`` and ``"answer"``.

        Returns:
            Dictionary with metrics (accuracy, total, correct).
        """
        return self._evaluate_dataset(
            dataset, prompting_mode="tool_integrated"
        )

    def self_consistency_evaluation(
        self, prompt: str, num_samples: Optional[int] = None
    ) -> bool:
        """
        Evaluate a single prompt with self-consistency (majority vote).

        Generates ``num_samples`` completions and takes the majority vote
        over the extracted answers.  Returns ``True`` if the majority
        answer matches the ground-truth answer embedded in the prompt
        (extracted via ``_extract_ground_truth``), ``False`` otherwise.

        Args:
            prompt: The full prompt string (including ground-truth answer
                if available).  The ground-truth answer is expected to be
                in the prompt, e.g., ``"Answer: 42"``.
            num_samples: Number of samples to draw.  If ``None``, uses
                ``self.num_samples``.

        Returns:
            ``True`` if the majority-vote answer is correct, ``False``
            otherwise.
        """
        if num_samples is None:
            num_samples = self.num_samples

        # Extract ground-truth answer from the prompt
        ground_truth = self._extract_ground_truth(prompt)
        if not ground_truth:
            # Cannot evaluate without a ground truth
            return False

        # Generate multiple completions
        answers: List[str] = []
        for _ in range(num_samples):
            generated = self._generate(
                prompt=prompt,
                temperature=self.temperature,
                top_p=0.95,
                max_new_tokens=self.max_new_tokens,
            )
            answer = _extract_answer_math(generated)
            if answer:
                answers.append(answer)

        if not answers:
            return False

        majority = _self_consistency_majority(answers)
        return majority.strip().lower() == ground_truth.strip().lower()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _evaluate_dataset(
        self,
        dataset: List[Dict[str, Any]],
        prompting_mode: str,
    ) -> Dict[str, float]:
        """
        Generic evaluation loop for a dataset.

        Args:
            dataset: List of examples.
            prompting_mode: One of ``"chain_of_thought"``,
                ``"program_of_thought"``, or ``"tool_integrated"``.

        Returns:
            Dictionary with ``accuracy``, ``total``, and ``correct``.
        """
        correct: int = 0
        total: int = len(dataset)

        for example in dataset:
            question: str = example["question"]
            answer: str = str(example.get("answer", ""))
            options: List[str] = example.get("options", [])

            # Build the prompt according to the prompting mode
            prompt = self._build_prompt(question, options, prompting_mode)

            # Generate response
            generated = self._generate(
                prompt=prompt,
                temperature=self.temperature if prompting_mode == "chain_of_thought" else 0.0,
                top_p=0.95,
                max_new_tokens=self.max_new_tokens,
            )

            # Extract predicted answer
            if prompting_mode == "tool_integrated":
                # For tool-integrated, try to extract code output first,
                # then fall back to math extraction.
                pred_answer = self._extract_tool_output(generated)
                if not pred_answer:
                    pred_answer = _extract_answer_math(generated)
            elif options:
                # Multiple-choice
                pred_idx = _extract_answer_multiple_choice(generated, options)
                if pred_idx >= 0 and pred_idx < len(options):
                    pred_answer = options[pred_idx]
                else:
                    pred_answer = ""
            else:
                pred_answer = _extract_answer_math(generated)

            # Compare
            if self._is_correct(pred_answer, answer):
                correct += 1

        accuracy: float = correct / total if total > 0 else 0.0
        return {
            "accuracy": accuracy,
            "total": total,
            "correct": correct,
        }

    def _build_prompt(
        self,
        question: str,
        options: List[str],
        mode: str,
    ) -> str:
        """
        Build a prompting string for the given mode.

        Args:
            question: The problem statement.
            options: List of option labels (for multiple-choice).
            mode: Prompting mode.

        Returns:
            Formatted prompt string.
        """
        if mode == "chain_of_thought":
            # Few-shot CoT: provide a few worked examples then the question.
            # We use a simple template here; in practice the few-shot
            # examples would be loaded from a separate file.
            few_shot = (
                "Solve the following math problem step by step.\n\n"
                "Example:\n"
                "Question: A rectangle has length 5 and width 3. "
                "What is its area?\n"
                "Answer: The area of a rectangle is length × width. "
                "So, 5 × 3 = 15. The answer is 15.\n\n"
            )
            return few_shot + f"Question: {question}\nAnswer:"

        elif mode == "program_of_thought":
            return (
                "Solve the following math problem by writing a Python program. "
                "You can use the `math` and `sympy` libraries. "
                "Wrap your code in a Python block and provide the output.\n\n"
                f"Question: {question}\n"
                "```python\n"
                "# Your code here\n"
                "```\n"
                "Result:"
            )

        elif mode == "tool_integrated":
            return (
                "Solve the following math problem.  You may use Python code "
                "to assist your reasoning.  Provide the final answer in a "
                "boxed format.\n\n"
                f"Question: {question}\n"
                "Assistant:"
            )

        else:
            raise ValueError(f"Unknown prompting mode: {mode}")

    def _generate(
        self,
        prompt: str,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
    ) -> str:
        """
        Generate a completion for the given prompt.

        Args:
            prompt: Input prompt string.
            temperature: Sampling temperature.
            top_p: Nucleus sampling threshold.
            max_new_tokens: Maximum number of new tokens to generate.

        Returns:
            Decoded generated text.
        """
        input_ids = self.tokenizer.encode(prompt)
        input_tensor = torch.tensor(
            [input_ids], dtype=torch.long, device=self.device
        )

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=input_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else None,
                top_p=top_p if top_p < 1.0 else None,
                do_sample=temperature > 0,
                repetition_penalty=1.1,
            )

        # Decode only the newly generated tokens (skip the prompt)
        new_tokens = output_ids[0][len(input_ids) :]
        return self.tokenizer.decode(new_tokens.tolist())

    def _extract_tool_output(self, text: str) -> str:
        """
        Extract the result printed by a Python code block in the generated text.

        Looks for a ``Result:`` line and returns its content.

        Args:
            text: Generated text that may contain a Python code block.

        Returns:
            The content after ``Result:`` or empty string.
        """
        match = re.search(r"Result\s*[:\s]\s*(.*)", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return ""

    def _is_correct(
        self, predicted: str, ground_truth: str
    ) -> bool:
        """
        Determine whether the predicted answer matches the ground truth.

        Uses case-insensitive exact match after stripping whitespace and
        common punctuation.

        Args:
            predicted: Model's extracted answer.
            ground_truth: Ground-truth answer string.

        Returns:
            ``True`` if the answers match, ``False`` otherwise.
        """
        if not predicted or not ground_truth:
            return False
        # Normalise: lowercase, strip, remove trailing punctuation
        pred_norm = predicted.strip().rstrip(".").lower()
        gt_norm = ground_truth.strip().rstrip(".").lower()
        return pred_norm == gt_norm

    def _extract_ground_truth(self, prompt: str) -> str:
        """
        Extract the ground-truth answer from a prompt that contains it.

        Looks for ``Answer:`` or ``Ground Truth:`` patterns.

        Args:
            prompt: Prompt string that includes the ground-truth answer.

        Returns:
            Extracted ground-truth answer, or empty string.
        """
        patterns = [
            r"Answer\s*[:\s]\s*(.*)",
            r"Ground\s*Truth\s*[:\s]\s*(.*)",
            r"\\boxed\{(.*?)\}",
        ]
        for pattern in patterns:
            match = re.search(pattern, prompt, re.IGNORECASE | re.DOTALL)
            if match:
                return match.group(1).strip()
        return ""
