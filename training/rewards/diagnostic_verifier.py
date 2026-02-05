"""
Reward verification system for diagnostic tasks.

This module provides functions to verify diagnostic correctness
and compute rewards for GRPO training.
"""

from typing import Dict, List, Union, Callable
import re
from difflib import SequenceMatcher
import numpy as np


class DiagnosticVerifier:
    """
    Verifies diagnostic outputs against ground truth.
    Supports multiple verification strategies.
    """

    def __init__(
        self,
        verification_strategy: str = "exact_match",
        partial_credit: bool = True,
    ):
        """
        Initialize diagnostic verifier.

        Args:
            verification_strategy: Strategy for verification
                - "exact_match": Exact string match
                - "contains": Ground truth must be contained in response
                - "fuzzy": Fuzzy string matching
                - "semantic": Semantic similarity (requires embedding model)
                - "regex": Regular expression matching
                - "custom": Custom verification function
            partial_credit: Whether to give partial credit for partial matches
        """
        self.strategy = verification_strategy
        self.partial_credit = partial_credit

    def verify_exact_match(
        self,
        response: str,
        ground_truth: str,
        case_sensitive: bool = False,
    ) -> float:
        """
        Exact string match verification.

        Returns:
            1.0 if exact match, 0.0 otherwise
        """
        if not case_sensitive:
            response = response.lower().strip()
            ground_truth = ground_truth.lower().strip()
        else:
            response = response.strip()
            ground_truth = ground_truth.strip()

        return 1.0 if response == ground_truth else 0.0

    def verify_contains(
        self,
        response: str,
        ground_truth: str,
        case_sensitive: bool = False,
    ) -> float:
        """
        Check if ground truth is contained in response.

        Returns:
            1.0 if ground truth in response, 0.0 otherwise
        """
        if not case_sensitive:
            response = response.lower()
            ground_truth = ground_truth.lower()

        return 1.0 if ground_truth in response else 0.0

    def verify_fuzzy(
        self,
        response: str,
        ground_truth: str,
        threshold: float = 0.8,
    ) -> float:
        """
        Fuzzy string matching using sequence matcher.

        Args:
            threshold: Minimum similarity score for match

        Returns:
            Similarity score (0.0 to 1.0) if partial_credit=True,
            otherwise 1.0 if above threshold, 0.0 otherwise
        """
        similarity = SequenceMatcher(
            None,
            response.lower().strip(),
            ground_truth.lower().strip()
        ).ratio()

        if self.partial_credit:
            return similarity
        else:
            return 1.0 if similarity >= threshold else 0.0

    def verify_regex(
        self,
        response: str,
        pattern: str,
    ) -> float:
        """
        Regular expression matching.

        Args:
            pattern: Regex pattern to match

        Returns:
            1.0 if pattern matches, 0.0 otherwise
        """
        match = re.search(pattern, response, re.IGNORECASE)
        return 1.0 if match else 0.0

    def verify_keywords(
        self,
        response: str,
        keywords: List[str],
        require_all: bool = False,
    ) -> float:
        """
        Check if response contains required keywords.

        Args:
            keywords: List of keywords to check
            require_all: If True, all keywords must be present

        Returns:
            Proportion of keywords found (or 1.0/0.0 if not partial_credit)
        """
        response_lower = response.lower()
        found_count = sum(1 for kw in keywords if kw.lower() in response_lower)

        if require_all:
            score = 1.0 if found_count == len(keywords) else 0.0
        else:
            if self.partial_credit:
                score = found_count / len(keywords)
            else:
                score = 1.0 if found_count > 0 else 0.0

        return score

    def verify_multi_class(
        self,
        response: str,
        ground_truth: str,
        class_labels: List[str],
    ) -> float:
        """
        Multi-class classification verification.
        Checks if response contains the correct class label.

        Args:
            ground_truth: Correct class label
            class_labels: List of all possible class labels

        Returns:
            1.0 if correct class detected, 0.0 otherwise
        """
        response_lower = response.lower()
        ground_truth_lower = ground_truth.lower()

        # Check if ground truth class is mentioned
        if ground_truth_lower in response_lower:
            return 1.0

        # Check for partial matches if partial_credit enabled
        if self.partial_credit:
            return self.verify_fuzzy(response, ground_truth, threshold=0.8)

        return 0.0

    def verify(
        self,
        response: str,
        ground_truth: Union[str, List[str], Dict],
        **kwargs
    ) -> float:
        """
        Main verification function that dispatches to appropriate strategy.

        Args:
            response: Model's generated response
            ground_truth: Ground truth diagnostic (format depends on strategy)
            **kwargs: Additional arguments for specific strategies

        Returns:
            Reward score (0.0 to 1.0)
        """
        if self.strategy == "exact_match":
            return self.verify_exact_match(response, ground_truth)

        elif self.strategy == "contains":
            return self.verify_contains(response, ground_truth)

        elif self.strategy == "fuzzy":
            threshold = kwargs.get("threshold", 0.8)
            return self.verify_fuzzy(response, ground_truth, threshold)

        elif self.strategy == "regex":
            return self.verify_regex(response, ground_truth)

        elif self.strategy == "keywords":
            if isinstance(ground_truth, str):
                keywords = [ground_truth]
            else:
                keywords = ground_truth
            require_all = kwargs.get("require_all", False)
            return self.verify_keywords(response, keywords, require_all)

        elif self.strategy == "multi_class":
            class_labels = kwargs.get("class_labels", [])
            return self.verify_multi_class(response, ground_truth, class_labels)

        elif self.strategy == "custom":
            custom_fn = kwargs.get("custom_fn")
            if custom_fn is None:
                raise ValueError("custom_fn must be provided for custom strategy")
            return custom_fn(response, ground_truth)

        else:
            raise ValueError(f"Unknown verification strategy: {self.strategy}")


def create_reward_function(
    verifier: DiagnosticVerifier,
    reward_scale: float = 1.0,
    penalty_for_length: bool = False,
    max_length: int = 256,
) -> Callable:
    """
    Create a reward function for GRPO training.

    Args:
        verifier: DiagnosticVerifier instance
        reward_scale: Scale factor for rewards
        penalty_for_length: Penalize overly long responses
        max_length: Maximum acceptable response length

    Returns:
        Reward function that takes (image, prompt, response, ground_truth)
    """
    def reward_fn(image, prompt, response, ground_truth):
        # Base reward from verification
        base_reward = verifier.verify(response, ground_truth)

        # Scale reward
        reward = base_reward * reward_scale

        # Optional length penalty
        if penalty_for_length and len(response.split()) > max_length:
            length_penalty = 0.1 * (len(response.split()) - max_length) / max_length
            reward -= length_penalty

        return reward

    return reward_fn


# Example reward functions for common diagnostic tasks

def binary_diagnostic_reward(response: str, ground_truth: str) -> float:
    """
    Simple binary reward for binary classification diagnostics.
    Examples: "positive/negative", "normal/abnormal", "pass/fail"
    """
    verifier = DiagnosticVerifier(verification_strategy="contains")
    return verifier.verify(response, ground_truth)


def multi_class_diagnostic_reward(
    response: str,
    ground_truth: str,
    class_labels: List[str]
) -> float:
    """
    Reward for multi-class diagnostic tasks.
    """
    verifier = DiagnosticVerifier(
        verification_strategy="multi_class",
        partial_credit=False
    )
    return verifier.verify(
        response,
        ground_truth,
        class_labels=class_labels
    )


def structured_diagnostic_reward(
    response: str,
    ground_truth: Dict[str, str],
) -> float:
    """
    Reward for structured diagnostics with multiple fields.

    Example ground_truth:
    {
        "condition": "pneumonia",
        "severity": "moderate",
        "location": "right lower lobe"
    }
    """
    verifier = DiagnosticVerifier(
        verification_strategy="keywords",
        partial_credit=True
    )

    # Extract all ground truth values as keywords
    keywords = list(ground_truth.values())

    return verifier.verify(
        response,
        keywords,
        require_all=False
    )


if __name__ == "__main__":
    # Test verifier
    verifier = DiagnosticVerifier(verification_strategy="fuzzy", partial_credit=True)

    response = "The patient has pneumonia in the right lung"
    ground_truth = "pneumonia"

    score = verifier.verify(response, ground_truth)
    print(f"Verification score: {score}")

    # Test exact match
    verifier2 = DiagnosticVerifier(verification_strategy="exact_match")
    score2 = verifier2.verify("pneumonia", "pneumonia")
    print(f"Exact match score: {score2}")

    # Test keywords
    verifier3 = DiagnosticVerifier(verification_strategy="keywords", partial_credit=True)
    keywords = ["pneumonia", "right lung", "infection"]
    score3 = verifier3.verify(response, keywords, require_all=False)
    print(f"Keywords score: {score3}")
