"""
GRPO (Group Relative Policy Optimization) trainer for VLM diagnostic tasks.

GRPO optimizes the policy by comparing rewards within groups of rollouts,
reducing variance compared to standard policy gradient methods.
"""

import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple, Callable
from dataclasses import dataclass
import numpy as np
from tqdm import tqdm


@dataclass
class GRPOConfig:
    """Configuration for GRPO training."""
    learning_rate: float = 1e-5
    batch_size: int = 4
    group_size: int = 4  # Number of rollouts per prompt for comparison
    num_epochs: int = 3
    max_grad_norm: float = 1.0
    temperature: float = 0.7
    kl_penalty: float = 0.1  # KL divergence penalty coefficient
    gamma: float = 0.99  # Discount factor (usually 1.0 for single-step tasks)
    value_coef: float = 0.5  # Value function loss coefficient
    use_baseline: bool = True  # Subtract group mean as baseline


class GRPOTrainer:
    """
    GRPO trainer for vision-language diagnostic tasks.

    Training loop:
    1. Sample multiple responses per (image, prompt) pair
    2. Compute verifiable rewards for each response
    3. Compute relative advantages within each group
    4. Update policy to increase probability of high-reward responses
    """

    def __init__(
        self,
        model,
        reward_function: Callable,
        config: GRPOConfig,
        optimizer: torch.optim.Optimizer = None,
    ):
        """
        Initialize GRPO trainer.

        Args:
            model: VLM model (must have generate_diagnostic and forward_pass methods)
            reward_function: Function that takes (image, prompt, response, ground_truth)
                           and returns a scalar reward
            config: GRPO configuration
            optimizer: Optional optimizer (defaults to AdamW)
        """
        self.model = model
        self.reward_fn = reward_function
        self.config = config

        # Store reference model for KL penalty (frozen copy of initial model)
        self.ref_model = None  # Initialize on first training step

        # Optimizer
        if optimizer is None:
            self.optimizer = torch.optim.AdamW(
                model.get_trainable_parameters(),
                lr=config.learning_rate
            )
        else:
            self.optimizer = optimizer

        # Training statistics
        self.stats = {
            "loss": [],
            "reward": [],
            "kl_div": [],
        }

    def _init_ref_model(self):
        """Initialize reference model (frozen copy for KL penalty)."""
        if self.ref_model is None:
            # Create a copy of the current model
            import copy
            self.ref_model = copy.deepcopy(self.model)
            # Freeze reference model
            for param in self.ref_model.model.parameters():
                param.requires_grad = False
            self.ref_model.model.eval()

    def generate_rollouts(
        self,
        image,
        prompt: str,
        num_rollouts: int = None,
    ) -> List[str]:
        """
        Generate multiple rollout responses for a single (image, prompt) pair.

        Args:
            image: Input image
            prompt: Text prompt
            num_rollouts: Number of rollouts (defaults to config.group_size)

        Returns:
            List of generated responses
        """
        if num_rollouts is None:
            num_rollouts = self.config.group_size

        responses = []
        for _ in range(num_rollouts):
            response = self.model.generate_diagnostic(
                image=image,
                text_prompt=prompt,
                temperature=self.config.temperature,
                do_sample=True,
            )
            responses.append(response)

        return responses

    def compute_advantages(
        self,
        rewards: List[float],
    ) -> np.ndarray:
        """
        Compute advantages using group-relative normalization.

        Args:
            rewards: List of rewards for the group

        Returns:
            Array of advantages (normalized rewards)
        """
        rewards = np.array(rewards)

        if self.config.use_baseline:
            # Subtract mean and divide by std (within group)
            advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        else:
            # Just use raw rewards
            advantages = rewards

        return advantages

    def compute_policy_loss(
        self,
        image,
        prompt: str,
        responses: List[str],
        advantages: np.ndarray,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute GRPO policy loss.

        Args:
            image: Input image
            prompt: Text prompt
            responses: List of generated responses
            advantages: Advantages for each response

        Returns:
            Loss tensor and statistics dict
        """
        self._init_ref_model()

        total_loss = 0.0
        total_kl = 0.0

        for response, advantage in zip(responses, advantages):
            # Get log probabilities from current policy
            logits = self.model.forward_pass(image, prompt, response)

            # Get log probabilities from reference policy (for KL penalty)
            with torch.no_grad():
                ref_logits = self.ref_model.forward_pass(image, prompt, response)

            # Compute log probs
            log_probs = F.log_softmax(logits, dim=-1)
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)

            # Policy gradient loss (weighted by advantage)
            # Loss = -advantage * log_prob
            policy_loss = -advantage * log_probs.mean()

            # KL divergence penalty
            kl_div = F.kl_div(
                log_probs,
                ref_log_probs,
                reduction='batchmean',
                log_target=True
            )

            # Combined loss
            loss = policy_loss + self.config.kl_penalty * kl_div

            total_loss += loss
            total_kl += kl_div.item()

        # Average over group
        avg_loss = total_loss / len(responses)
        avg_kl = total_kl / len(responses)

        stats = {
            "loss": avg_loss.item(),
            "kl_div": avg_kl,
        }

        return avg_loss, stats

    def train_step(
        self,
        batch: List[Dict],
    ) -> Dict:
        """
        Single training step on a batch of (image, prompt, ground_truth) samples.

        Args:
            batch: List of dicts with keys: 'image', 'prompt', 'ground_truth'

        Returns:
            Dictionary of training statistics
        """
        self.model.model.train()

        batch_stats = {
            "loss": 0.0,
            "reward": 0.0,
            "kl_div": 0.0,
        }

        for sample in batch:
            image = sample["image"]
            prompt = sample["prompt"]
            ground_truth = sample["ground_truth"]

            # Generate multiple rollouts for this sample
            responses = self.generate_rollouts(image, prompt)

            # Compute rewards for each rollout
            rewards = [
                self.reward_fn(image, prompt, response, ground_truth)
                for response in responses
            ]

            # Compute advantages
            advantages = self.compute_advantages(rewards)

            # Compute policy loss
            loss, stats = self.compute_policy_loss(
                image, prompt, responses, advantages
            )

            # Backprop and update
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.get_trainable_parameters(),
                self.config.max_grad_norm
            )
            self.optimizer.step()

            # Accumulate stats
            batch_stats["loss"] += stats["loss"]
            batch_stats["reward"] += np.mean(rewards)
            batch_stats["kl_div"] += stats["kl_div"]

        # Average stats over batch
        for key in batch_stats:
            batch_stats[key] /= len(batch)

        return batch_stats

    def train(
        self,
        train_dataset: List[Dict],
        num_epochs: int = None,
        eval_dataset: List[Dict] = None,
    ):
        """
        Full training loop.

        Args:
            train_dataset: List of training samples
            num_epochs: Number of epochs (defaults to config.num_epochs)
            eval_dataset: Optional evaluation dataset
        """
        if num_epochs is None:
            num_epochs = self.config.num_epochs

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            # Shuffle dataset
            np.random.shuffle(train_dataset)

            # Create batches
            num_batches = len(train_dataset) // self.config.batch_size

            epoch_stats = {
                "loss": 0.0,
                "reward": 0.0,
                "kl_div": 0.0,
            }

            for i in tqdm(range(num_batches)):
                start_idx = i * self.config.batch_size
                end_idx = start_idx + self.config.batch_size
                batch = train_dataset[start_idx:end_idx]

                batch_stats = self.train_step(batch)

                # Accumulate epoch stats
                for key in epoch_stats:
                    epoch_stats[key] += batch_stats[key]

            # Average epoch stats
            for key in epoch_stats:
                epoch_stats[key] /= num_batches

            print(f"Epoch {epoch + 1} - " +
                  " - ".join([f"{k}: {v:.4f}" for k, v in epoch_stats.items()]))

            # Store stats
            for key in epoch_stats:
                self.stats[key].append(epoch_stats[key])

            # Evaluation
            if eval_dataset is not None:
                eval_stats = self.evaluate(eval_dataset)
                print(f"Eval - reward: {eval_stats['reward']:.4f}")

    def evaluate(
        self,
        eval_dataset: List[Dict],
    ) -> Dict:
        """
        Evaluate model on evaluation dataset.

        Args:
            eval_dataset: List of evaluation samples

        Returns:
            Dictionary of evaluation statistics
        """
        self.model.model.eval()

        total_reward = 0.0

        with torch.no_grad():
            for sample in eval_dataset:
                image = sample["image"]
                prompt = sample["prompt"]
                ground_truth = sample["ground_truth"]

                # Generate single response (greedy)
                response = self.model.generate_diagnostic(
                    image=image,
                    text_prompt=prompt,
                    temperature=0.0,
                    do_sample=False,
                )

                # Compute reward
                reward = self.reward_fn(image, prompt, response, ground_truth)
                total_reward += reward

        avg_reward = total_reward / len(eval_dataset)

        return {"reward": avg_reward}
