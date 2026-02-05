"""
LFM2.5-VL Vision Language Model wrapper for diagnostic tasks.
Handles model loading, inference, and integration with GRPO training.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
from typing import Dict, List, Optional, Union
from PIL import Image
import warnings


class LFMDiagnosticVLM:
    """
    Wrapper for LiquidAI LFM2.5-VL-1.6B model for diagnostic tasks.
    Supports text + image input with diagnostic text output.
    """

    def __init__(
        self,
        model_name: str = "LiquidAI/LFM2.5-VL-1.6B",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
    ):
        """
        Initialize the VLM model.

        Args:
            model_name: HuggingFace model identifier
            device: Device to load model on
            load_in_8bit: Enable 8-bit quantization for training
            load_in_4bit: Enable 4-bit quantization for training
        """
        self.model_name = model_name
        self.device = device

        print(f"Loading {model_name} on {device}...")

        # Load tokenizer and processor
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            self.processor = AutoProcessor.from_pretrained(
                model_name,
                trust_remote_code=True
            )
        except Exception as e:
            warnings.warn(f"Could not load processor: {e}. Falling back to tokenizer only.")
            self.processor = None

        # Load model with optional quantization
        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.bfloat16 if device == "cuda" else torch.float32,
        }

        if load_in_8bit:
            model_kwargs["load_in_8bit"] = True
        elif load_in_4bit:
            model_kwargs["load_in_4bit"] = True
        else:
            model_kwargs["device_map"] = device

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs
        )

        if not (load_in_8bit or load_in_4bit):
            self.model = self.model.to(device)

        self.model.eval()
        print(f"Model loaded successfully!")

    def generate_diagnostic(
        self,
        image: Union[Image.Image, str],
        text_prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
    ) -> str:
        """
        Generate diagnostic text from image and text prompt.

        Args:
            image: PIL Image or path to image file
            text_prompt: Text prompt/question about the image
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            do_sample: Whether to sample or use greedy decoding

        Returns:
            Generated diagnostic text
        """
        # Load image if path provided
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")

        # Prepare inputs
        if self.processor is not None:
            inputs = self.processor(
                text=text_prompt,
                images=image,
                return_tensors="pt"
            ).to(self.device)
        else:
            # Fallback: text-only mode for testing
            inputs = self.tokenizer(
                text_prompt,
                return_tensors="pt"
            ).to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Decode output
        generated_text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        # Extract only the generated portion (remove prompt)
        if generated_text.startswith(text_prompt):
            generated_text = generated_text[len(text_prompt):].strip()

        return generated_text

    def forward_pass(
        self,
        image: Union[Image.Image, str],
        text_prompt: str,
        response: str,
    ) -> torch.Tensor:
        """
        Forward pass for training. Computes log probabilities of response.

        Args:
            image: Input image
            text_prompt: Text prompt
            response: Target response (for teacher forcing)

        Returns:
            Log probabilities of the response tokens
        """
        # Load image if path provided
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")

        # Prepare full input (prompt + response)
        full_text = text_prompt + response

        if self.processor is not None:
            inputs = self.processor(
                text=full_text,
                images=image,
                return_tensors="pt"
            ).to(self.device)
        else:
            inputs = self.tokenizer(
                full_text,
                return_tensors="pt"
            ).to(self.device)

        # Forward pass
        outputs = self.model(**inputs)

        return outputs.logits

    def get_trainable_parameters(self):
        """Get trainable parameters for optimization."""
        return self.model.parameters()

    def save(self, save_path: str):
        """Save model checkpoint."""
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        if self.processor is not None:
            self.processor.save_pretrained(save_path)

    def load(self, load_path: str):
        """Load model checkpoint."""
        self.model = AutoModelForCausalLM.from_pretrained(
            load_path,
            trust_remote_code=True
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(load_path)
        try:
            self.processor = AutoProcessor.from_pretrained(load_path)
        except:
            pass


if __name__ == "__main__":
    # Simple test
    print("Testing LFM VLM model loading...")
    model = LFMDiagnosticVLM(load_in_8bit=False)
    print("Model loaded successfully!")

    # Test generation (would need actual image)
    # response = model.generate_diagnostic(
    #     image="test_image.jpg",
    #     text_prompt="What is the diagnosis for this image?"
    # )
    # print(f"Response: {response}")
