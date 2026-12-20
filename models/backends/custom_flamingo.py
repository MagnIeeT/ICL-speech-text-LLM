import logging
import time
from typing import Any, Dict, List

import torch
import torch.nn as nn
from transformers import AutoProcessor, AudioFlamingo3ForConditionalGeneration
from peft import LoraConfig, get_peft_model, TaskType

from utils.training_utils import load_checkpoint
from utils.environment import get_env_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


class CustomFlamingo(nn.Module):
    """
    Backend wrapper for nvidia/audio-flamingo-3-hf.

    Notes:
    - Uses torch.autocast(device_type="cuda", dtype=torch.bfloat16) for bf16.
    - Label construction is robust:
        * masks padding with attention_mask
        * masks prompt portion using prompt_length
        * avoids NaN loss by skipping batches where all labels are -100
    """

    def __init__(
        self,
        model_path: str = None,
        lora: bool = True,
        lora_rank: int = 8,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        prompt_template: str = "",
        max_txt_len: int = 512,
        ckpt_path: str = None,
        device=None,
        use_bf16: bool = True,
    ):
        super().__init__()

        model_path = model_path or get_env_path("FLAMINGO_MODEL_NAME")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_bf16 = use_bf16
        self.torch_dtype = torch.bfloat16 if use_bf16 else torch.float32

        logging.info("Loading Audio Flamingo 3 model from %s", model_path)
        start_time = time.time()

        self.model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=self.torch_dtype,
            trust_remote_code=True,
        )

        self.input_processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
        )

        logging.info("Loaded Audio Flamingo 3 in %.2f seconds", time.time() - start_time)

        # Freeze everything first
        for param in self.model.parameters():
            param.requires_grad = False

        if lora:
            logging.info("Applying LoRA: rank=%d, alpha=%d", lora_rank, lora_alpha)
            lora_config = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                lora_dropout=lora_dropout,
                bias="none",
                inference_mode=False,
                task_type=TaskType.CAUSAL_LM,
            )
            self.model = get_peft_model(self.model, lora_config)
            logging.info("LoRA applied to Audio Flamingo 3")
            self.print_trainable_parameters()

        logging.info("Moving model to device: %s", self.device)
        self.model.to(self.device)

        if ckpt_path:
            checkpoint = load_checkpoint(ckpt_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state"], strict=False)

        self.prompt_template = prompt_template
        self.max_txt_len = max_txt_len
        self.lora = lora
        self.batch_counter = 0

        logging.info("Initialized CustomFlamingo from %s", model_path)
        logging.info("Precision: %s", "BF16" if use_bf16 else "FP32")

    def print_trainable_parameters(self):
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        logging.info(
            "Trainable params: %d (%.2f%% of %d total)",
            trainable,
            100.0 * trainable / total,
            total,
        )

    def get_speech_embeddings(self, samples):
        logging.debug("get_speech_embeddings: not used by AF3")
        return None, None, None, None

    _SKIP_KEYS = frozenset(["prompt_length", "prompt", "text", "true_label", "dataset_type", "completion"])

    def _prepare_model_inputs(self, samples: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        model_inputs: Dict[str, torch.Tensor] = {}
        for key, value in samples.items():
            if key in self._SKIP_KEYS or key == "prompt_length":
                continue
            if not isinstance(value, torch.Tensor):
                continue

            value = value.to(self.device)

            if value.is_floating_point():
                value = value.to(self.torch_dtype)

            model_inputs[key] = value

        return model_inputs

    def _autocast_ctx(self):
        from contextlib import nullcontext
        if str(self.device).startswith("cuda") and self.use_bf16:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def forward(self, samples: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        start_time = time.time()
        logging.debug("Forward pass – batch %d", self.batch_counter)

        input_ids = samples["input_ids"].to(self.device).long()
        attention_mask = samples["attention_mask"].to(self.device)

        labels = input_ids.clone()
        labels = labels.masked_fill(attention_mask == 0, -100)

        for i, prompt_len in enumerate(samples["prompt_length"]):
            pl = int(prompt_len)
            pl = max(0, min(pl, labels.size(1)))  # clamp
            labels[i, :pl] = -100

        # Avoid NaN loss by providing a dummy_loss with a valid grad_fn
        if (labels != -100).sum().item() == 0:
            logging.error(
                "All labels are -100 (no supervised tokens). Skipping batch to avoid NaN. "
                "prompt_length=%s seq_len=%d",
                samples.get("prompt_length"),
                input_ids.size(1),
            )

            self.batch_counter += 1
            dummy_loss = sum(p.sum() for p in self.model.parameters() if p.requires_grad) * 0.0
            return {"loss": dummy_loss, "logits": None, "labels": labels}

        if self.batch_counter == 0:
            logging.info("=== First Batch Token Debug ===")
            logging.info("Last 20 input_ids : %s", input_ids[0][-20:].tolist())
            logging.info("Last 20 labels    : %s", labels[0][-20:].tolist())
            decoded_input = self.input_processor.tokenizer.decode(input_ids[0][-20:])
            decoded_labels = self.input_processor.tokenizer.decode([x for x in labels[0][-20:] if x != -100])
            logging.info("Last 20 input tokens decoded : %s", decoded_input)
            logging.info("Last 20 labels decoded       : %s", decoded_labels)
            logging.info("==============================")

        model_inputs = self._prepare_model_inputs(samples)
        model_inputs["attention_mask"] = attention_mask
        model_inputs["labels"] = labels

        model_inputs["input_ids"] = input_ids  # already set by _prepare_model_inputs but explicit for clarity

        with self._autocast_ctx():
            outputs = self.model(**model_inputs, return_dict=True)

        logging.debug("Forward done in %.2fs", time.time() - start_time)

        if self.batch_counter < 5:
            loss_val = outputs.loss.item() if outputs.loss is not None else float("nan")
            logging.info("Batch %d loss: %.4f", self.batch_counter, loss_val)

        self.batch_counter += 1
        return {"loss": outputs.loss, "logits": outputs.logits, "labels": labels}

    def generate_output(self, batch: Dict[str, Any], max_new_tokens: int = 20) -> List[str]:
        input_ids = batch["input_ids"].to(self.device).long()
        attention_mask = batch["attention_mask"].to(self.device)

        model_inputs = self._prepare_model_inputs(batch)
        model_inputs["input_ids"] = input_ids
        model_inputs["attention_mask"] = attention_mask

        with self._autocast_ctx():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        if generated_ids.size(1) <= input_ids.size(1):
            logging.error(
                "Generated sequence (%d) not longer than input (%d)",
                generated_ids.size(1),
                input_ids.size(1),
            )
            return [""] * input_ids.size(0)

        generated_ids = generated_ids[:, input_ids.size(1):]

        outputs = self.input_processor.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return outputs

    @torch.no_grad()
    def score_labels(self, batch: Dict[str, Any], candidates: List[str], input_features=None) -> List[float]:
        """log p(candidate + EOS | prompt) for each candidate name, one item (batch size 1).

        AF3 input_ids already contain one <sound> token per audio frame, so logits align with
        input_ids. All candidates are scored in one right-padded batch, with the audio
        features repeated per candidate. `input_features` overrides the audio (silence).
        """
        import torch.nn.functional as F
        input_ids = batch["input_ids"].to(self.device).long()
        if input_ids.size(0) != 1:
            raise ValueError("score_labels needs batch size 1")
        tok = self.input_processor.tokenizer
        prompt = input_ids[0][batch["attention_mask"][0].bool().to(self.device)]  # drop any padding
        cands = [tok(c + (tok.eos_token or ""), add_special_tokens=False).input_ids for c in candidates]
        K, P = len(cands), prompt.size(0)
        L = P + max(len(c) for c in cands)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids = torch.full((K, L), pad, dtype=torch.long, device=self.device)
        mask = torch.zeros((K, L), dtype=torch.long, device=self.device)
        for k, c in enumerate(cands):
            ids[k, :P] = prompt
            ids[k, P:P + len(c)] = torch.tensor(c, device=self.device)
            mask[k, :P + len(c)] = 1

        feats = batch["input_features"] if input_features is None else input_features
        fmask = batch["input_features_mask"]
        reps = (K,) + (1,) * (feats.dim() - 1)
        model_inputs = {
            "input_ids": ids, "attention_mask": mask,
            "input_features": feats.to(self.device, self.torch_dtype).repeat(*reps),
            "input_features_mask": fmask.to(self.device).repeat((K,) + (1,) * (fmask.dim() - 1)),
        }
        with self._autocast_ctx():
            logits = self.model(**model_inputs, return_dict=True).logits
        scores = []
        for k, c in enumerate(cands):
            rows = F.log_softmax(logits[k, P - 1:P - 1 + len(c)].float(), dim=-1)
            scores.append(round(float(rows[torch.arange(len(c)), torch.tensor(c, device=self.device)].sum()), 4))
        return scores

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "CustomFlamingo":
        logging.info("Creating CustomFlamingo from config: %s", config)
        return cls(**config)