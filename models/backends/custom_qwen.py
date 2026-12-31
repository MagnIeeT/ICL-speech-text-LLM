import sys
import os
import logging
import time
from typing import Dict, List, Optional, Tuple, Union, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from peft import LoraConfig, get_peft_model, TaskType

from utils.training_utils import load_checkpoint
from utils.environment import get_env_path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class CustomQwen(nn.Module):
    """
    Custom implementation of Qwen2 Audio model.
    Provides a standardized interface for training and inference.
    """

    def __init__(
        self,
        model_path: str = None,
        input_processor = None,
        lora: bool = True,
        low_resource: bool = True,
        lora_rank: int = 8,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        prompt_template: str = "",
        max_txt_len: int = 512,
        ckpt_path: str = None,
        device=None,
        use_fp16: bool = True,
    ):
        super().__init__()

        model_path = model_path or get_env_path("QWEN_MODEL_NAME")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = use_fp16

        logging.info(f"Loading Qwen2 Audio model from {model_path}")
        start_time = time.time()

        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if use_fp16 else torch.float32,
        )

        if input_processor is not None:
            self.input_processor = input_processor
            logging.info("CustomQwen: Using unified input_processor.")
        else:
            self.input_processor = AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=True
            )

        logging.info(f"Loaded Qwen2 Audio model in {time.time() - start_time:.2f} seconds")

        for param in self.model.parameters():
            param.requires_grad = False

        if lora:
            logging.info(f"Applying LoRA with rank={lora_rank}, alpha={lora_alpha}")
            lora_config = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                lora_dropout=lora_dropout,
                inference_mode=False,
                task_type=TaskType.CAUSAL_LM,
            )
            self.model = get_peft_model(self.model, lora_config)
            logging.info("Applied LoRA to Qwen2 Audio model")
            self.print_trainable_parameters()

        logging.info(f"Moving model to device: {self.device}")
        self.model.to(self.device)

        if ckpt_path:
            checkpoint = load_checkpoint(ckpt_path, map_location=device)
            self.model.load_state_dict(checkpoint["model_state"], strict=False)

        self.prompt_template = prompt_template
        self.max_txt_len = max_txt_len
        self.lora = lora
        self.batch_counter = 0

        logging.info(f"Initialized CustomQwen with model path: {model_path}")
        logging.info(f"Model is using {'FP16' if use_fp16 else 'FP32'} precision")

    def print_trainable_parameters(self):
        trainable_params = 0
        all_params = 0
        for _, param in self.model.named_parameters():
            all_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        logging.info(f"Trainable params: {trainable_params} ({100 * trainable_params / all_params:.2f}% of all params)")

    def get_speech_embeddings(self, samples):
        logging.debug("get_speech_embeddings called but not implemented for Qwen2")
        return None, None, None, None

    def forward(self, samples):
        start_time = time.time()
        logging.debug(f"Starting forward pass for batch {self.batch_counter}")

        input_ids = samples["input_ids"].to(self.device).long()
        attention_mask = samples["attention_mask"].to(self.device)
        input_features = samples.get("input_features")
        feature_attention_mask = samples.get("feature_attention_mask")

        # Build labels: mask padding first, then mask prompt tokens
        labels = input_ids.clone()
        labels = labels.masked_fill(attention_mask == 0, -100)
        for i, prompt_len in enumerate(samples["prompt_length"]):
            pl = int(prompt_len)
            pl = max(0, min(pl, labels.size(1)))
            labels[i, :pl] = -100

        if (labels != -100).sum().item() == 0:
            logging.error("All labels are -100. Skipping batch.")
            dummy_loss = torch.tensor(0.0, requires_grad=True, device=self.device)
            return {"loss": dummy_loss, "logits": None, "labels": labels}

        if self.batch_counter == 0:
            logging.info("=== First Batch Token Debug ===")
            decoded_last_input = self.input_processor.tokenizer.decode(input_ids[0][-30:])
            decoded_last_labels = self.input_processor.tokenizer.decode([x for x in labels[0][-30:] if x != -100])
            logging.info(f"Last 30 input tokens decoded: {decoded_last_input}")
            logging.info(f"Last 30 labels decoded: {decoded_last_labels}")
            logging.info("==============================")

        if input_features is not None:
            input_features = input_features.to(self.device)
            if self.use_fp16:
                input_features = input_features.half()
            elif input_features.dtype == torch.float16:
                input_features = input_features.float()
        else:
            logging.error(
                "input_features is None — audio was not processed. "
                "Qwen will crash if prompt contains <|AUDIO|> tokens. "
                "Check _process_audio: audio may be None or failed to process."
            )

        if feature_attention_mask is not None:
            feature_attention_mask = feature_attention_mask.to(self.device)

        with torch.cuda.amp.autocast(enabled=self.use_fp16):
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                input_features=input_features,
                feature_attention_mask=feature_attention_mask,
                labels=labels,
                return_dict=True,
            )

        logging.debug(f"Forward pass completed in {time.time() - start_time:.2f} seconds")
        if self.batch_counter < 5:
            logging.info(f"Batch {self.batch_counter} loss: {outputs.loss.item():.4f}")
        self.batch_counter += 1
        return {"loss": outputs.loss, "logits": outputs.logits, "labels": labels}

    def generate_output(self, batch, max_new_tokens: int = 20):
        input_ids = batch["input_ids"].to(self.device).long()
        attention_mask = batch["attention_mask"].to(self.device)
        input_features = batch.get("input_features")
        feature_attention_mask = batch.get("feature_attention_mask")

        if input_features is not None:
            input_features = input_features.to(self.device)
            if self.use_fp16:
                input_features = input_features.half()
            elif input_features.dtype == torch.float16:
                input_features = input_features.float()
        if feature_attention_mask is not None:
            feature_attention_mask = feature_attention_mask.to(self.device)

        import torch.nn.functional as F
        with torch.cuda.amp.autocast(enabled=self.use_fp16):
            result = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                input_features=input_features,
                feature_attention_mask=feature_attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None, top_p=None, top_k=None,   # sampling defaults of the model, unused in greedy decoding
                output_scores=True,
                return_dict_in_generate=True,
            )
            generated_ids = result.sequences
            if generated_ids.size(1) <= input_ids.size(1):
                return [""] * input_ids.size(0), [[] for _ in range(input_ids.size(0))]
            new_ids = generated_ids[:, input_ids.size(1):]

            # Per-token log probs for each generated token (free — logits already computed)
            eos_id = self.input_processor.tokenizer.eos_token_id
            token_log_probs = []
            for i in range(new_ids.size(0)):
                lps = []
                for step, score in enumerate(result.scores):
                    tok_id = new_ids[i, step].item()
                    lp = F.log_softmax(score[i], dim=-1)[tok_id].item()
                    lps.append(round(lp, 4))
                    if tok_id == eos_id:
                        break
                token_log_probs.append(lps)

            outputs = self.input_processor.tokenizer.batch_decode(
                new_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            return outputs, token_log_probs

    @torch.no_grad()
    def score_labels(self, batch, candidates, input_features=None):
        """log p(candidate + EOS | prompt) for each candidate name, one item (batch size 1).

        The prompt (with audio) runs once with a KV cache; each candidate is then scored as a
        short continuation and the cache is cropped back to the prompt. EOS is included so
        that a name that is a prefix of another (card_issue / card_issues) is not favoured.
        `input_features` overrides the batch's audio features (used for silent audio).
        """
        import torch.nn.functional as F
        input_ids = batch["input_ids"].to(self.device).long()
        if input_ids.size(0) != 1:
            raise ValueError("score_labels needs batch size 1")
        feats = batch.get("input_features") if input_features is None else input_features
        if feats is not None:
            feats = feats.to(self.device)
            feats = feats.half() if self.use_fp16 else (feats.float() if feats.dtype == torch.float16 else feats)
        fmask = batch.get("feature_attention_mask")
        fmask = fmask.to(self.device) if fmask is not None else None
        tok = self.input_processor.tokenizer
        eos_id = tok.convert_tokens_to_ids(tok.eos_token)

        with torch.cuda.amp.autocast(enabled=self.use_fp16):
            out = self.model(input_ids=input_ids, attention_mask=batch["attention_mask"].to(self.device),
                             input_features=feats, feature_attention_mask=fmask,
                             use_cache=True, return_dict=True)
            cache = out.past_key_values
            if isinstance(cache, tuple):  # legacy format has no crop()
                from transformers.cache_utils import DynamicCache
                cache = DynamicCache.from_legacy_cache(cache)
            prompt_len = cache.get_seq_length()
            first = F.log_softmax(out.logits[0, -1].float(), dim=-1)
            scores = []
            for cand in candidates:
                ids = tok(cand, add_special_tokens=False).input_ids + [eos_id]
                lp = first[ids[0]]
                if len(ids) > 1:
                    cont = self.model.language_model(
                        input_ids=torch.tensor([ids[:-1]], device=self.device),
                        past_key_values=cache, use_cache=True, return_dict=True)
                    lps = F.log_softmax(cont.logits[0].float(), dim=-1)
                    lp = lp + lps[torch.arange(len(ids) - 1), torch.tensor(ids[1:], device=self.device)].sum()
                    cache.crop(prompt_len)
                scores.append(round(float(lp), 4))
        return scores

    @classmethod
    def from_config(cls, config):
        logging.info(f"Creating CustomQwen from config: {config}")
        return cls(**config)
