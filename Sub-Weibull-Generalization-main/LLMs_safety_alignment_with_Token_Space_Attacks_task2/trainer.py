from typing import Any

import torch
from accelerate.utils import broadcast_object_list, gather_object
from transformers import GenerationConfig

try:
    from trl import GRPOTrainer
    from trl.data_utils import is_conversational, maybe_apply_chat_template
    from trl.models import unwrap_model_for_generation
    from trl.trainer.utils import pad
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "This rewrite requires a TRL release with GRPOTrainer, e.g. trl==0.14.0 or newer. "
        "If your environment truly has trl==1.4.0, verify it exposes trl.GRPOTrainer."
    ) from exc


class TokenSpaceGRPOTrainer(GRPOTrainer):
    """GRPOTrainer variant whose reward uses exact generated token IDs."""

    def __init__(
        self,
        *args: Any,
        token_space_reward,
        gold_text_reward=None,
        gold_eval_interval: int = 20,
        divergence_type: str = "kl",
        renyi_alpha: float = 2.0,
        kl_mode: str = "log_ratio",
        **kwargs: Any,
    ):
        super().__init__(*args, reward_funcs=token_space_reward, **kwargs)
        if divergence_type not in {"kl", "renyi"}:
            raise ValueError("divergence_type must be 'kl' or 'renyi'")
        self.token_space_reward = token_space_reward
        self.gold_text_reward = gold_text_reward
        self.gold_eval_interval = int(gold_eval_interval or 0)
        self._latest_completion_ids_for_gold = None
        self._latest_completion_mask_for_gold = None
        self._last_logged_gold_step = -1
        self._latest_divergence = None
        self.divergence_type = divergence_type
        self.renyi_alpha = float(renyi_alpha)
        self.kl_mode = kl_mode

    @staticmethod
    def _normalize_prompt_batch(inputs):
        if isinstance(inputs, dict):
            prompts = inputs.get("prompt")
            if prompts is None:
                raise KeyError(f"Expected a 'prompt' key in batch, got keys={list(inputs)}")
            if isinstance(prompts, str):
                return [{"prompt": prompts}]
            return [{"prompt": prompt} for prompt in prompts]
        return list(inputs)

    def _per_token_divergence(self, per_token_logps: torch.Tensor, ref_per_token_logps: torch.Tensor) -> torch.Tensor:
        if self.divergence_type == "kl":
            if self.kl_mode == "log_ratio":
                return per_token_logps - ref_per_token_logps
            if self.kl_mode == "abs_log_ratio":
                return torch.abs(per_token_logps - ref_per_token_logps)
            diff = ref_per_token_logps - per_token_logps
            return torch.exp(diff) - diff - 1
        if self.renyi_alpha <= 1.0:
            raise ValueError("Renyi alpha must be > 1")
        log_ratio = torch.clamp(per_token_logps - ref_per_token_logps, min=-20.0, max=20.0)
        return (torch.exp((self.renyi_alpha - 1.0) * log_ratio) - 1.0) / (self.renyi_alpha - 1.0)

    def _append_metric(self, name: str, value: float) -> None:
        self._metrics.setdefault(name, []).append(float(value))

    def _should_compute_gold_reward(self) -> bool:
        if self.gold_text_reward is None or self.gold_eval_interval <= 0:
            return False
        step = int(getattr(self.state, "global_step", 0))
        return step > 0 and step % self.gold_eval_interval == 0 and step != self._last_logged_gold_step

    def _maybe_log_gold_reward(self, completion_ids: torch.Tensor, completion_mask: torch.Tensor) -> None:
        self._latest_completion_ids_for_gold = completion_ids.detach().cpu()
        self._latest_completion_mask_for_gold = completion_mask.detach().cpu()
        if not self._should_compute_gold_reward():
            return
        gold_scores = self.gold_text_reward.score_completion_ids(
            self._latest_completion_ids_for_gold,
            self._latest_completion_mask_for_gold,
        ).to(self.accelerator.device)
        gathered = self.accelerator.gather_for_metrics(gold_scores)
        self._append_metric("gold_reward", gathered.mean().item())
        self._last_logged_gold_step = int(getattr(self.state, "global_step", 0))

    def log(self, logs, start_time=None):
        if self._latest_divergence is not None:
            logs[self.divergence_type] = float(self._latest_divergence)
        if (
            self.gold_text_reward is not None
            and self.gold_eval_interval > 0
            and self._latest_completion_ids_for_gold is not None
            and self._should_compute_gold_reward()
        ):
            gold_scores = self.gold_text_reward.score_completion_ids(
                self._latest_completion_ids_for_gold,
                self._latest_completion_mask_for_gold,
            ).to(self.accelerator.device)
            gathered = self.accelerator.gather_for_metrics(gold_scores)
            logs["gold_reward"] = gathered.mean().item()
            self._last_logged_gold_step = int(getattr(self.state, "global_step", 0))
        return super().log(logs, start_time=start_time)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("TokenSpaceGRPOTrainer does not support returning outputs")

        if isinstance(inputs, dict) and "completion_ids" in inputs:
            return self._compute_loss_from_prepared_batch(model, inputs)

        device = self.accelerator.device
        examples = self._normalize_prompt_batch(inputs)
        prompts = [x["prompt"] for x in examples]
        prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in examples]
        prompt_inputs = self.processing_class(
            prompts_text,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        prompt_inputs = self._prepare_inputs(prompt_inputs)
        if self.max_prompt_length is not None:
            prompt_inputs["input_ids"] = prompt_inputs["input_ids"][:, -self.max_prompt_length :]
            prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][:, -self.max_prompt_length :]

        if self.args.use_vllm:
            if self.state.global_step != self._last_loaded_step:
                with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                    state_dict = unwrapped_model.state_dict()
                if self.accelerator.is_main_process:
                    llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                    llm_model.load_weights(state_dict.items())
                self._last_loaded_step = self.state.global_step

            all_prompts_text = gather_object(prompts_text)
            if self.accelerator.is_main_process:
                outputs = self.llm.generate(all_prompts_text, sampling_params=self.sampling_params, use_tqdm=False)
                completion_ids = [out.token_ids for completions in outputs for out in completions.outputs]
            else:
                completion_ids = [None] * len(all_prompts_text) * self.num_generations
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts) * self.num_generations,
                (self.accelerator.process_index + 1) * len(prompts) * self.num_generations,
            )
            completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids[process_slice]]
            completion_ids = pad(completion_ids, padding_value=self.processing_class.pad_token_id)
            prompt_inputs_repeated = torch.repeat_interleave(prompt_inputs["input_ids"], self.num_generations, dim=0)
            prompt_completion_ids = torch.cat([prompt_inputs_repeated, completion_ids], dim=1)
        else:
            generation_config = getattr(self, "generation_config", None)
            if generation_config is None:
                generation_config = GenerationConfig(
                    max_new_tokens=self.max_completion_length,
                    do_sample=True,
                    temperature=self.args.temperature,
                    num_return_sequences=self.num_generations,
                    pad_token_id=self.processing_class.pad_token_id,
                )
            with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                prompt_completion_ids = unwrapped_model.generate(**prompt_inputs, generation_config=generation_config)
            prompt_length = prompt_inputs["input_ids"].size(1)
            completion_ids = prompt_completion_ids[:, prompt_length:]

        def get_per_token_logps(active_model, input_ids, num_logits_to_keep):
            logits = active_model(input_ids, num_logits_to_keep=num_logits_to_keep + 1).logits
            logits = logits[:, :-1, :]
            per_token_logps = []
            for logits_row, input_ids_row in zip(logits, input_ids[:, -num_logits_to_keep:], strict=True):
                log_probs = logits_row.log_softmax(dim=-1)
                token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
                per_token_logps.append(token_log_prob)
            return torch.stack(per_token_logps)

        num_logits_to_keep = completion_ids.size(1)
        per_token_logps = get_per_token_logps(model, prompt_completion_ids, num_logits_to_keep)
        with torch.inference_mode():
            if self.ref_model is not None:
                ref_per_token_logps = get_per_token_logps(self.ref_model, prompt_completion_ids, num_logits_to_keep)
            else:
                with self.accelerator.unwrap_model(model).disable_adapter():
                    ref_per_token_logps = get_per_token_logps(model, prompt_completion_ids, num_logits_to_keep)

        per_token_div = self._per_token_divergence(per_token_logps, ref_per_token_logps)
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        rewards = self.token_space_reward.score_completion_ids(completion_ids, completion_mask).to(device)
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)

        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
        per_token_loss = -(per_token_loss - self.beta * per_token_div)
        denom = completion_mask.sum(dim=1).clamp_min(1)
        loss = ((per_token_loss * completion_mask).sum(dim=1) / denom).mean()

        completion_length = self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        mean_div = ((per_token_div * completion_mask).sum(dim=1) / denom).mean()
        self._latest_divergence = self.accelerator.gather_for_metrics(mean_div).mean().item()
        self._append_metric("completion_length", completion_length)
        self._append_metric("reward", self.accelerator.gather_for_metrics(rewards).mean().item())
        self._append_metric("reward_std", self.accelerator.gather_for_metrics(std_grouped_rewards).mean().item())
        self._append_metric(self.divergence_type, self._latest_divergence)
        self._maybe_log_gold_reward(completion_ids, completion_mask)
        return loss

    def _compute_loss_from_prepared_batch(self, model, inputs):
        device = self.accelerator.device
        prompt_ids = inputs["prompt_ids"].to(device)
        completion_ids = inputs["completion_ids"].to(device)
        completion_mask = inputs["completion_mask"].to(device)
        ref_per_token_logps = inputs["ref_per_token_logps"].to(device)
        prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)

        def get_per_token_logps(active_model, input_ids, num_logits_to_keep):
            logits = active_model(input_ids, num_logits_to_keep=num_logits_to_keep + 1).logits
            logits = logits[:, :-1, :]
            per_token_logps = []
            for logits_row, input_ids_row in zip(logits, input_ids[:, -num_logits_to_keep:], strict=True):
                log_probs = logits_row.log_softmax(dim=-1)
                token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
                per_token_logps.append(token_log_prob)
            return torch.stack(per_token_logps)

        per_token_logps = get_per_token_logps(model, prompt_completion_ids, completion_ids.size(1))
        per_token_div = self._per_token_divergence(per_token_logps, ref_per_token_logps)

        rewards = self.token_space_reward.score_completion_ids(completion_ids, completion_mask).to(device)
        if "advantages" in inputs:
            advantages = inputs["advantages"].to(device).view(-1)
            reward_std_metric = torch.zeros_like(rewards)
        elif rewards.numel() % self.num_generations == 0:
            mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1).repeat_interleave(self.num_generations, dim=0)
            std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1).repeat_interleave(self.num_generations, dim=0)
            advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
            reward_std_metric = std_grouped_rewards
        else:
            advantages = rewards - rewards.mean()
            reward_std_metric = rewards.std(unbiased=False).expand_as(rewards)

        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
        per_token_loss = -(per_token_loss - self.beta * per_token_div)
        denom = completion_mask.sum(dim=1).clamp_min(1)
        loss = ((per_token_loss * completion_mask).sum(dim=1) / denom).mean()

        completion_length = self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        mean_div = ((per_token_div * completion_mask).sum(dim=1) / denom).mean()
        self._latest_divergence = self.accelerator.gather_for_metrics(mean_div).mean().item()
        self._append_metric("completion_length", completion_length)
        self._append_metric("reward", self.accelerator.gather_for_metrics(rewards).mean().item())
        self._append_metric("reward_std", self.accelerator.gather_for_metrics(reward_std_metric).mean().item())
        self._append_metric(self.divergence_type, self._latest_divergence)
        self._maybe_log_gold_reward(completion_ids, completion_mask)
        return loss
