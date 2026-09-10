from __future__ import annotations

from typing import Any, Callable, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import FluxPipeline
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.flux.pipeline_flux import calculate_shift, retrieve_timesteps
from diffusers.pipelines.flux.pipeline_output import FluxPipelineOutput
from diffusers.utils.torch_utils import randn_tensor

from dartcache.cache.prediction_cache import StaticPredictionCache


class OptimalTransportRFInversionPipeline(FluxPipeline):
    """RF-Inversion with the OT guidance rule from the official OT-RF release."""

    def __init__(
        self,
        scheduler,
        vae,
        text_encoder,
        tokenizer,
        text_encoder_2,
        tokenizer_2,
        transformer,
    ):
        super().__init__(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            text_encoder_2=text_encoder_2,
            tokenizer_2=tokenizer_2,
            transformer=transformer,
        )
        self.vae_scale_factor = (
            2 ** (len(self.vae.config.block_out_channels) - 1)
            if self.vae is not None
            else 8
        )
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)
        self.default_sample_size = 128
        self.dartcache_cache_stats: dict[str, dict[str, object]] = {}

    @classmethod
    def from_pipe(cls, pipe: FluxPipeline) -> "OptimalTransportRFInversionPipeline":
        if not hasattr(pipe, "transformer"):
            raise ValueError("The provided pipeline must expose FLUX components.")
        return cls(
            scheduler=pipe.scheduler,
            vae=pipe.vae,
            text_encoder=pipe.text_encoder,
            tokenizer=pipe.tokenizer,
            text_encoder_2=pipe.text_encoder_2,
            tokenizer_2=pipe.tokenizer_2,
            transformer=pipe.transformer,
        )

    def check_inputs(
        self,
        prompt,
        prompt_2,
        inverted_latents,
        image_latents,
        latent_image_ids,
        height,
        width,
        start_timestep,
        stop_timestep,
        prompt_embeds=None,
        pooled_prompt_embeds=None,
        callback_on_step_end_tensor_inputs=None,
        max_sequence_length=None,
    ):
        super().check_inputs(
            prompt,
            prompt_2,
            height,
            width,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            max_sequence_length=max_sequence_length,
        )
        if inverted_latents is not None and (image_latents is None or latent_image_ids is None):
            raise ValueError(
                "When inverted_latents are provided, image_latents and latent_image_ids are required."
            )
        if start_timestep < 0 or start_timestep > stop_timestep:
            raise ValueError("start_timestep must be in [0, stop_timestep].")

    @torch.no_grad()
    def encode_image(self, image, dtype=None, height=None, width=None, resize_mode="default", crops_coords=None):
        image = self.image_processor.preprocess(
            image=image,
            height=height,
            width=width,
            resize_mode=resize_mode,
            crops_coords=crops_coords,
        )
        resized = self.image_processor.postprocess(image=image, output_type="pil")
        image = image.to(dtype)
        latents = self.vae.encode(image.to(self.device)).latent_dist.sample()
        latents = (latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        return latents.to(dtype), resized

    def prepare_latents_inversion(
        self,
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        image_latents,
    ):
        latent_height = int(height) // self.vae_scale_factor
        latent_width = int(width) // self.vae_scale_factor
        latents = self._pack_latents(
            image_latents,
            batch_size,
            num_channels_latents,
            latent_height,
            latent_width,
        )
        latent_image_ids = self._prepare_latent_image_ids(
            batch_size,
            latent_height // 2,
            latent_width // 2,
            device,
            dtype,
        )
        return latents, latent_image_ids

    @staticmethod
    def _prepare_latent_image_ids(batch_size, height, width, device, dtype):
        del batch_size
        latent_image_ids = torch.zeros(height, width, 3)
        latent_image_ids[..., 1] += torch.arange(height)[:, None]
        latent_image_ids[..., 2] += torch.arange(width)[None, :]
        return latent_image_ids.reshape(height * width, 3).to(device=device, dtype=dtype)

    @staticmethod
    def _unpack_latents(latents, height, width, vae_scale_factor):
        batch_size, _, channels = latents.shape
        latent_height = height // vae_scale_factor
        latent_width = width // vae_scale_factor
        latents = latents.view(
            batch_size,
            latent_height // 2,
            latent_width // 2,
            channels // 4,
            2,
            2,
        )
        latents = latents.permute(0, 3, 1, 4, 2, 5)
        return latents.reshape(
            batch_size,
            channels // 4,
            latent_height,
            latent_width,
        )

    def prepare_latents(
        self,
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        latent_height = 2 * (int(height) // (self.vae_scale_factor * 2))
        latent_width = 2 * (int(width) // (self.vae_scale_factor * 2))
        if latents is None:
            shape = (batch_size, num_channels_latents, latent_height, latent_width)
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
            latents = self._pack_latents(
                latents,
                batch_size,
                num_channels_latents,
                latent_height,
                latent_width,
            )
        else:
            latents = latents.to(device=device, dtype=dtype)
        latent_image_ids = self._prepare_latent_image_ids(
            batch_size,
            latent_height // 2,
            latent_width // 2,
            device,
            dtype,
        )
        return latents, latent_image_ids

    def get_timesteps(self, num_inference_steps, strength=1.0):
        init_timestep = min(num_inference_steps * strength, num_inference_steps)
        start = int(max(num_inference_steps - init_timestep, 0))
        timesteps = self.scheduler.timesteps[start * self.scheduler.order :]
        sigmas = self.scheduler.sigmas[start * self.scheduler.order :]
        if hasattr(self.scheduler, "set_begin_index"):
            self.scheduler.set_begin_index(start * self.scheduler.order)
        return timesteps, sigmas, num_inference_steps - start

    @torch.no_grad()
    def invert(
        self,
        image,
        source_prompt: str = "",
        source_guidance_scale: float = 0.0,
        num_inversion_steps: int = 28,
        strength: float = 1.0,
        gamma: float = 0.5,
        height: Optional[int] = None,
        width: Optional[int] = None,
        timesteps: Optional[List[int]] = None,
        dtype: Optional[torch.dtype] = None,
        joint_attention_kwargs: Optional[dict[str, Any]] = None,
        compute_steps: Optional[List[int]] = None,
        prediction_callback: Optional[Callable[[int, torch.Tensor], None]] = None,
    ):
        dtype = dtype or self.text_encoder.dtype
        batch_size = 1
        self._joint_attention_kwargs = joint_attention_kwargs
        num_channels_latents = self.transformer.config.in_channels // 4
        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor
        device = self._execution_device

        image_latents, _ = self.encode_image(image, height=height, width=width, dtype=dtype)
        image_latents, latent_image_ids = self.prepare_latents_inversion(
            batch_size,
            num_channels_latents,
            height,
            width,
            dtype,
            device,
            image_latents,
        )
        sigmas = np.linspace(1.0, 1 / num_inversion_steps, num_inversion_steps)
        image_seq_len = (int(height) // self.vae_scale_factor // 2) * (
            int(width) // self.vae_scale_factor // 2
        )
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.base_image_seq_len,
            self.scheduler.config.max_image_seq_len,
            self.scheduler.config.base_shift,
            self.scheduler.config.max_shift,
        )
        timesteps, num_inversion_steps = retrieve_timesteps(
            self.scheduler,
            num_inversion_steps,
            device,
            timesteps,
            sigmas,
            mu=mu,
        )
        _, sigmas, _ = self.get_timesteps(num_inversion_steps, strength)
        prompt_embeds, pooled_prompt_embeds, text_ids = self.encode_prompt(
            prompt=source_prompt,
            prompt_2=source_prompt,
            device=device,
        )
        guidance = None
        if self.transformer.config.guidance_embeds:
            guidance = torch.full([1], source_guidance_scale, device=device, dtype=torch.float32)

        current = image_latents
        target = torch.randn_like(current)
        step_count = len(sigmas)
        prediction_cache = StaticPredictionCache(
            compute_steps,
            step_count - 1,
            phase="inversion",
        )
        with self.progress_bar(total=step_count - 1) as progress_bar:
            for index in range(step_count - 1):
                time_fraction = torch.tensor(index / step_count, dtype=current.dtype, device=device)
                timestep = time_fraction.repeat(batch_size)
                velocity = prediction_cache.get(
                    index,
                    lambda: self.transformer(
                        hidden_states=current,
                        timestep=timestep,
                        guidance=guidance,
                        pooled_projections=pooled_prompt_embeds,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=latent_image_ids,
                        joint_attention_kwargs=self.joint_attention_kwargs,
                        return_dict=False,
                    )[0],
                )
                conditional_velocity = (target - current) / (1 - time_fraction)
                controlled_velocity = velocity + gamma * (conditional_velocity - velocity)
                if prediction_callback is not None:
                    prediction_callback(index, controlled_velocity)
                current = current + controlled_velocity * (sigmas[index] - sigmas[index + 1])
                progress_bar.update()
        self.dartcache_cache_stats["inversion"] = prediction_cache.stats()
        return current, image_latents, latent_image_ids

    @staticmethod
    def compute_ot_direction(
        current_state: torch.Tensor,
        target_state: torch.Tensor,
        timestep: float,
    ) -> torch.Tensor:
        direction = (target_state - current_state) / max(1.0 - timestep, 0.01)
        direction_norm = torch.norm(direction, dim=-1, keepdim=True)
        scale_factor = torch.minimum(
            torch.ones_like(direction_norm),
            10.0 / (direction_norm + 1e-8),
        )
        return direction * scale_factor

    @staticmethod
    def get_adaptive_transport_strength(
        step_index: int,
        total_steps: int,
        base_strength: float,
        phase_shift: float = 0.3,
    ) -> float:
        relative_step = step_index / total_steps
        falloff = 0.5 * (1.0 + np.cos(min(relative_step / phase_shift, 1.0) * np.pi))
        if relative_step < 0.05:
            falloff *= relative_step / 0.05
        return float(base_strength * falloff)

    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]] = None,
        prompt_2: Optional[Union[str, List[str]]] = None,
        inverted_latents: Optional[torch.FloatTensor] = None,
        image_latents: Optional[torch.FloatTensor] = None,
        latent_image_ids: Optional[torch.FloatTensor] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        eta: float = 1.0,
        decay_eta: bool = False,
        eta_decay_power: float = 1.0,
        strength: float = 1.0,
        start_timestep: float = 0,
        stop_timestep: float = 0.25,
        num_inference_steps: int = 28,
        sigmas: Optional[List[float]] = None,
        timesteps: Optional[List[int]] = None,
        guidance_scale: float = 3.5,
        num_images_per_prompt: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        output_type: str = "pil",
        return_dict: bool = True,
        joint_attention_kwargs: Optional[dict[str, Any]] = None,
        callback_on_step_end: Optional[Callable[[int, int, dict], None]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
        use_ot_guidance: bool = True,
        transport_strength: float = 0.1,
        ot_guidance_phase: float = 0.3,
        edit_mask: Optional[torch.FloatTensor] = None,
        use_regional_guidance: bool = False,
        respect_prompt_guidance: bool = True,
        compute_steps: Optional[List[int]] = None,
        prediction_callback: Optional[Callable[[int, torch.Tensor], None]] = None,
    ):
        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor
        self.check_inputs(
            prompt,
            prompt_2,
            inverted_latents,
            image_latents,
            latent_image_ids,
            height,
            width,
            start_timestep,
            stop_timestep,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            max_sequence_length=max_sequence_length,
        )
        self._guidance_scale = guidance_scale
        self._joint_attention_kwargs = joint_attention_kwargs
        self._interrupt = False
        do_rf_inversion = inverted_latents is not None
        if isinstance(prompt, str):
            batch_size = 1
        elif isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]
        device = self._execution_device
        lora_scale = self.joint_attention_kwargs.get("scale") if self.joint_attention_kwargs else None
        prompt_embeds, pooled_prompt_embeds, text_ids = self.encode_prompt(
            prompt=prompt,
            prompt_2=prompt_2,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
            lora_scale=lora_scale,
        )
        num_channels_latents = self.transformer.config.in_channels // 4
        if do_rf_inversion:
            latents = inverted_latents
        else:
            latents, latent_image_ids = self.prepare_latents(
                batch_size * num_images_per_prompt,
                num_channels_latents,
                height,
                width,
                prompt_embeds.dtype,
                device,
                generator,
                latents,
            )

        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
        image_seq_len = (int(height) // self.vae_scale_factor // 2) * (
            int(width) // self.vae_scale_factor // 2
        )
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            timesteps,
            sigmas,
            mu=mu,
        )
        if do_rf_inversion:
            start_timestep_index = int(start_timestep * num_inference_steps)
            stop_timestep_index = min(int(stop_timestep * num_inference_steps), num_inference_steps)
            timesteps, sigmas, num_inference_steps = self.get_timesteps(num_inference_steps, strength)
        warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)
        guidance = None
        if self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latents.shape[0])

        if use_regional_guidance and edit_mask is not None:
            if edit_mask.dim() != 4:
                raise ValueError("edit_mask must be a 4D tensor [B, 1, H, W].")
            latent_height = int(height // self.vae_scale_factor // 2)
            latent_width = int(width // self.vae_scale_factor // 2)
            edit_mask = F.interpolate(edit_mask, size=(latent_height, latent_width), mode="nearest")
            edit_mask = edit_mask.reshape(batch_size, 1, -1).transpose(1, 2)
        else:
            edit_mask = None
        if do_rf_inversion:
            original_latents = image_latents.clone()

        prediction_cache = StaticPredictionCache(
            compute_steps,
            len(timesteps),
            phase="denoising",
        )
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for index, timestep_value in enumerate(timesteps):
                if do_rf_inversion:
                    time_fraction = 1 - timestep_value / 1000
                if self.interrupt:
                    continue
                timestep = timestep_value.expand(latents.shape[0]).to(latents.dtype)
                noise_prediction = prediction_cache.get(
                    index,
                    lambda: self.transformer(
                        hidden_states=latents,
                        timestep=timestep / 1000,
                        guidance=guidance,
                        pooled_projections=pooled_prompt_embeds,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=latent_image_ids,
                        joint_attention_kwargs=self.joint_attention_kwargs,
                        return_dict=False,
                    )[0],
                )
                if prediction_callback is not None:
                    prediction_callback(index, noise_prediction)
                if do_rf_inversion:
                    velocity = -noise_prediction
                    conditional_velocity = (original_latents - latents) / (1 - time_fraction)
                    if use_ot_guidance and index / len(timesteps) < ot_guidance_phase:
                        ot_strength = self.get_adaptive_transport_strength(
                            index,
                            len(timesteps),
                            transport_strength,
                            ot_guidance_phase,
                        )
                        ot_direction = self.compute_ot_direction(latents, original_latents, time_fraction)
                        if use_regional_guidance and edit_mask is not None:
                            contribution = ot_strength * edit_mask.expand_as(velocity) * (ot_direction - velocity)
                        else:
                            contribution = ot_strength * (ot_direction - velocity)
                        if respect_prompt_guidance:
                            velocity_norm = torch.norm(velocity, dim=-1, keepdim=True)
                            direction_norm = torch.norm(ot_direction, dim=-1, keepdim=True)
                            contribution *= velocity_norm / (direction_norm + 1e-8)
                        velocity += contribution
                    eta_at_step = eta if start_timestep_index <= index < stop_timestep_index else 0.0
                    if decay_eta:
                        eta_at_step *= (1 - index / num_inference_steps) ** eta_decay_power
                    guided_velocity = velocity + eta_at_step * (conditional_velocity - velocity)
                    latents = latents + guided_velocity * (sigmas[index] - sigmas[index + 1])
                else:
                    latents = self.scheduler.step(
                        noise_prediction,
                        timestep_value,
                        latents,
                        return_dict=False,
                    )[0]
                if callback_on_step_end is not None:
                    callback_kwargs = {
                        key: locals()[key] for key in callback_on_step_end_tensor_inputs
                    }
                    callback_outputs = callback_on_step_end(self, index, timestep_value, callback_kwargs)
                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                if index == len(timesteps) - 1 or (
                    (index + 1) > warmup_steps and (index + 1) % self.scheduler.order == 0
                ):
                    progress_bar.update()
        self.dartcache_cache_stats["denoising"] = prediction_cache.stats()

        if output_type == "latent":
            image = latents
        else:
            latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
            latents = latents / self.vae.config.scaling_factor + self.vae.config.shift_factor
            image = self.vae.decode(latents, return_dict=False)[0]
            image = self.image_processor.postprocess(image, output_type=output_type)
        self.maybe_free_model_hooks()
        if not return_dict:
            return (image,)
        return FluxPipelineOutput(images=image)
