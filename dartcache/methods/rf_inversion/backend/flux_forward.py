from typing import Any, Dict, Optional
import atexit
import json
import os
import torch

_TRACE_CALLS_PATH = os.environ.get("DARTCACHE_TRACE_CALLS_PATH")
_TRACE_CALLS = []

def _write_trace_calls():
    if not _TRACE_CALLS_PATH:
        return
    os.makedirs(os.path.dirname(_TRACE_CALLS_PATH), exist_ok=True)
    with open(_TRACE_CALLS_PATH, "w", encoding="utf-8") as handle:
        json.dump(_TRACE_CALLS, handle, indent=2)
        handle.write("\n")

atexit.register(_write_trace_calls)

def _trace_transformer_call(joint_attention_kwargs):
    if not _TRACE_CALLS_PATH:
        return
    joint_attention_kwargs = joint_attention_kwargs or {}
    current = joint_attention_kwargs.get("current", {})
    use_cache = bool(joint_attention_kwargs.get("use_cache", False))
    call_type = "full_no_cache"
    if use_cache:
        try:
            from dartcache.methods.rf_inversion.backend.cache import cal_type

            cal_type(joint_attention_kwargs["cache_dic"], current)
            call_type = current.get("type", "unknown")
        except Exception as exc:
            call_type = f"trace_error:{type(exc).__name__}"
    _TRACE_CALLS.append(
        {
            "phase": current.get("phase", "default"),
            "step": int(current.get("step", -1)),
            "type": call_type,
            "use_cache": use_cache,
            "inv_adaptive_anchors": list(current.get("inv_adaptive_anchors", [])),
            "denoise_adaptive_anchors": list(current.get("denoise_adaptive_anchors", [])),
        }
    )

# FluxTransformer2DModel
def forward(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor = None,
    pooled_projections: torch.Tensor = None,
    timestep: torch.LongTensor = None,
    img_ids: torch.Tensor = None,
    txt_ids: torch.Tensor = None,
    guidance: torch.Tensor = None,
    joint_attention_kwargs: Optional[Dict[str, Any]] = {},
    return_dict: bool = True,
):
    _trace_transformer_call(joint_attention_kwargs)
    lora_scale = 1.0
    hidden_states = self.x_embedder(hidden_states)

    timestep = timestep.to(hidden_states.dtype) * 1000
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
    else:
        guidance = None
    temb = (
        self.time_text_embed(timestep, pooled_projections)
        if guidance is None
        else self.time_text_embed(timestep, guidance, pooled_projections)
    )
    encoder_hidden_states = self.context_embedder(encoder_hidden_states)
    if txt_ids.ndim == 3:
        logger.warning(
            "Passing `txt_ids` 3d torch.Tensor is deprecated."
            "Please remove the batch dimension and pass it as a 2d torch Tensor"
        )
        txt_ids = txt_ids[0]
    if img_ids.ndim == 3:
        logger.warning(
            "Passing `img_ids` 3d torch.Tensor is deprecated."
            "Please remove the batch dimension and pass it as a 2d torch Tensor"
        )
        img_ids = img_ids[0]

    ids = torch.cat((txt_ids, img_ids), dim=0)
    image_rotary_emb = self.pos_embed(ids)
    
    # from joint_attention_kwargs
    current = joint_attention_kwargs['current']
    current_layer = 0
    for index_block, block in enumerate(self.transformer_blocks):
        current['layer'] = current_layer
        current_layer += 1
        encoder_hidden_states, hidden_states = block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
            image_rotary_emb=image_rotary_emb,
            joint_attention_kwargs=joint_attention_kwargs,
        )
    hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
    for index_block, block in enumerate(self.single_transformer_blocks):
        current['layer'] = current_layer
        current_layer += 1
        hidden_states = block(
            hidden_states=hidden_states,
            temb=temb,
            image_rotary_emb=image_rotary_emb,
            joint_attention_kwargs=joint_attention_kwargs,
        )
    hidden_states = hidden_states[:, encoder_hidden_states.shape[1] :, ...]

    hidden_states = self.norm_out(hidden_states, temb)
    output = self.proj_out(hidden_states)
    if not return_dict:
        return (output,)
