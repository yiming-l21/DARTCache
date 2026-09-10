import argparse
from pathlib import Path
import sys
import torch
import json
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dartcache.methods.rf_inversion.backend.cache import (
    cache_init,
    convert_to_cache_index,
    edit_mask_parser,
    predefine_cache_fresh_indices,
)
from dartcache.methods.rf_inversion.backend.flux_inpaint_pipeline import FluxInpaintPipeline
from transformers import T5EncoderModel
from diffusers.utils import load_image
import importlib
from dartcache.methods.rf_inversion.backend import flux_forward
from dartcache.core.tracing import trace_enabled_for_case
import os
import types

def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "t", "yes", "y"}:
        return True
    if value in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")

def get_next_number(dirname):
    if not os.path.exists(dirname):
        os.makedirs(dirname)
    files = [f for f in os.listdir(dirname)]
    if not files:
        return 1
    nums = [int(f.split('.')[0].split('-')[-1]) for f in files if f.split('.')[0].split('-')[-1].isdigit()]
    return max(nums) + 1 if nums else 1


def parse_args():
    parser = argparse.ArgumentParser(description='DARTCache RF-Inversion inference entry point')
    parser.add_argument('--weights_dir', type=Path, required=True,
                       help='model weights directory (must contain flux1-dev.safetensors and a transformer config)')
    parser.add_argument('--config_path', type=Path, required=True,
                       help='path of backend parameter config JSON file')
    parser.add_argument('--img_config', type=Path, required=True,
                       help='path of image config JSON/JSONL file')
    parser.add_argument('--output_dir', type=Path, required=True,
                       help='output directory')
    parser.add_argument('--use_predefine', type=str2bool,
                       default=False,
                       help='whether to use predefine')
    return parser.parse_args()

def load_models(args, dtype=torch.bfloat16):
    if args.use_predefine:
        from dartcache.methods.rf_inversion.backend.flux_transformer_predefined import FluxTransformer2DModel
    else:
        from dartcache.methods.rf_inversion.backend.flux_transformer import FluxTransformer2DModel
    weights_dir = Path(args.weights_dir)
    transformer_config = weights_dir / "transformer_config.json"
    if not transformer_config.is_file():
        transformer_config = weights_dir / "transformer" / "config.json"
    if not transformer_config.is_file():
        raise FileNotFoundError(
            "Missing FLUX transformer config. Expected either "
            f"{weights_dir / 'transformer_config.json'} or {weights_dir / 'transformer' / 'config.json'}."
        )
    transformer = FluxTransformer2DModel.from_single_file(
        pretrained_model_link_or_path_or_dict=str(weights_dir / "flux1-dev.safetensors"),
        config=str(transformer_config),
        torch_dtype=dtype,
        local_files_only=True)
    
    text_encoder_2 = T5EncoderModel.from_pretrained(
        args.weights_dir, 
        subfolder="text_encoder_2", 
        torch_dtype=dtype)

    pipe = FluxInpaintPipeline.from_pretrained(
        args.weights_dir, 
        transformer=None, 
        text_encoder_2=None, 
        torch_dtype=dtype)
    pipe.transformer = transformer
    pipe.text_encoder_2 = text_encoder_2
    
        
    pipe.transformer.forward = types.MethodType(flux_forward.forward, pipe.transformer)
    offload_mode = str(os.environ.get("DARTCACHE_CPU_OFFLOAD", "")).strip().lower()
    if offload_mode in {"sequential", "seq"}:
        pipe.enable_sequential_cpu_offload()
    elif offload_mode in {"1", "true", "yes", "model"}:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to('cuda')
    
    return pipe

def generate_image(pipe, img_config, param_config, output_dir):
    main_image = load_image(img_config["image"])
    mask_image = load_image(img_config["mask_image"])
    prompt = img_config["prompt"]
    inversion_prompt = img_config.get("inversion_prompt", prompt)
    trace_root = os.environ.get("DARTCACHE_PRED_TENSOR_TRACE_DIR")
    case_id = img_config.get("case_id", img_config.get("global_index"))
    trace_case_ids_text = os.environ.get("DARTCACHE_PRED_TENSOR_CASE_IDS")
    trace_case_ids = (
        {int(value) for value in trace_case_ids_text.split(",") if value.strip()}
        if trace_case_ids_text is not None
        else None
    )
    trace_this_case = trace_enabled_for_case(trace_root, case_id, trace_case_ids)
    height=main_image.height
    width=main_image.width
    for param_idx,param in enumerate(param_config['params']):
        if 'cache_type' in param:
            ratio_scheduler = 'constant'
            use_attn_map=False
            if param['cache_type'] == 'ours_cache':
                cache_type = 'ours_cache'
            elif param['cache_type'] == 'ours_predefine':
                cache_type = 'ours_predefine'
            
        model_kwargs = {
            'fresh_ratio': param['fresh_ratio'],
            'cache_type': cache_type,
            'ratio_scheduler': ratio_scheduler,
            'force_fresh': 'global',
            'fresh_threshold': param['fresh_threshold'],
            'soft_fresh_weight': param['soft_fresh_weight'],
            'tailing_step': param['tailing_step'],
            'hw': (height//16,width//16),
            'full_steps': param.get('full_steps'),
            'phase_full_steps': param.get('phase_full_steps'),
            'phase_compute_steps': param.get('phase_compute_steps'),
            'phase_num_steps': param.get('phase_num_steps'),
            'denoise_reuse_noise': param.get('denoise_reuse_noise', False),
        }
        edit_idx=edit_mask_parser(mask_image,cascade_num=param['cascade_num'],height=height,width=width)
        cache_dic, current = cache_init(model_kwargs, param['num_inference_steps'],edit_idx)
        current['edit_idx_merged']=convert_to_cache_index(
            edit_idx,
            edit_base=param.get('edit_base',2),
            bonus_ratio=param.get('bonus_ratio',0.8),
            height=height,
            width=width,
        )
        current['edit_idx_merged']=current['edit_idx_merged'].to("cuda")
        current['denoise_dce_trace_enabled'] = bool(os.environ.get("DARTCACHE_DENOISE_DCE_TRACE_JSONL"))
        current['denoise_latent_trace_enabled'] = bool(os.environ.get("DARTCACHE_DENOISE_LATENT_TRACE_JSONL"))
        current['inv_ice_trace_enabled'] = bool(os.environ.get("DARTCACHE_INV_ICE_TRACE_JSONL")) and trace_this_case
        current['pred_tensor_trace_extended'] = str(os.environ.get("DARTCACHE_PRED_TENSOR_EXTENDED", "")).strip().lower() in {
            "1",
            "true",
            "yes",
            "y",
        }
        if trace_this_case:
            current['pred_tensor_trace_dir'] = trace_root
            current['pred_tensor_trace_case_id'] = int(case_id)
        if cache_type=='ours_predefine':
            predefine_cache_fresh_indices(cache_dic, current)
        joint_attention_kwargs = {
            'use_attn_map': use_attn_map,
            'cache_dic': cache_dic,
            'use_cache': param['use_cache'],
            'current': current,
        }
        torch.manual_seed(42)
        float_output_dir = os.environ.get("DARTCACHE_FLOAT_OUTPUT_DIR")
        res = pipe.gen(
            prompt=prompt,
            inversion_prompt=inversion_prompt,
            image=main_image, 
            mask_image=mask_image,
            num_inference_steps=param['num_inference_steps'],
            strength=param['strength'],
            height=height,
            width=width,
            joint_attention_kwargs=joint_attention_kwargs,
            generator=torch.Generator(device='cuda').manual_seed(42),
            eta=0.7 if 'eta' not in param else param['eta'],
            gamma=0.7 if 'gamma' not in param else param['gamma'],
            skip_T=3 if 'inv_skip' not in param else param['inv_skip'],
            skip_T_fwd=1 if 'fwd_skip' not in param else param['fwd_skip'],
            inv_compute_steps=param.get('inv_compute_steps'),
            inv_adaptive_config=param.get('inv_adaptive_config'),
            denoise_adaptive_config=param.get('denoise_adaptive_config'),
            denoise_full_steps=param.get('denoise_full_steps'),
            stop_timestep=4 if 'stop_timestep' not in param else param['stop_timestep'],
            mask_timestep=18 if 'mask_timestep' not in param else param['mask_timestep'],
            output_type="np" if float_output_dir else "pil",
        )
        image=res.images[0]
        num = get_next_number(output_dir)
        if float_output_dir:
            float_output_dir = Path(float_output_dir)
            float_output_dir.mkdir(parents=True, exist_ok=True)
            image = np.asarray(image, dtype=np.float32)
            np.save(float_output_dir / f"{num:03d}.npy", image)
            image = Image.fromarray(np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8))
        if trace_this_case:
            case_dir = os.path.join(trace_root, "pred_tensors", f"case_{int(case_id)}")
            os.makedirs(case_dir, exist_ok=True)
            metadata = {
                "case_id": int(case_id),
                "output_index": num,
                "prompt": prompt,
                "inversion_prompt": inversion_prompt,
                "image": img_config.get("image"),
                "mask_image": img_config.get("mask_image"),
                "height": height,
                "width": width,
                "num_inference_steps": param.get("num_inference_steps"),
                "eta": 0.7 if 'eta' not in param else param['eta'],
                "gamma": 0.7 if 'gamma' not in param else param['gamma'],
                "stop_timestep": 4 if 'stop_timestep' not in param else param['stop_timestep'],
                "mask_timestep": 18 if 'mask_timestep' not in param else param['mask_timestep'],
                "seed": 42,
                "inv_compute_steps": param.get('inv_compute_steps'),
                "denoise_full_steps": param.get('denoise_full_steps'),
                "phase_full_steps": param.get('phase_full_steps'),
                "phase_compute_steps": param.get('phase_compute_steps'),
                "pred_tensor_trace_extended": current.get('pred_tensor_trace_extended', False),
                "signal_semantics": "rf_inversion_prediction_trace_v1",
                "inversion_signal": "u_hat_t",
                "denoising_signal": "raw_noise_pred",
                "tensor_storage": "fp32_cpu_contiguous",
            }
            with open(os.path.join(case_dir, "metadata.json"), "w", encoding="utf-8") as handle:
                json.dump(metadata, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
        adaptive_trace_path = os.environ.get("DARTCACHE_INV_ADAPTIVE_TRACE_JSONL")
        if adaptive_trace_path and param.get("inv_adaptive_config"):
            os.makedirs(os.path.dirname(adaptive_trace_path), exist_ok=True)
            with open(adaptive_trace_path, "a", encoding="utf-8") as trace_file:
                trace_file.write(json.dumps({
                    "output_index": num,
                    "prompt": prompt,
                    "inversion_prompt": inversion_prompt,
                    "image": img_config.get("image"),
                    "mask_image": img_config.get("mask_image"),
                    "anchors": [int(step) for step in current.get("inv_adaptive_anchors", [])],
                    "trace": current.get("inv_adaptive_trace", []),
                }, ensure_ascii=False) + "\n")
        inv_ice_trace_path = os.environ.get("DARTCACHE_INV_ICE_TRACE_JSONL")
        if trace_this_case and current.get("inv_ice_trace"):
            case_dir = os.path.join(trace_root, "pred_tensors", f"case_{int(case_id)}")
            os.makedirs(case_dir, exist_ok=True)
            with open(os.path.join(case_dir, "inv_ice_trace.json"), "w", encoding="utf-8") as trace_file:
                json.dump(
                    {
                        "case_id": int(case_id),
                        "prompt": prompt,
                        "inversion_prompt": inversion_prompt,
                        "image": img_config.get("image"),
                        "mask_image": img_config.get("mask_image"),
                        "prediction_type": "controller_aware_velocity_u_hat",
                        "trace": current.get("inv_ice_trace", []),
                    },
                    trace_file,
                    indent=2,
                    ensure_ascii=False,
                )
                trace_file.write("\n")
        if inv_ice_trace_path and current.get("inv_ice_trace"):
            os.makedirs(os.path.dirname(inv_ice_trace_path), exist_ok=True)
            with open(inv_ice_trace_path, "a", encoding="utf-8") as trace_file:
                trace_file.write(json.dumps({
                    "output_index": num,
                    "case_id": int(case_id) if case_id is not None else None,
                    "prompt": prompt,
                    "inversion_prompt": inversion_prompt,
                    "image": img_config.get("image"),
                    "mask_image": img_config.get("mask_image"),
                    "trace": current.get("inv_ice_trace", []),
                }, ensure_ascii=False) + "\n")
        denoise_adaptive_trace_path = os.environ.get("DARTCACHE_DENOISE_ADAPTIVE_TRACE_JSONL")
        if denoise_adaptive_trace_path and param.get("denoise_adaptive_config"):
            os.makedirs(os.path.dirname(denoise_adaptive_trace_path), exist_ok=True)
            with open(denoise_adaptive_trace_path, "a", encoding="utf-8") as trace_file:
                trace_file.write(json.dumps({
                    "output_index": num,
                    "prompt": prompt,
                    "image": img_config.get("image"),
                    "mask_image": img_config.get("mask_image"),
                    "inversion_anchors": [int(step) for step in current.get("inv_adaptive_anchors", [])],
                    "denoise_anchors": [int(step) for step in current.get("denoise_adaptive_anchors", [])],
                    "trace": current.get("denoise_adaptive_trace", []),
                }, ensure_ascii=False) + "\n")
        denoise_trace_path = os.environ.get("DARTCACHE_DENOISE_DCE_TRACE_JSONL")
        if denoise_trace_path and current.get("denoise_dce_trace"):
            os.makedirs(os.path.dirname(denoise_trace_path), exist_ok=True)
            denoise_steps = (param.get("phase_full_steps") or {}).get("denoise", param.get("denoise_full_steps"))
            with open(denoise_trace_path, "a", encoding="utf-8") as trace_file:
                trace_file.write(json.dumps({
                    "output_index": num,
                    "prompt": prompt,
                    "image": img_config.get("image"),
                    "mask_image": img_config.get("mask_image"),
                    "inversion_anchors": [int(step) for step in current.get("inv_adaptive_anchors", [])],
                    "denoise_steps": [int(step) for step in denoise_steps] if denoise_steps is not None else None,
                    "trace": current.get("denoise_dce_trace", []),
                }, ensure_ascii=False) + "\n")
        denoise_latent_trace_path = os.environ.get("DARTCACHE_DENOISE_LATENT_TRACE_JSONL")
        if denoise_latent_trace_path and current.get("denoise_latent_trace"):
            os.makedirs(os.path.dirname(denoise_latent_trace_path), exist_ok=True)
            denoise_steps = (param.get("phase_full_steps") or {}).get("denoise", param.get("denoise_full_steps"))
            with open(denoise_latent_trace_path, "a", encoding="utf-8") as trace_file:
                trace_file.write(json.dumps({
                    "output_index": num,
                    "prompt": prompt,
                    "image": img_config.get("image"),
                    "mask_image": img_config.get("mask_image"),
                    "inversion_anchors": [int(step) for step in current.get("inv_adaptive_anchors", [])],
                    "denoise_steps": [int(step) for step in denoise_steps] if denoise_steps is not None else None,
                    "trace": current.get("denoise_latent_trace", []),
                }, ensure_ascii=False) + "\n")
        image.save(f"{output_dir}/{num:03d}.png")
        
    

def main():
    args = parse_args()
    
    Path(args.output_dir).mkdir(parents=True,exist_ok=True)
    
    pipe = load_models(args)
    
    img_config_path = str(args.img_config)
    with open(img_config_path, 'r') as f:
        if img_config_path.endswith('.jsonl'):
            img_configs = [json.loads(line) for line in f]
        else:
            img_configs = json.load(f)
    with open(args.config_path, 'r') as f:
        param_config = json.load(f)
    
    if img_config_path.endswith('.jsonl'):
        for img_config in img_configs:
            generate_image(pipe,img_config['imgs'][0], param_config, args.output_dir)
    else:
        for img_config in img_configs['imgs']:
            generate_image(pipe,img_config, param_config, args.output_dir)
            
if __name__ == "__main__":
    main()
