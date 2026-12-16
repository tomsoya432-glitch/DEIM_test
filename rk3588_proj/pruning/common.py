import os
import sys

import torch


def _repo_root():
    start = os.path.dirname(os.path.abspath(__file__))
    while True:
        if (os.path.isdir(os.path.join(start, 'config', 'presets'))
                and os.path.isdir(os.path.join(start, 'src', 'core'))):
            return start
        parent = os.path.dirname(start)
        if parent == start:
            raise SystemExit('找不到仓库根目录（config/presets + src/core），请设置 DEIM_SRC')
        start = parent


ROOT = os.environ.get('DEIM_SRC') or _repo_root()
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load_model(preset, checkpoint):
    from config import load_preset
    from src.core.builders import build_model

    cfg = load_preset(preset)
    cfg.backbone_pretrained = None
    cfg.encoder_decoder_pretrained = None
    cfg.backbone_kwargs['pretrained'] = False
    cfg.backbone_ir_kwargs['pretrained'] = False

    model = build_model(cfg)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    weights = state['ema']['module'] if 'ema' in state else state['model']
    weights = {k[7:] if k.startswith('module.') else k: v for k, v in weights.items()}
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model


def save_checkpoint(path, model):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({'model': model.state_dict()}, path)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def export_onnx(model, path, opset=16, simplify=True):
    """导出与 export_transpose_opt.py 相同格式的静态 ONNX。"""
    export_dir = os.path.join(ROOT, 'rk3588_proj', 'export')
    if export_dir not in sys.path:
        sys.path.insert(0, export_dir)
    from export_transpose_opt import DeployModel, msda_forward_4d
    from src.models.decoder.dfine_decoder import MSDeformableAttention

    MSDeformableAttention.forward = msda_forward_4d
    model.eval()
    model.deploy()
    wrapped = DeployModel(model)

    vis = torch.rand(1, 3, 640, 640)
    ir = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        wrapped(vis, ir)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.onnx.export(
        wrapped,
        (vis, ir),
        path,
        input_names=['vis', 'ir'],
        output_names=['pred_logits', 'pred_boxes'],
        opset_version=opset,
        verbose=False,
        do_constant_folding=True,
    )
    if simplify:
        import onnx
        import onnxsim
        model_simplify, check = onnxsim.simplify(
            path, test_input_shapes={'vis': vis.shape, 'ir': ir.shape})
        onnx.save(model_simplify, path)
        print(f'Simplify onnx model {check}')

    print(f'Exported model: {path}')
