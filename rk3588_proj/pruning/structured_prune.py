"""结构化剪枝：--target linear 剪 FFN/MLP 隐藏维，conv 剪卷积通道，both 两者都剪。"""
import argparse
import re

import torch
import torch.nn as nn

from common import count_params, export_onnx, load_model, save_checkpoint

DEFAULT_SKIP_PATTERN = (
    'query_pos_head,enc_bbox_head,pre_bbox_head,dec_bbox_head,'
    'bbox_head,score_head,lqe_layers,decoder\\.decoder\\.layers\\.2\\.linear'
)


def parse_args():
    p = argparse.ArgumentParser(description='Structured pruning')
    p.add_argument('--preset', default='gmrdetr_M3FD_hgnetv2_b0')
    p.add_argument('--checkpoint', '-c', required=True)
    p.add_argument('--output', '-o', required=True, help='output pruned .pth')
    p.add_argument('--target', choices=['linear', 'conv', 'both'], default='linear')
    p.add_argument('--ratio', type=float, default=0.1,
                   help='fraction of channels removed per target')
    p.add_argument('--skip-pattern', default=DEFAULT_SKIP_PATTERN,
                   help='comma-separated regex patterns; matching linear chains are skipped '
                        '(empty string disables skipping)')
    p.add_argument('--min-hidden', type=int, default=1024,
                   help='only prune linear chains whose intermediate dim >= this value '
                        '(0 disables filtering)')
    p.add_argument('--onnx', default='', help='optional: export pruned ONNX to this path')
    p.add_argument('--opset', type=int, default=16)
    p.add_argument('--no-simplify', dest='simplify', action='store_false')
    return p.parse_args()


# ---------------------------------------------------------------------------
# common helpers
# ---------------------------------------------------------------------------

def _idx(idxs, device):
    return torch.as_tensor(idxs, dtype=torch.long, device=device)


def _keep(importance, ratio):
    n = max(1, int(round(importance.numel() * (1.0 - ratio))))
    if n >= importance.numel():
        return list(range(importance.numel()))
    return torch.topk(importance, n).indices.sort().values.tolist()


# ---------------------------------------------------------------------------
# linear / FFN / MLP hidden-dimension pruning
# ---------------------------------------------------------------------------

def _find_linear_chains(model):
    chains, seen = [], set()

    def add(entries):
        run = []

        def commit(r):
            if len(r) < 2:
                return
            key = (id(r[0][3]), id(r[-1][3]))
            if key not in seen:
                seen.add(key)
                chains.append(list(r))

        for entry in entries:
            if run and run[-1][3].out_features != entry[3].in_features:
                commit(run)
                run = []
            run.append(entry)
        commit(run)

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Sequential):
            add([(f'{name}.{i}', mod, i, c)
                 for i, c in enumerate(mod) if isinstance(c, nn.Linear)])
        layers = getattr(mod, 'layers', None)
        if isinstance(layers, (nn.ModuleList, nn.Sequential)):
            add([(f'{name}.layers.{i}', layers, i, c)
                 for i, c in enumerate(layers) if isinstance(c, nn.Linear)])
        l1, l2 = getattr(mod, 'linear1', None), getattr(mod, 'linear2', None)
        if isinstance(l1, nn.Linear) and isinstance(l2, nn.Linear):
            add([(f'{name}.linear1', mod, 'linear1', l1),
                 (f'{name}.linear2', mod, 'linear2', l2)])
    return chains


def prune_linear(model, ratio, skip_patterns=None, min_hidden=0):
    patterns = [re.compile(p) for p in (skip_patterns or []) if p]
    chains = _find_linear_chains(model)
    pruned, skipped = 0, []
    for chain in chains:
        names = [entry[0] for entry in chain]
        hidden_dims = [chain[i][3].out_features for i in range(len(chain) - 1)]
        if any(re.search(p, name) for p in patterns for name in names):
            skipped.append(names[0])
            continue
        if min_hidden > 0 and any(dim < min_hidden for dim in hidden_dims):
            skipped.append(names[0])
            continue

        keeps = []
        for i in range(len(chain) - 1):
            a, b = chain[i][3], chain[i + 1][3]
            imp = a.weight.norm(dim=1) + b.weight.norm(dim=0)
            keeps.append(_keep(imp, ratio))
        for j, (_, holder, key, lin) in enumerate(chain):
            w = lin.weight.detach()
            bias = lin.bias.detach() if lin.bias is not None else None
            if j < len(keeps):
                k = _idx(keeps[j], w.device)
                w = w.index_select(0, k)
                if bias is not None:
                    bias = bias.index_select(0, k)
            if j > 0:
                w = w.index_select(1, _idx(keeps[j - 1], w.device))
            new_lin = nn.Linear(w.shape[1], w.shape[0], bias=bias is not None,
                                device=w.device, dtype=w.dtype)
            new_lin.weight.data.copy_(w)
            if bias is not None:
                new_lin.bias.data.copy_(bias)
            new_lin.train(lin.training)
            if isinstance(holder, (nn.ModuleList, nn.Sequential)):
                holder[key] = new_lin
            else:
                setattr(holder, key, new_lin)
        pruned += 1
    return pruned, skipped


# ---------------------------------------------------------------------------
# conv channel pruning (dependency-aware, interfaces stay fixed)
# ---------------------------------------------------------------------------

def _bn_scale(bn):
    return bn.weight.detach().abs() / torch.sqrt(bn.running_var.detach() + bn.eps)


def _conv_out_imp(conv, bn=None):
    imp = conv.weight.detach().reshape(conv.weight.shape[0], -1).norm(dim=1)
    if bn is not None:
        # effective weight scale |gamma|/sqrt(var+eps); |beta| protects channels
        # whose gamma is small but still carry a large constant BN offset
        imp = imp * _bn_scale(bn) + bn.bias.detach().abs()
    return imp


def _conv_in_imp(conv, upstream_bn=None):
    w = conv.weight.detach()
    imp = w.transpose(0, 1).reshape(w.shape[1], -1).norm(dim=1)
    if upstream_bn is not None:
        imp = imp * _bn_scale(upstream_bn)
    return imp


def _conv_in_imp_at(conv, start, length, upstream_bn=None):
    w = conv.weight.detach()[:, start:start + length]
    imp = w.transpose(0, 1).reshape(length, -1).norm(dim=1)
    if upstream_bn is not None:
        imp = imp * _bn_scale(upstream_bn)
    return imp


def _slice_conv_in(conv, idxs):
    w = conv.weight.detach().index_select(1, _idx(idxs, conv.weight.device))
    conv.weight = nn.Parameter(w.contiguous(), requires_grad=conv.weight.requires_grad)
    conv.in_channels = w.shape[1]


def _slice_conv_out(conv, idxs, depthwise=False):
    k = _idx(idxs, conv.weight.device)
    w = conv.weight.detach().index_select(0, k)
    conv.weight = nn.Parameter(w.contiguous(), requires_grad=conv.weight.requires_grad)
    if conv.bias is not None:
        b = conv.bias.detach().index_select(0, k)
        conv.bias = nn.Parameter(b.contiguous(), requires_grad=conv.bias.requires_grad)
    conv.out_channels = w.shape[0]
    if depthwise:
        conv.in_channels = w.shape[0]
        conv.groups = w.shape[0]


def _slice_bn(bn, idxs):
    k = _idx(idxs, bn.weight.device)
    bn.weight = nn.Parameter(bn.weight.detach().index_select(0, k),
                             requires_grad=bn.weight.requires_grad)
    bn.bias = nn.Parameter(bn.bias.detach().index_select(0, k),
                           requires_grad=bn.bias.requires_grad)
    bn.running_mean = bn.running_mean.detach().index_select(0, k).clone()
    bn.running_var = bn.running_var.detach().index_select(0, k).clone()
    bn.num_features = len(k)


def _prune_conv_bn_act(m, in_idx=None, out_idx=None):
    if in_idx is not None:
        _slice_conv_in(m.conv, in_idx)
    if out_idx is not None:
        _slice_conv_out(m.conv, out_idx)
        _slice_bn(m.bn, out_idx)


def _prune_light_conv(m, in_idx=None, out_idx=None):
    if in_idx is not None:
        _slice_conv_in(m.conv1.conv, in_idx)
    if out_idx is not None:
        _slice_conv_out(m.conv1.conv, out_idx)
        _slice_bn(m.conv1.bn, out_idx)
        _slice_conv_out(m.conv2.conv, out_idx, depthwise=True)
        _slice_bn(m.conv2.bn, out_idx)


def _prune_cna(m, in_idx=None, out_idx=None):
    if in_idx is not None:
        _slice_conv_in(m.conv, in_idx)
    if out_idx is not None:
        _slice_conv_out(m.conv, out_idx)
        _slice_bn(m.norm, out_idx)


def prune_backbone_blocks(backbone, ratio):
    from src.models.backbone.hgnetv2 import LightConvBNAct

    n = 0
    for stage in backbone.stages:
        for block in stage.blocks:
            layers = list(block.layers)
            agg_conv = block.aggregation[0].conv
            in_ch = (layers[0].conv1.conv.in_channels
                     if isinstance(layers[0], LightConvBNAct)
                     else layers[0].conv.in_channels)
            mid = (layers[0].conv2.conv.out_channels
                   if isinstance(layers[0], LightConvBNAct)
                   else layers[0].conv.out_channels)

            keeps = []
            for i, layer in enumerate(layers):
                if isinstance(layer, LightConvBNAct):
                    out_conv, out_bn = layer.conv2.conv, layer.conv2.bn
                else:
                    out_conv, out_bn = layer.conv, layer.bn
                imp = _conv_out_imp(out_conv, out_bn)
                if i + 1 < len(layers):
                    nxt = layers[i + 1]
                    in_conv = (nxt.conv1.conv if isinstance(nxt, LightConvBNAct)
                               else nxt.conv)
                    imp = imp + _conv_in_imp(in_conv, out_bn)
                imp = imp + _conv_in_imp_at(agg_conv, in_ch + i * mid, mid, out_bn)
                keeps.append(_keep(imp, ratio))

            for i, layer in enumerate(layers):
                in_idx = None if i == 0 else keeps[i - 1]
                if isinstance(layer, LightConvBNAct):
                    _prune_light_conv(layer, in_idx, keeps[i])
                else:
                    _prune_conv_bn_act(layer, in_idx, keeps[i])

            agg_keep = list(range(in_ch))
            for i, k in enumerate(keeps):
                agg_keep.extend(in_ch + i * mid + j for j in k)
            _slice_conv_in(agg_conv, agg_keep)
            n += 1
    return n


def _prune_vgg_block(block, in_idx, out_idx):
    if block.reparam is not None:
        raise RuntimeError('请对未 deploy 的模型剪枝')
    _prune_cna(block.branch3, in_idx, out_idx)
    _prune_cna(block.branch1, in_idx, out_idx)


def _prune_csp_layer(layer, in_idx, out_idx):
    _prune_cna(layer.path1, in_idx, out_idx)
    _prune_cna(layer.path2, in_idx, out_idx)
    for block in layer.blocks:
        _prune_vgg_block(block, out_idx, out_idx)


def prune_rep_blocks(model, ratio):
    from src.models.encoder.dual_encoder import RepNCSPELAN4

    n = 0
    for module in model.modules():
        if not isinstance(module, RepNCSPELAN4):
            continue
        cv2_csp, cv2_conv = module.cv2[0], module.cv2[1]
        cv3_csp, cv3_conv = module.cv3[0], module.cv3[1]
        cv4 = module.cv4
        mid = cv2_conv.conv.in_channels
        split = module.cv1.conv.out_channels
        off_c, off_d = split, split + mid

        imp_c = (_conv_out_imp(cv2_conv.conv, cv2_conv.norm)
                 + _conv_in_imp(cv3_csp.path1.conv, cv2_conv.norm)
                 + _conv_in_imp(cv3_csp.path2.conv, cv2_conv.norm)
                 + _conv_in_imp_at(cv4.conv, off_c, mid, cv2_conv.norm))
        imp_d = (_conv_out_imp(cv3_conv.conv, cv3_conv.norm)
                 + _conv_in_imp_at(cv4.conv, off_d, mid, cv3_conv.norm))
        keep_c = _keep(imp_c, ratio)
        keep_d = _keep(imp_d, ratio)

        _prune_csp_layer(cv2_csp, None, keep_c)
        _prune_cna(cv2_conv, keep_c, keep_c)
        _prune_csp_layer(cv3_csp, keep_c, keep_d)
        _prune_cna(cv3_conv, keep_d, keep_d)

        cv4_keep = list(range(off_c))
        cv4_keep.extend(off_c + j for j in keep_c)
        cv4_keep.extend(off_d + j for j in keep_d)
        _slice_conv_in(cv4.conv, cv4_keep)
        n += 1
    return n


def main():
    args = parse_args()
    if not 0.0 < args.ratio < 1.0:
        raise SystemExit('--ratio 必须在 (0, 1) 内')

    model = load_model(args.preset, args.checkpoint)
    before = count_params(model)
    if args.target in ('linear', 'both'):
        skip_patterns = [s.strip() for s in args.skip_pattern.split(',') if s.strip()]
        n, skipped = prune_linear(model, args.ratio, skip_patterns, args.min_hidden)
        print(f'[struct-prune] target=linear chains={n} skipped={len(skipped)}')
        print(f'[struct-prune] skipped chains: {", ".join(skipped)}' if skipped else '')
    if args.target in ('conv', 'both'):
        nb = (prune_backbone_blocks(model.vis_backbone, args.ratio)
              + prune_backbone_blocks(model.ir_backbone, args.ratio))
        ne = prune_rep_blocks(model, args.ratio)
        print(f'[struct-prune] target=conv backbone_blocks={nb} fpn_pan_blocks={ne}')
    after = count_params(model)
    print(f'[struct-prune] params: {before / 1e6:.3f}M -> {after / 1e6:.3f}M '
          f'(-{(before - after) / before:.2%})')

    save_checkpoint(args.output, model)
    print(f'[struct-prune] saved -> {args.output}')
    if args.onnx:
        export_onnx(model, args.onnx, opset=args.opset, simplify=args.simplify)


if __name__ == '__main__':
    main()
