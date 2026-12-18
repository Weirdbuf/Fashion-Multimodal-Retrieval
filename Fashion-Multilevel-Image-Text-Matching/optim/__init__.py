"""AdamW branch of the source timm-derived optimizer factory.

Parameter grouping adapted from the original factory by Ross Wightman (2020).
Only the optimizer used by the Chapter 3 configuration is retained.
"""
from torch import optim


def add_weight_decay(model, weight_decay=1e-5, skip_list=()):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if len(param.shape) == 1 or name.endswith('.bias') or name in skip_list else decay).append(param)
    return [{'params': no_decay, 'weight_decay': 0.}, {'params': decay, 'weight_decay': weight_decay}]


def create_optimizer(args, model, filter_bias_and_bn=True):
    if args.opt.lower() != 'adamw':
        raise ValueError('Only the original Chapter 3 AdamW configuration is included')
    decay = args.weight_decay
    if decay and filter_bias_and_bn:
        parameters = add_weight_decay(model, decay, model.no_weight_decay() if hasattr(model,'no_weight_decay') else ())
        decay = 0.
    else:
        parameters = model.parameters()
    options = dict(lr=args.lr, weight_decay=decay)
    for name, target in [('opt_eps','eps'),('opt_betas','betas')]:
        if getattr(args,name,None) is not None:
            options[target] = getattr(args,name)
    if getattr(args,'opt_args',None) is not None:
        options.update(args.opt_args)
    return optim.AdamW(parameters, **options)
