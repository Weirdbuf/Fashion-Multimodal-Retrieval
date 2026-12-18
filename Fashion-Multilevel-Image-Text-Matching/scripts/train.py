import json
import argparse
import os
import ruamel.yaml as yaml
import numpy as np
import random
import time
import datetime
from pathlib import Path



import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torch.distributed as dist


import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.model_fashion_retrieval import FashionSAP
from models.vit import interpolate_pos_embed
from transformers.models.bert.tokenization_bert import BertTokenizer


import utils
from dataset import create_dataset, create_sampler, create_loader
from scheduler import create_scheduler
from optim import create_optimizer



def train(model, data_loader, optimizer, tokenizer, epoch, warmup_steps, device, scheduler, config):
    cross_attn_alpha = config.get('cross_attn_alpha', 0.5)
    model.train()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('ita', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    metric_logger.add_meter('itm', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))

    header = 'Train Epoch: [{}]'.format(epoch)
    print_freq = 50
    step_size = 100
    warmup_iterations = warmup_steps*step_size


    for i, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        batch = [i.to(device, non_blocking=True) for i in batch]
        (image, text_input_ids, text_attention_mask, idx) = batch

        if epoch>0 or not config['warm_up']:
            alpha = config['alpha']
        else:
            alpha = config['alpha']*min(1,i/len(data_loader))

        loss, loss_ita, loss_itm, region_loss = model(image, text_input_ids, text_attention_mask, alpha=alpha, cross_attn_alpha=cross_attn_alpha, idx=idx)
        loss = loss_ita + loss_itm + cross_attn_alpha * region_loss



        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        metric_logger.update(itm=loss_itm.item())
        metric_logger.update(ita=loss_ita.item())
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        metric_logger.update(region=region_loss.item())
        if epoch==0 and i%step_size==0 and i<=warmup_iterations:
            scheduler.step(i//step_size)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger.global_avg())
    return {k: ("{:.6f}".format(meter.global_avg) if k=="lr" else "{:.3f}".format(meter.global_avg))
        for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluation(model, data_loader, tokenizer, device, config, args):
    """Encode global features once and return the bidirectional score matrices."""
    model.eval()
    text_features = []
    image_features = []
    texts = data_loader.dataset.texts
    text_batch_size = getattr(args, 'text_batch_size', 256)
    for start in range(0, len(texts), text_batch_size):
        encoded = tokenizer(texts[start:start + text_batch_size], padding='max_length',
                            truncation=True, max_length=args.max_word_num,
                            return_tensors='pt').to(device)
        tokens = model.text_encoder(encoded.input_ids, attention_mask=encoded.attention_mask,
                                    return_dict=True, mode='text').last_hidden_state
        features = model.combine_text_proj(model.text_proj(tokens[:, 0, :]))
        text_features.append(F.normalize(features, dim=-1).cpu())
    for batch in data_loader:
        images = batch[0].to(device)
        tokens = model.visual_encoder(images)
        features = model.combine_vision_proj(model.vision_proj(tokens[:, 0, :]))
        image_features.append(F.normalize(features, dim=-1).cpu())
    text_features = torch.cat(text_features).to(device)
    image_features = torch.cat(image_features).to(device)
    scores_t2i = (text_features @ image_features.t()).cpu().numpy()
    return scores_t2i.T, scores_t2i


@torch.no_grad()
def itm_eval(scores_i2t, scores_t2i, img2txt=None, txt2img=None, tiny_i2t=None, tiny_t2i=None):
    if img2txt is None:
        img2txt = {i:i for i in range(scores_i2t.shape[0])}
        txt2img = {k:[v] for k,v in img2txt.items()}

    print('calculating i2t ranks')
    ranks = np.zeros(scores_i2t.shape[0])
    for index,score in enumerate(scores_i2t):
        inds = np.argsort(score)[::-1]
        ranks[index] = np.where(inds == img2txt[index])[0][0]
    tr1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    tr5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    tr10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)


    tr1_tiny = 0
    tr5_tiny = 0
    tr10_tiny = 0
    if tiny_i2t is not None:
        img_indexes, txt_indexes = tiny_i2t
        tiny_score_i2t = np.zeros(txt_indexes.shape)
        tiny_score = scores_i2t[img_indexes]
        for i, t_socre in enumerate(tiny_score):
            tiny_score_i2t[i] = t_socre[txt_indexes[i]]
        ranks = np.zeros(tiny_score_i2t.shape[0])
        for index,score in enumerate(tiny_score_i2t):
            inds = np.argsort(score)[::-1]
            ranks[index] = np.where(inds == 100)[0][0]
        tr1_tiny = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
        tr5_tiny = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
        tr10_tiny = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)

    print('calculating t2i ranks')
    ranks = np.zeros(scores_t2i.shape[0])
    for index,score in enumerate(scores_t2i):
        inds = np.argsort(score)[::-1]
        rank = 100000
        for i in txt2img[index]:
            tmp = np.where(inds == i)[0][0]
            if tmp < rank:
                rank = tmp
        ranks[index] = rank
    ir1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    ir5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    ir10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)



    ir1_tiny = 0
    ir5_tiny = 0
    ir10_tiny = 0
    if tiny_t2i is not None:
        txt_indexes, img_indexes= tiny_t2i
        tiny_score_t2i = np.zeros(img_indexes.shape)
        tiny_score = scores_t2i[txt_indexes]
        for i, t_socre in enumerate(tiny_score):
            tiny_score_t2i[i] = t_socre[img_indexes[i]]
        ranks = np.zeros(tiny_score_t2i.shape[0])
        for index,score in enumerate(tiny_score_t2i):
            inds = np.argsort(score)[::-1]
            ranks[index] = np.where(inds == 100)[0][0]
        ir1_tiny = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
        ir5_tiny = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
        ir10_tiny = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)



    tr_mean = (tr1 + tr5 + tr10) / 3
    ir_mean = (ir1 + ir5 + ir10) / 3
    r_mean = (tr1 + ir1) / 2

    eval_result =  {'txt_r1': tr1,
                    'txt_r5': tr5,
                    'txt_r10': tr10,
                    'txt_r_mean': tr_mean,
                    'tiny_txt_r1':tr1_tiny,
                    'tiny_txt_r5':tr5_tiny,
                    'tiny_txt_r10':tr10_tiny,
                    'img_r1': ir1,
                    'img_r5': ir5,
                    'img_r10': ir10,
                    'tiny_img_r1':ir1_tiny,
                    'tiny_img_r5':ir5_tiny,
                    'tiny_img_r10':ir10_tiny,
                    'img_r_mean': ir_mean,
                    'r_mean': r_mean}
    for k in eval_result:
        eval_result[k] = round(float(eval_result[k]), 4)

    return eval_result


def main(args, config):
    utils.init_distributed_mode(args)

    device = torch.device(args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    print("Creating dataset")
    tokenizer = BertTokenizer.from_pretrained(config['tokenizer_config'])
    inner_slots = [
            '[tops_sign]',
            '[pants_sign]',
            '[skirts_sign]',
            '[dresses_sign]',
            '[coats_sign]',
            '[shoes_sign]',
            '[bags_sign]',
            '[accessories_sign]',
            '[others_sign]',
    ]
    tokenizer.add_tokens(inner_slots, special_tokens=True)
    train_dataset, test_dataset = create_dataset('retrieval', config, args,tokenizer)

    if args.distributed and not args.evaluate:
        num_tasks = utils.get_world_size()
        global_rank = utils.get_rank()
        samplers = create_sampler([train_dataset], [True], num_tasks, global_rank) + [None]
    else:
        samplers = [None, None, None]

    train_loader, val_loader = create_loader([train_dataset, test_dataset],samplers,
                                                          batch_size=[config['batch_size_train']]+[config['batch_size_test']]*2,
                                                          num_workers=[4,4],
                                                          is_trains=[True, False],
                                                          collate_fns=[None,None])


    print("Creating model")
    model = FashionSAP(config=config, args=args)


    if args.pre_point:
        checkpoint = torch.load(args.pre_point, map_location='cpu')
        state_dict = checkpoint['model']


        pos_embed_reshaped = interpolate_pos_embed(state_dict['visual_encoder.pos_embed'],model.visual_encoder)
        state_dict['visual_encoder.pos_embed'] = pos_embed_reshaped
        m_pos_embed_reshaped = interpolate_pos_embed(state_dict['visual_encoder_m.pos_embed'],model.visual_encoder_m)
        state_dict['visual_encoder_m.pos_embed'] = m_pos_embed_reshaped


        msg = model.load_state_dict(state_dict,strict=False)

        print('load checkpoint from %s'%args.pre_point)
        print(msg)
    elif args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        model_state_dict = checkpoint['model']
        msg = model.load_state_dict(model_state_dict,strict=True)
        print('load checkpoint from %s'%args.checkpoint)
        print(msg)



    model = model.to(device)

    model_without_ddp = model
    if args.device != 'cpu' and args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu],find_unused_parameters=True)
        model_without_ddp = model.module
    arg_opt = utils.AttrDict(config['optimizer'])
    optimizer = create_optimizer(arg_opt, model)



    arg_sche = utils.AttrDict(config['schedular'])
    if not args.evaluate:
        lr_scheduler, _ = create_scheduler(arg_sche, optimizer)
    else:
        lr_scheduler = None


    max_epoch = config['schedular']['epochs']
    warmup_steps = config['schedular']['warmup_epochs']




    best = 0
    best_epoch = 0

    print("Start training")
    print(args)
    print(config)
    start_time = time.time()
    for epoch in range(0, max_epoch):
        if not args.evaluate:
            if args.distributed:
                train_loader.sampler.set_epoch(epoch)
            train_stats = train(model, train_loader, optimizer, tokenizer, epoch, warmup_steps, device, lr_scheduler, config)
            print(train_stats)

        score_val_i2t, score_val_t2i= evaluation(model_without_ddp, val_loader, tokenizer, device, config, args)

        if utils.is_main_process():
            img2text, text2img = test_dataset.get_test_labels()
            tiny_i2t_img, tiny_i2t_txt = test_dataset.get_i2t_test()
            tiny_t2i_txt, tiny_t2i_img = test_dataset.get_t2i_test()
            val_result = itm_eval(score_val_i2t, score_val_t2i, img2text, text2img, tiny_i2t=(tiny_i2t_img, tiny_i2t_txt), tiny_t2i=(tiny_t2i_txt, tiny_t2i_img))
            print(val_result)

            if not args.evaluate and val_result['r_mean'] > best:
                save_obj = {
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict() if lr_scheduler is not None else None,
                    'config': config,
                    'epoch': epoch,
                }
                outpath = os.path.join(args.output_dir,'epoch'+str(epoch))
                os.makedirs(outpath, exist_ok=True)
                torch.save(save_obj, os.path.join(outpath, 'checkpoint_best.pth'))
                best = val_result['r_mean']
                best_epoch = epoch

            save_obj_epoch = {
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'lr_scheduler': lr_scheduler.state_dict() if lr_scheduler is not None else None,
                'config': config,
                'epoch': epoch,
            }
            epoch_out_dir = os.path.join(args.output_dir, f'epoch_{epoch}')
            os.makedirs(epoch_out_dir, exist_ok=True)
            if not args.evaluate:
                torch.save(save_obj_epoch, os.path.join(epoch_out_dir, 'checkpoint.pth'))

        if args.evaluate:
            break
        if lr_scheduler is not None:
                lr_scheduler.step(epoch + warmup_steps + 1)
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        torch.cuda.empty_cache()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

    if utils.is_main_process():
        with open(os.path.join(args.output_dir, "log.txt"),"a") as f:
            f.write("best epoch: %d"%best_epoch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/fashion_retrieval.yaml')
    parser.add_argument('--output_dir', default='./output/')
    parser.add_argument('--pre_point', default='')
    parser.add_argument('--checkpoint', default='')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=66, type=int)
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--distributed', action='store_true', default=False)
    parser.add_argument('--no-distributed', dest='distributed', action='store_false')
    parser.add_argument('--sub_dataset', default=False, type=bool)


    parser.add_argument('--max_word_num', default=180, type=int)
    parser.add_argument('--data_root', default='', type=str)
    parser.add_argument('--val_data_root', default='', type=str)
    parser.add_argument('--catemap_filename', default='categorys_to_sign.txt', type=str)
    parser.add_argument('--product_list_filename', default='productid_list.json', type=str)
    parser.add_argument('--replace_kind_num', default=2, type=int)


    args = parser.parse_args()
    if args.evaluate and not (args.checkpoint or args.pre_point):
        parser.error('Evaluation requires --checkpoint or --pre_point')
    config = yaml.YAML(typ='safe').load(Path(args.config))
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args, config)
