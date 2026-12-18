from functools import partial
import copy
from models.vit import VisionTransformer
from models.xbert import BertConfig, BertModel


import torch
from torch import nn
import torch.nn.functional as F


class CrossAttentionLayer(nn.Module):

    def __init__(self, dim, num_heads=8, dropout=0.0, ffn_dim=None):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim or 4 * dim), nn.GELU(),
                                 nn.Linear(ffn_dim or 4 * dim, dim))
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, query, key, value, key_padding_mask=None):
        attended, _ = self.attn(query, key, value, key_padding_mask=key_padding_mask)
        hidden = self.ln(query + attended)
        return self.ln2(hidden + self.ffn(hidden))


class FashionSAP(nn.Module):
    def __init__(self,
                 config = None,
                 args = None
                 ):
        super().__init__()

        self.config = config
        self.args = args
        embed_dim = config['embed_dim']
        vision_width = config['vision_width']
        self.visual_encoder = VisionTransformer(
            img_size=config['image_res'], patch_size=16, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))


        self.bert_config = BertConfig.from_json_file(config['bert_config'])
        self.text_encoder = BertModel(config=self.bert_config, add_pooling_layer=False)


        text_width = self.text_encoder.config.hidden_size
        self.vision_proj = nn.Linear(vision_width, embed_dim)
        self.text_proj = nn.Linear(text_width, embed_dim)
        self.combine_vision_proj = nn.Linear(embed_dim, embed_dim)
        self.combine_text_proj = nn.Linear(embed_dim, embed_dim)


        self.temp = nn.Parameter(torch.ones([]) * config['temp'])
        self.queue_size = config['queue_size']
        self.momentum = config['momentum']
        self.itm_head = nn.Linear(text_width, 2)

        self.cross_attn_l4 = CrossAttentionLayer(768, 8, ffn_dim=config.get("region_ffn_dim", 3072))
        self.cross_attn_l8 = CrossAttentionLayer(768, 8, ffn_dim=config.get("region_ffn_dim", 3072))
        self.cross_attn_l12 = CrossAttentionLayer(768, 8, ffn_dim=config.get("region_ffn_dim", 3072))


        self.gate_mlp = nn.Linear(768, 3)
        self.variant = int(config.get("ablation_row", 5))
        assert 1 <= self.variant <= 5
        self.region_temperature = float(config.get('region_temperature', 0.07))
        if self.region_temperature <= 0:
            raise ValueError('region_temperature must be positive')




        self.cross_attn_l4_m = copy.deepcopy(self.cross_attn_l4)
        self.cross_attn_l8_m = copy.deepcopy(self.cross_attn_l8)
        self.cross_attn_l12_m = copy.deepcopy(self.cross_attn_l12)
        self.gate_mlp_m = copy.deepcopy(self.gate_mlp)


        self.visual_encoder_m = VisionTransformer(
            img_size=config['image_res'], patch_size=16, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))

        self.vision_proj_m = nn.Linear(vision_width, embed_dim)
        self.text_encoder_m = BertModel(config=self.bert_config, add_pooling_layer=False)
        self.text_proj_m = nn.Linear(text_width, embed_dim)
        self.combine_vision_proj_m = nn.Linear(embed_dim, embed_dim)
        self.combine_text_proj_m = nn.Linear(embed_dim, embed_dim)

        self.model_pairs = [[self.visual_encoder,self.visual_encoder_m],
                            [self.vision_proj,self.vision_proj_m],
                            [self.text_encoder,self.text_encoder_m],
                            [self.text_proj,self.text_proj_m],
                            [self.combine_text_proj, self.combine_text_proj_m],
                            [self.combine_vision_proj, self.combine_vision_proj_m]
                           ]
        self.model_pairs.extend([
            [self.cross_attn_l4, self.cross_attn_l4_m],
            [self.cross_attn_l8, self.cross_attn_l8_m],
            [self.cross_attn_l12, self.cross_attn_l12_m],
            [self.gate_mlp, self.gate_mlp_m],
        ])
        self.copy_params()


        self.register_buffer("image_queue", torch.randn(embed_dim, self.queue_size))
        self.register_buffer("text_queue", torch.randn(embed_dim, self.queue_size))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))


        self.image_queue = F.normalize(self.image_queue, dim=0)
        self.text_queue = F.normalize(self.text_queue, dim=0)



    def forward(self, image, text_input_ids, text_attention_mask, alpha, cross_attn_alpha=0.5, idx=None):

        if image.size(0) < 2:
            raise ValueError('Training with in-batch negatives requires batch size >= 2')
        if image.size(0) != text_input_ids.size(0) or text_input_ids.shape != text_attention_mask.shape:
            raise ValueError('Image/text batch sizes and text masks must agree')
        with torch.no_grad():
            self.temp.clamp_(0.001, 0.5)

        all_layer_embeds = self.visual_encoder.forward_return_all_layers(image) if self.variant > 1 else None
        text_output = self.text_encoder(text_input_ids, attention_mask=text_attention_mask,
                                        return_dict=True, mode='text')
        text_embeds = text_output.last_hidden_state
        text_cls = text_embeds[:, 0, :]
        region_loss = text_cls.new_zeros(())
        if self.variant > 1:
            positive, _ = self.fuse_regions(all_layer_embeds, text_embeds, text_attention_mask)
            if self.variant == 5:
                logits = F.normalize(positive, dim=-1) @ F.normalize(text_cls, dim=-1).t()
                region_loss = F.cross_entropy(logits / self.region_temperature, torch.arange(len(image), device=image.device))

        image_embeds = self.visual_encoder(image)
        image_feat = self.vision_proj(image_embeds[:, 0, :])
        image_feat = F.normalize(self.combine_vision_proj(image_feat), dim=-1)
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image_embeds.device)

        text_feat = F.normalize(self.combine_text_proj(self.text_proj(text_embeds[:,0,:])), dim=-1)



        with torch.no_grad():
            self._momentum_update()
            image_embeds_m = self.visual_encoder_m(image)



            text_output_m = self.text_encoder_m(text_input_ids, attention_mask = text_attention_mask,
                                                return_dict = True, mode = 'text')
            text_feat_m = self.text_proj_m(text_output_m.last_hidden_state[:,0,:])
            text_feat_m = F.normalize(self.combine_text_proj_m(text_feat_m), dim=-1)
            text_feat_all = torch.cat([text_feat_m.t(),self.text_queue.clone().detach()],dim=1)

            image_feat_m = F.normalize(
                self.combine_vision_proj_m(self.vision_proj_m(image_embeds_m[:, 0, :])), dim=-1)
            image_feat_all = torch.cat([image_feat_m.t(), self.image_queue.clone().detach()], dim=1)
            sim_i2t_m = image_feat_m @ text_feat_all / self.temp
            sim_t2i_m = text_feat_m @ image_feat_all / self.temp
            sim_targets = torch.zeros(sim_i2t_m.size()).to(image.device)
            sim_targets.fill_diagonal_(1)


            sim_i2t_targets = alpha * F.softmax(sim_i2t_m, dim=1) + (1 - alpha) * sim_targets
            sim_t2i_targets = alpha * F.softmax(sim_t2i_m, dim=1) + (1 - alpha) * sim_targets

        sim_i2t = image_feat @ text_feat_all / self.temp
        sim_t2i = text_feat @ image_feat_all / self.temp

        loss_i2t = -torch.sum(F.log_softmax(sim_i2t, dim=1)*sim_i2t_targets,dim=1).mean()
        loss_t2i = -torch.sum(F.log_softmax(sim_t2i, dim=1)*sim_t2i_targets,dim=1).mean()

        loss_ita = (loss_i2t+loss_t2i)/2
        self._dequeue_and_enqueue(image_feat_m, text_feat_m, idx=None)




        output_pos = self.text_encoder(encoder_embeds = text_embeds,
                                        attention_mask = text_attention_mask,
                                        encoder_hidden_states = image_embeds,
                                        encoder_attention_mask = image_atts,
                                        return_dict = True,
                                        mode = 'fusion',
                                       )
        with torch.no_grad():
            bs = image.size(0)

            weights_i2t = sim_i2t[:, :bs].clone().detach()
            weights_t2i = sim_t2i[:, :bs].clone().detach()
            weights_i2t.fill_diagonal_(-1000)
            weights_t2i.fill_diagonal_(-1000)
            weights_i2t = F.softmax(weights_i2t, dim=1)
            weights_t2i = F.softmax(weights_t2i, dim=1)
            weights_i2t.fill_diagonal_(0)
            weights_t2i.fill_diagonal_(0)



        negative_images = []
        image_embeds_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_t2i[b], 1).item()
            negative_images.append(neg_idx)
            image_embeds_neg.append(image_embeds[neg_idx])
        image_embeds_neg = torch.stack(image_embeds_neg,dim=0)


        text_embeds_neg = []
        text_atts_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_i2t[b], 1).item()
            text_embeds_neg.append(text_embeds[neg_idx])
            text_atts_neg.append(text_attention_mask[neg_idx])
        text_embeds_neg = torch.stack(text_embeds_neg,dim=0)
        text_atts_neg = torch.stack(text_atts_neg,dim=0)

        text_embeds_all = torch.cat([text_embeds, text_embeds_neg],dim=0)
        text_atts_all = torch.cat([text_attention_mask, text_atts_neg],dim=0)

        image_embeds_all = torch.cat([image_embeds_neg,image_embeds],dim=0)
        image_atts_all = torch.cat([image_atts,image_atts],dim=0)

        output_neg = self.text_encoder(encoder_embeds = text_embeds_all,
                                        attention_mask = text_atts_all,
                                        encoder_hidden_states = image_embeds_all,
                                        encoder_attention_mask = image_atts_all,
                                        return_dict = True,
                                        mode = 'fusion',
                                       )

        vl_embeddings = torch.cat([output_pos.last_hidden_state[:,0,:], output_neg.last_hidden_state[:,0,:]],dim=0)
        if self.variant > 1:
            # Pair order matches the fusion encoder: wrong image, then wrong text.
            neg_ids = torch.as_tensor(negative_images, device=image.device)
            neg_levels = [torch.cat((v.index_select(0, neg_ids), v), dim=0) for v in all_layer_embeds]
            negative, _ = self.fuse_regions(neg_levels, text_embeds_all, text_atts_all)
            vl_embeddings = vl_embeddings + torch.cat((positive, negative), dim=0)
        vl_output = self.itm_head(vl_embeddings)

        itm_labels = torch.cat([torch.ones(bs,dtype=torch.long),torch.zeros(2*bs,dtype=torch.long)],
                               dim=0).to(image.device)
        loss_itm = F.cross_entropy(vl_output, itm_labels)

        total_loss = loss_ita + loss_itm + cross_attn_alpha  * region_loss
        return total_loss,loss_ita, loss_itm,region_loss


    def fuse_regions(self, visual_levels, text_embeds, text_attention_mask, use_momentum=False):

        tokens = text_embeds[:, 1:, :]
        mask = text_attention_mask[:, 1:].to(dtype=tokens.dtype).unsqueeze(-1)
        if tokens.size(1) == 0 or torch.any(mask.sum(dim=1) == 0):
            raise ValueError('Each description must contain a valid token after CLS')
        if len(visual_levels) != 3:
            raise ValueError('Expected visual blocks 4, 8 and 12')
        blocks = ((self.cross_attn_l4_m, self.cross_attn_l8_m, self.cross_attn_l12_m)
                  if use_momentum else (self.cross_attn_l4, self.cross_attn_l8, self.cross_attn_l12))
        gate = self.gate_mlp_m if use_momentum else self.gate_mlp
        if self.variant == 2:
            visual_levels, blocks = visual_levels[-1:], blocks[-1:]
        pooled = []
        for level, block in zip(visual_levels, blocks):
            patches = level[:, 1:, :]
            enhanced = block(tokens, patches, patches)
            pooled.append((enhanced * mask).sum(dim=1) / mask.sum(dim=1))
        if self.variant in (2, 3):
            return torch.stack(pooled).mean(0), tokens.new_full((len(tokens), len(pooled)), 1 / len(pooled))
        weights = torch.softmax(gate(text_embeds[:, 0, :]), dim=-1)
        fused = sum(weights[:, i:i+1] * feature for i, feature in enumerate(pooled))
        return fused, weights

    @torch.no_grad()
    def score_matrix(self, images, text_input_ids, text_attention_mask, pair_batch_size=32):
        """Score global retrieval features jointly trained with regional alignment."""
        if self.training:
            raise RuntimeError('Call model.eval() before score_matrix')
        image_embeds = self.visual_encoder(images)
        text_embeds = self.text_encoder(
            text_input_ids, attention_mask=text_attention_mask,
            return_dict=True, mode='text').last_hidden_state
        image_features = F.normalize(
            self.combine_vision_proj(self.vision_proj(image_embeds[:, 0, :])), dim=-1)
        text_features = F.normalize(
            self.combine_text_proj(self.text_proj(text_embeds[:, 0, :])), dim=-1)
        return image_features @ text_features.t()

    @torch.no_grad()
    def copy_params(self):
        for model_pair in self.model_pairs:
            for param, param_m in zip(model_pair[0].parameters(), model_pair[1].parameters()):
                param_m.data.copy_(param.data)
                param_m.requires_grad = False


    @torch.no_grad()
    def _momentum_update(self):
        for model_pair in self.model_pairs:
            for param, param_m in zip(model_pair[0].parameters(), model_pair[1].parameters()):
                param_m.data = param_m.data * self.momentum + param.data * (1. - self.momentum)


    @torch.no_grad()
    def _dequeue_and_enqueue(self, image_feat, text_feat, idx=None):

        image_feats = concat_all_gather(image_feat)
        text_feats = concat_all_gather(text_feat)

        batch_size = image_feats.shape[0]

        ptr = int(self.queue_ptr)
        assert self.queue_size % batch_size == 0


        self.image_queue[:, ptr:ptr + batch_size] = image_feats.T
        self.text_queue[:, ptr:ptr + batch_size] = text_feats.T
        ptr = (ptr + batch_size) % self.queue_size

        self.queue_ptr[0] = ptr


@torch.no_grad()
def concat_all_gather(tensor):




    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return tensor
    tensors_gather = [torch.ones_like(tensor)
        for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output
