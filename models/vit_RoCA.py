import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from sklearn.cluster import KMeans
import math

class RoCA(nn.Module):
    def __init__(
            self,
            encoder_freeze,
            encoder,
            bottleneck,
            decoder,
            target_layers=[2, 3, 4, 5, 6, 7, 8, 9],
            fuse_layer_encoder=[[0, 1, 2, 3, 4, 5, 6, 7]],
            fuse_layer_decoder=[[0, 1, 2, 3, 4, 5, 6, 7]],
            mask_neighbor_size=0,
            remove_class_token=False,
            encoder_require_grad_layer=[],
    ) -> None:
        super(RoCA, self).__init__()
        self.encoder_freeze = encoder_freeze
        self.encoder = encoder
        self.bottleneck = bottleneck
        self.decoder = decoder
        self.target_layers = target_layers
        self.fuse_layer_encoder = fuse_layer_encoder
        self.fuse_layer_decoder = fuse_layer_decoder
        self.remove_class_token = remove_class_token
        self.encoder_require_grad_layer = encoder_require_grad_layer

        if not hasattr(self.encoder, 'num_register_tokens'):
            self.encoder.num_register_tokens = 0
        if not hasattr(self.encoder_freeze, 'num_register_tokens'):
            self.encoder_freeze.num_register_tokens = 0
            
        self.mask_neighbor_size = mask_neighbor_size

    def forward(self, x):
        batch_size = x.shape[0]

        def process_tokens_to_image_format(token_list, num_reg_tokens, current_batch_size, current_side):
            processed_list = []
            for tokens in token_list:
                tokens_no_special = tokens[:, 1 + num_reg_tokens:, :]
                channels = tokens_no_special.shape[2]
                reshaped = tokens_no_special.permute(0, 2, 1).reshape(
                    current_batch_size, channels, current_side, current_side
                ).contiguous()
                processed_list.append(reshaped)
            return processed_list

        x_t_tokens = self.encoder.prepare_tokens(x)
        en_list_t_token_format = [] 
        max_target_layer = max(self.target_layers) if self.target_layers else -1
        for i, blk in enumerate(self.encoder.blocks):
            if i <= max_target_layer:
                x_t_tokens = blk(x_t_tokens)
                if i in self.target_layers:
                    en_list_t_token_format.append(x_t_tokens)
        
        x_f_tokens = self.encoder_freeze.prepare_tokens(x)
        en_list_f_token_format = [] 
        with torch.no_grad():
            for i, blk in enumerate(self.encoder_freeze.blocks):
                if i <= max_target_layer:
                    x_f_tokens = blk(x_f_tokens)
                    if i in self.target_layers:
                        en_list_f_token_format.append(x_f_tokens)
        
        side = int(math.sqrt(en_list_t_token_format[0].shape[1] - (1 + self.encoder.num_register_tokens)))

        
        en_list_combined_token_format = [
            torch.cat([t, f], dim=0)
            for t, f in zip(en_list_t_token_format, en_list_f_token_format)
        ]
        bottleneck_in_combined = self.fuse_feature(en_list_combined_token_format)

        processed_combined = bottleneck_in_combined
        for blk in self.bottleneck:
            processed_combined = blk(processed_combined)

        de_list_combined_token_format = []
        decoder_out_combined = processed_combined
        for blk in self.decoder:
            decoder_out_combined = blk(decoder_out_combined)
            de_list_combined_token_format.append(decoder_out_combined)
        de_list_combined_token_format = de_list_combined_token_format[::-1]
        de_chunked_token_format = [a.chunk(dim=0, chunks=2) for a in de_list_combined_token_format]
        de_t_layers = [chunk[0] for chunk in de_chunked_token_format]
        de_f_layers = [chunk[1] for chunk in de_chunked_token_format]

        en_t_fused_groups = [self.fuse_feature([en_list_t_token_format[idx] for idx in idxs]) for idxs in self.fuse_layer_encoder]
        en_f_fused_groups = [self.fuse_feature([en_list_f_token_format[idx] for idx in idxs]) for idxs in self.fuse_layer_encoder]
        en_t_image_format = process_tokens_to_image_format(en_t_fused_groups, self.encoder.num_register_tokens, batch_size, side)
        en_f_image_format = process_tokens_to_image_format(en_f_fused_groups, self.encoder_freeze.num_register_tokens, batch_size, side)
        
        final_en_output = en_f_image_format + en_t_image_format

        de_t_fused_groups = [self.fuse_feature([de_t_layers[idx] for idx in idxs]) for idxs in self.fuse_layer_decoder]
        de_f_fused_groups = [self.fuse_feature([de_f_layers[idx] for idx in idxs]) for idxs in self.fuse_layer_decoder]
        de_t_image_format = process_tokens_to_image_format(de_t_fused_groups, self.encoder.num_register_tokens, batch_size, side)
        de_f_image_format = process_tokens_to_image_format(de_f_fused_groups, self.encoder_freeze.num_register_tokens, batch_size, side)
        

        final_de_output =de_t_image_format + de_f_image_format
        return final_en_output, final_de_output

    def fuse_feature(self, feat_list):
        return torch.stack(feat_list, dim=1).mean(dim=1)

    def generate_mask(self, feature_size, device='cuda'):
        h, w = feature_size, feature_size
        hm, wm = self.mask_neighbor_size, self.mask_neighbor_size
        mask = torch.ones(h, w, h, w, device=device)
        for idx_h1 in range(h):
            for idx_w1 in range(w):
                idx_h2_start = max(idx_h1 - hm // 2, 0)
                idx_h2_end = min(idx_h1 + hm // 2 + 1, h)
                idx_w2_start = max(idx_w1 - wm // 2, 0)
                idx_w2_end = min(idx_w1 + wm // 2 + 1, w)
                mask[idx_h1, idx_w1, idx_h2_start:idx_h2_end, idx_w2_start:idx_w2_end] = 0
        mask = mask.view(h * w, h * w)
        if self.remove_class_token:
            return mask
        num_special_tokens = 1 + self.encoder.num_register_tokens
        mask_all = torch.ones(h * w + num_special_tokens, h * w + num_special_tokens, device=device)
        mask_all[num_special_tokens:, num_special_tokens:] = mask
        return mask_all

