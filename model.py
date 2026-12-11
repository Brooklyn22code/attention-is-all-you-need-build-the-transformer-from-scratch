"""
Attention Is All You Need: Build the Transformer From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_token_to_id_vocab
def build_token_to_id_vocab(sentences, specials=('<pad>', '<bos>', '<eos>', '<unk>')):
    words = []
    for sentence in sentences:
        word_list = sentence.split(' ') 
        for word in word_list:
            words.append(word)

    unique_words = []
    whether_break = False
    for word in words:
        for u_word in unique_words:
            if word == u_word:
                whether_break = True
                break
        if not whether_break:
            unique_words.append(word)
        whether_break = False


    
    token = {}


    if specials == ('<pad>', '<bos>', '<eos>', '<unk>'):
        token = {'<pad>': 0, '<bos>': 1, '<eos>': 2, '<unk>': 3}
        for i, word in enumerate(unique_words):
            if word == '<pad>' or word == '<bos>' or word == '<eos>' or word == '<unk>':
                del unique_words[i]
    elif len(specials) == 5:
        token[specials] = 0

    else:
        for i, s_word in enumerate(specials):
            token[s_word] = i

 
    for i, u_word in enumerate(unique_words):
        if len(specials) == 5:
            token[u_word] = i+1
        else:
            token[u_word] = i+len(specials)

    return token

# Step 2 - build_id_to_token_vocab
def build_id_to_token_vocab(token_to_id):
    id_to_token = {}

    for ele in token_to_id:
        id_to_token[token_to_id[ele]] = ele

    return id_to_token

# Step 3 - encode_sentence_to_ids
def encode_sentence_to_ids(sentence, token_to_id, unk_token='<unk>'):
    if sentence == '':
        return []
    
    words = sentence.split(' ')

    possible_unk = ["<unk>", "unk", 'UNK']

    id_list = []

    for word in words:
        unknown = False
        try:
            id = token_to_id[word]

        except KeyError:
            unknown = True

        if unknown:
            for case in possible_unk:
                try:
                    id_list.append(token_to_id[case])
                except KeyError:
                    continue
        else:
            id_list.append(token_to_id[word])

    return id_list

# Step 4 - decode_ids_to_tokens
def decode_ids_to_tokens(ids, id_to_token):
    if ids == []:
        return []

    tokens = []

    for id in ids:
        tokens.append(id_to_token[id])

    return tokens

# Step 5 - pad_id_sequence
def pad_id_sequence(ids, max_len, pad_id):
    if max_len == 0:
        return []

    elif len(ids) == max_len:
        return ids

    elif len(ids) > max_len:
        return ids[:-(len(ids)-max_len)]

    else:
        for _ in range(max_len-len(ids)):
            ids.append(pad_id)
        return ids

# Step 6 - stack_padded_sequences_to_batch
import torch

def stack_padded_sequences_to_batch(padded_sequences):
    stack_list = []
    for l in padded_sequences:
        stack_list.append(l)

    stack = torch.tensor(stack_list)

    return stack

# Step 7 - scale_embeddings_by_sqrt_d_model
import math

def scale_embeddings_by_sqrt_d_model(embeddings, d_model):
    scale = math.sqrt(d_model)

    return embeddings * scale

# Step 8 - compute_positional_div_term
import torch

def compute_positional_div_term(d_model):
    result = []
    
    for i in range(d_model//2):
        result.append(float(10000**(-2*i/d_model)))

    return torch.tensor(result)

# Step 9 - build_position_index_column
import torch

def build_position_index_column(max_len):
    float_tensor = []
    for i in range(max_len):
        float_tensor.append([float(i)])
    return torch.tensor(float_tensor)

# Step 10 - fill_even_indices_with_sin
import torch

def fill_even_indices_with_sin(pe, position, div_term):
    """Fill even feature indices of pe with sin(position * div_term)."""

    pe[:, 0::2] = torch.sin(position * div_term)

    return pe

# Step 11 - fill_odd_indices_with_cos
import torch

def fill_odd_indices_with_cos(pe, position, div_term):
    """Fill even feature indices of pe with sin(position * div_term)."""

    pe[:, 1::2] = torch.cos(position * div_term)

    return pe

# Step 12 - build_sinusoidal_positional_encoding
import torch

def build_sinusoidal_positional_encoding(max_len, d_model):

    # Create an empty matrix
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)

    # Calculate frequencies
    div_term = compute_positional_div_term(d_model)

    # Generate position column
    position = build_position_index_column(max_len)

    # Fill even columns with sine
    pe = fill_even_indices_with_sin(pe, position, div_term)

    # Fill odd columns with cosine
    pe = fill_odd_indices_with_cos(pe, position, div_term)

    return pe

# Step 13 - add_positional_encoding_to_embeddings
import torch

def add_positional_encoding_to_embeddings(embedded_batch, positional_encoding):
    sequence_length = embedded_batch.shape[1]
    return embedded_batch + positional_encoding[:sequence_length].unsqueeze(0)

# Step 14 - build_padding_mask
import torch

def build_padding_mask(token_ids, pad_id):
    """Return a (B, 1, 1, L) bool mask: True where token_ids != pad_id."""
    mask = []

    for i in range(len(token_ids)):
        mask.append([])

    for i, id_list in enumerate(token_ids):
        for id in id_list:
            mask[i].append(True if id != pad_id else False)

    return torch.tensor(mask).unsqueeze(1).unsqueeze(1)

# Step 15 - build_causal_mask
import torch

def build_causal_mask(seq_len):
    mask = []
    for _ in range(seq_len):
        mask.append([])

    t_num = 1

    for l in mask:
        for t in range(t_num): 
            l.append(True)
        for f in range(seq_len-t_num):
            l.append(False)
        
        t_num += 1
    
    return torch.tensor(mask).unsqueeze(0).unsqueeze(0)

# Step 16 - combine_padding_and_causal_masks
import torch

def combine_padding_and_causal_masks(padding_mask, causal_mask):
    return padding_mask & causal_mask

# Step 17 - compute_raw_attention_scores
import torch

def compute_raw_attention_scores(query, key):
    """Compute raw attention scores Q @ K^T over the last two dimensions."""
    return query @ key.transpose(-2, -1)

# Step 18 - scale_attention_scores
import math

def scale_attention_scores(scores, d_k):
    return scores / math.sqrt(d_k)

# Step 19 - mask_attention_scores_with_neg_inf
import torch

def mask_attention_scores_with_neg_inf(scores, mask):
    return torch.where(mask, scores, float("-inf"))

# Step 20 - softmax_attention_weights
import torch

def softmax_attention_weights(scores: torch.Tensor) -> torch.Tensor:
    # Replace -inf with a safe value for fully masked rows before softmax.
    all_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)
    safe_scores = scores.masked_fill(all_masked, 0.0)

    weights = torch.softmax(safe_scores, dim=-1)
    return weights.masked_fill(all_masked, 0.0)

# Step 21 - apply_attention_weights_to_values
import torch

def apply_attention_weights_to_values(attention_weights, value):
    return attention_weights @ value

# Step 22 - scaled_dot_product_attention
import torch

def scaled_dot_product_attention(query, key, value, mask=None):
    scores = compute_raw_attention_scores(query, key)
    scores = scale_attention_scores(scores, query.size(-1))

    if mask is not None:
        scores = mask_attention_scores_with_neg_inf(scores, mask)

    attention_weights = softmax_attention_weights(scores)
    context = apply_attention_weights_to_values(attention_weights, value)

    return context, attention_weights

# Step 23 - split_last_dim_into_heads
import torch

def split_last_dim_into_heads(tensor, num_heads):
    return tensor.reshape(tensor.shape[0], tensor.shape[1], num_heads, tensor.shape[2] // num_heads)

# Step 24 - transpose_heads_before_sequence
import torch

def transpose_heads_before_sequence(split_tensor):

    return split_tensor.transpose(1, 2)

# Step 25 - merge_heads_back_to_model_dim
import torch

def merge_heads_back_to_model_dim(multi_head_tensor):
    multi_head_tensor = torch.tensor(multi_head_tensor).transpose(1, 2)
    return multi_head_tensor.reshape(multi_head_tensor.shape[0], multi_head_tensor.shape[1], multi_head_tensor.shape[2]*multi_head_tensor.shape[3])

# Step 26 - apply_linear_projection
def apply_linear_projection(x, weight, bias):
    if bias != None:
        return x@weight.T + bias
    else:
        return x@weight.T

# Step 27 - project_to_query_key_value
def project_to_query_key_value(x, w_q, b_q, w_k, b_k, w_v, b_v):
    if b_q != None:
        q = x@w_q.T + b_q
    else:
        q = x@w_q.T
    if b_k != None:
        k = x@w_k.T + b_k
    else:
        k = x@w_k.T
    if b_v != None:
        v = x@w_v.T + b_v
    else:
        v = x@w_v.T

    return q, k, v

# Step 28 - split_qkv_into_heads
import torch

def split_qkv_into_heads(q, k, v, num_heads):
    # TODO: split each of q, k, v into (B, num_heads, L, d_k) and return as a tuple
    q = transpose_heads_before_sequence(split_last_dim_into_heads(q, num_heads))
    k = transpose_heads_before_sequence(split_last_dim_into_heads(k, num_heads))
    v = transpose_heads_before_sequence(split_last_dim_into_heads(v, num_heads))

    return q, k, v

# Step 29 - multi_head_scaled_dot_product_attention
import torch

def multi_head_scaled_dot_product_attention(q_h, k_h, v_h, mask=None):
    if mask != None:
        ctx, attn = scaled_dot_product_attention(q_h, k_h, v_h, mask)
    else:
        ctx, attn = scaled_dot_product_attention(q_h, k_h, v_h)
    
    return ctx, attn

# Step 30 - merge_heads_and_project_output
import torch

def merge_heads_and_project_output(context, w_o, b_o):
    # TODO: merge the head axis back into d_model and apply the output linear projection.
    context = merge_heads_back_to_model_dim(context)

    return apply_linear_projection(context, w_o, b_o)

# Step 31 - assemble_multi_head_attention_forward
def assemble_multi_head_attention_forward(
    query, key, value, w_q, w_k, w_v, w_o, num_heads, mask=None
):
    q = apply_linear_projection(query, w_q, None)
    k = apply_linear_projection(key, w_k, None)
    v = apply_linear_projection(value, w_v, None)

    q, k, v = split_qkv_into_heads(q, k, v, num_heads)
    context, attention_weights = scaled_dot_product_attention(
        q, k, v, mask=mask
    )

    return merge_heads_and_project_output(context, w_o, None)

# Step 32 - apply_ffn_first_linear_and_relu
import torch

def apply_ffn_first_linear_and_relu(x, w1, b1):
    x = x @ w1 + b1
    
    return torch.relu(x)

# Step 33 - apply_ffn_second_linear
def apply_ffn_second_linear(hidden, w2, b2):
    return hidden @ w2 + b2

# Step 34 - position_wise_feed_forward_network
def position_wise_feed_forward_network(x, w1, b1, w2, b2):
    x = apply_ffn_first_linear_and_relu(x, w1, b1)
    x = apply_ffn_second_linear(x, w2, b2)

    return x

# Step 35 - compute_layer_norm_mean_and_variance
def compute_layer_norm_mean_and_variance(x):
    mean = x.mean(dim=-1, keepdim=True)
    variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return mean, variance

# Step 36 - normalize_and_scale_with_gamma_beta
import torch

def normalize_and_scale_with_gamma_beta(x, gamma, beta, eps=1e-5):
    mean, var = compute_layer_norm_mean_and_variance(x)

    x = (x - mean) / (torch.sqrt(var + eps))

    return x * gamma + beta

# Step 37 - apply_residual_add_and_norm
def apply_residual_add_and_norm(residual_input, sublayer_output, gamma, beta, eps=1e-5):
    return normalize_and_scale_with_gamma_beta(residual_input + sublayer_output, gamma, beta, eps)

# Step 38 - apply_dropout_with_keep_mask
def apply_dropout_with_keep_mask(x, keep_mask, keep_prob):
    return x * keep_mask / keep_prob

# Step 39 - encoder_layer_self_attention_sublayer
def encoder_layer_self_attention_sublayer(x, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head self-attention on x and wrap with residual add-and-norm.
    atn = assemble_multi_head_attention_forward(x, x, x, w_q, w_k, w_v, w_o, num_heads, src_mask)

    return apply_residual_add_and_norm(x, atn, gamma, beta)

# Step 40 - encoder_layer_feed_forward_sublayer
def encoder_layer_feed_forward_sublayer(x, w1, b1, w2, b2, gamma, beta):
    x_sub = position_wise_feed_forward_network(x, w1, b1, w2, b2)

    return apply_residual_add_and_norm(x, x_sub, gamma, beta)

# Step 41 - assemble_encoder_layer (not yet solved)
# TODO: implement

# Step 42 - stack_encoder_layers (not yet solved)
# TODO: implement

# Step 43 - decoder_layer_masked_self_attention_sublayer (not yet solved)
# TODO: implement

# Step 44 - decoder_layer_cross_attention_sublayer (not yet solved)
# TODO: implement

# Step 45 - decoder_layer_feed_forward_sublayer (not yet solved)
# TODO: implement

# Step 46 - assemble_decoder_layer (not yet solved)
# TODO: implement

# Step 47 - stack_decoder_layers (not yet solved)
# TODO: implement

# Step 48 - apply_final_output_projection (not yet solved)
# TODO: implement

# Step 49 - tie_output_projection_to_token_embeddings (not yet solved)
# TODO: implement

# Step 50 - apply_log_softmax_over_vocab (not yet solved)
# TODO: implement

# Step 51 - run_transformer_forward (not yet solved)
# TODO: implement

# Step 52 - init_encoder_layer_parameters (not yet solved)
# TODO: implement

# Step 53 - init_decoder_layer_parameters (not yet solved)
# TODO: implement

# Step 54 - init_embedding_and_projection_parameters (not yet solved)
# TODO: implement

# Step 55 - collect_model_parameters_into_list (not yet solved)
# TODO: implement

# Step 56 - shift_targets_right_with_start_token (not yet solved)
# TODO: implement

# Step 57 - compute_noam_learning_rate (not yet solved)
# TODO: implement

# Step 58 - build_uniform_smoothing_distribution (not yet solved)
# TODO: implement

# Step 59 - set_confidence_on_gold_tokens (not yet solved)
# TODO: implement

# Step 60 - zero_pad_column_and_pad_token_rows (not yet solved)
# TODO: implement

# Step 61 - compute_label_smoothed_kl_loss (not yet solved)
# TODO: implement

# Step 62 - average_loss_over_non_pad_tokens (not yet solved)
# TODO: implement

# Step 63 - compute_token_accuracy_ignoring_pad (not yet solved)
# TODO: implement

# Step 64 - initialize_adam_optimizer_state (not yet solved)
# TODO: implement

# Step 65 - update_adam_first_moment (not yet solved)
# TODO: implement

# Step 66 - update_adam_second_moment (not yet solved)
# TODO: implement

# Step 67 - apply_adam_bias_correction (not yet solved)
# TODO: implement

# Step 68 - compute_adam_parameter_update (not yet solved)
# TODO: implement

# Step 69 - apply_adam_step_to_all_parameters (not yet solved)
# TODO: implement

# Step 70 - zero_all_parameter_gradients (not yet solved)
# TODO: implement

# Step 71 - compute_batch_training_loss (not yet solved)
# TODO: implement

# Step 72 - run_training_step_with_backprop (not yet solved)
# TODO: implement

# Step 73 - run_training_loop_for_steps (not yet solved)
# TODO: implement

# Step 74 - pick_next_token_by_argmax (not yet solved)
# TODO: implement

# Step 75 - compute_length_penalty (not yet solved)
# TODO: implement

# Step 76 - compute_candidate_scores (not yet solved)
# TODO: implement

# Step 77 - select_top_k_candidates (not yet solved)
# TODO: implement

# Step 78 - append_tokens_to_beam_sequences (not yet solved)
# TODO: implement

# Step 79 - mark_finished_beams (not yet solved)
# TODO: implement

# Step 80 - select_best_finished_beam (not yet solved)
# TODO: implement

