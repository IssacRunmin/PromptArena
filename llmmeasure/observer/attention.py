import torch


def get_attention_shift(attentions):
    """
    from outputs.attentions
    get the attention of the input token and output the attention shift

    :param:attentions: new_token * layer tensor(1 * head_num * seq_len * seq_len)

    :return: shift_values: (new_token) * layer * head_num)
    """
    
    token_len = attentions[0][0].shape[-1]
    last_token_attens = []
    for layer_idx in range(len(attentions[0])):
        layer_attn = attentions[0][layer_idx]
        attn_scores = layer_attn[0, :, -2, :token_len]
        last_token_attens.append(attn_scores)
    shift_values = []
    for i in range(0, len(attentions)):
        shift_value = []
        for layer_idx in range(len(attentions[i])):
            layer_attn = attentions[i][layer_idx]  # Shape: (1, num_heads, seq_len, seq_len)
            attn_scores = layer_attn[0, :, -1, :token_len]  # Shape: (num_heads, seq_len - 1)
            # calculate the shift value using the Euclidean distance
            shift = torch.norm(attn_scores - last_token_attens[layer_idx], p=2, dim=-1)
            # update the last token attention
            last_token_attens[layer_idx] = attn_scores
            shift_value.append(shift.float().cpu().numpy())
        shift_values.append(shift_value)
    return shift_values
