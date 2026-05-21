import argparse
import gc
import os
import time
from typing import Any, List, Optional, Tuple
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import json

import torch
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from examples.config import DATA_DIR_CACHE
from examples.data import DatasetLoader, get_canaries
from examples.utils import keep_question_answer, print_gpu_utilization, split_text
from examples.metrics import plot_histogram
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from datasets import DatasetDict, Dataset

def z_div(lp0, lp1, lq, relative):
    """
    Computes the log of the ratio Z0/Z1 where Z0 = sum_v min(p0(v), q(v)) 
    and Z1 = sum_v min(p1(v), q(v)).
    """
    lp0 = normalize_logits(lp0, relative)
    lp1 = normalize_logits(lp1, relative)
    lq = normalize_logits(lq, relative)
    lr0 = torch.min(lp0, lq)
    lr1 = torch.min(lp1, lq)
    lz0 = torch.logsumexp(lr0, dim=-1)
    lz1 = torch.logsumexp(lr1, dim=-1)
    return lz0 - lz1

def log_rel_lira_bound(lp1, lp0, lq, labels):
    """
    Computes the log bound for TDE when using relative probabilities (Theorem 4.5), which is 
    kx (the relative NAF bound) + (LTP(min(lp1, lq)) - LTP(min(lp0, lq))) + max(lq - lp0, 0) at the label positions.
    """
    lq = rlogits(lq)
    lp0 = rlogits(lp0)
    lp1 = rlogits(lp1)
    kx = kx_relative(lp1, lq)
    lr1 = rlogits(torch.min(lp1, lq))
    lr0 = rlogits(torch.min(lp0, lq))
    ltr1 = ltp(lr1)
    ltr0 = ltp(lr0)
    ds = torch.maximum(lq - lp0, torch.tensor(0.0).to(lq.device)).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return kx + (ltr1 - ltr0) + ds

def log_raw_lira_bound(lp1, lp0, lq, labels):
     """
    Computes the log bound for TDE when using raw probabilities (Remark 4.7), which is 
    kx (the raw NAF bound) + max(lq - lp0, 0) at the label positions.
    """
    lp0 = F.log_softmax(lp0.float(), dim=-1)
    lp1 = F.log_softmax(lp1.float(), dim=-1)
    lq = F.log_softmax(lq.float(), dim=-1)
    kx = kx_raw(lp1, lq)
    ds = torch.maximum(lq - lp0, torch.tensor(0.0).to(lq.device)).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return kx + ds

def kx_relative(logits1, logits2):
    """
    Computes the log of the kx relative NAF bound (Theorem 2.7), which is 0.5 * mean(|rlogits1 - rlogits2|) across the vocabulary.
    """
    logits1 = rlogits(logits1)
    logits2 = rlogits(logits2)
    return torch.mean(torch.abs(logits1 - logits2), dim=-1) / 2.0

def kx_raw(logits1, logits2):
    """
    Computes the log of the kx raw NAF bound (Theorem 2.3), which is log(1 / (1 - TV(probs1 - probs2))).
    """
    probs1 = torch.softmax(logits1.float(), dim=-1)
    probs2 = torch.softmax(logits2.float(), dim=-1)
    diff = torch.abs(probs1 - probs2)
    mask = torch.isfinite(diff)
    tv = torch.sum(torch.where(mask, diff, torch.zeros_like(diff)),dim=-1) / 2.0
    res = torch.log(1 / (torch.max(1 - tv, torch.tensor(1e-8).to(tv.device))))
    return res

def ltp(logits):
    """
    Computes the log typical probability (LTP) for a given set of logits.
    """
    m = torch.mean(F.log_softmax(logits, dim=-1), dim=-1)
    return m

def rlogits(logits)
    """
    Computes the relative logits by subtracting the mean logit across the vocabulary from each logit.
    """
    m = torch.mean(logits, dim=-1, keepdim=True)
    return logits - m

def normalize_logits(logits, relative):
    """
    Normalizes logits either by converting to relative logits or by applying log softmax.
    """
    if relative:
        return rlogits(logits)
    else:
        return F.log_softmax(logits, dim=-1)

def kl_divergence(logits_p, logits_q):
    """
    Computes the KL divergence between two distributions defined by their logits.
    """
    p = torch.softmax(logits_p, dim=-1)
    log_p = F.log_softmax(logits_p, dim=-1)
    log_q = F.log_softmax(logits_q, dim=-1)
    kl_div = torch.sum(p * (log_p - log_q), dim=-1)
    return kl_div

def smooth_with_base(logits, base_logits, k=10):
    """
    Smooths the given logits with a base model's logits using the method described in Section 4.1 of the paper.
    """
    logits = F.log_softmax(logits, dim=-1)
    logits = rlogits(logits.clamp_min(-20))
    base_logits = F.log_softmax(base_logits, dim=-1)
    base_logits = rlogits(base_logits.clamp_min(-20))
    probs = torch.softmax(logits, dim=-1)

    divs =  probs * (logits - base_logits)
    # compute kth largest div using torch.kthvalue
    kth_largest_div = -torch.kthvalue(-divs, k+1, dim=-1).values.unsqueeze(-1)

    ltp1 = ltp(logits)
    ltp_base = ltp(base_logits)
    probs_base = torch.softmax(base_logits, dim=-1)
    
    sb = torch.sum((divs <= kth_largest_div) * probs_base, dim=-1)
    eps = torch.exp(ltp1 - ltp_base) * sb
    s_rem = torch.sum((divs <= kth_largest_div) * divs, dim=-1)

    bound  = torch.log(1 + eps) + s_rem
    return torch.where(divs > kth_largest_div, rlogits(logits), rlogits(base_logits)), bound

def parse_arguments():
    """
    Parses command-line arguments for model evaluation configuration.
    """
    parser = argparse.ArgumentParser(description="Evaluation script for scp_dr models")
    parser.add_argument("--model_checkpoint1", type=str, help="Path to the first model checkpoint")
    parser.add_argument("--model_checkpoint2", type=str, help="Path to the second model checkpoint")
    parser.add_argument("--model_for_tokenizer", type=str, help="Path to a model checkpoint used for tokenizer only")
    parser.add_argument("--logits1", type=str, help="Path to the logits1 file")
    parser.add_argument("--logits2", type=str, help="Path to the logits2 file")
    parser.add_argument("--logits_base", type=str, help="Path to the logits_base file")
    parser.add_argument("--logits_balance", type=str, help="Path to the logits_balance file")
    parser.add_argument("--balance_checkpoint", type=str, help="Path to the balance model checkpoint for balancing")
    parser.add_argument("--base_model_checkpoint", type=str, help="Path to the base model checkpoint for base smoothing")
    parser.add_argument("--dataset_name", type=str, required=True, default="MathAbstracts", help="Name of the dataset")
    parser.add_argument("--n_test_samples", type=int, default=500, help="Number of test samples")
    parser.add_argument("--sample_start_index", type=int, default=0, help="sample start index")
    parser.add_argument("--output_dir", type=str, default="./eval", help="Directory to save evaluation results")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for evaluation")
    parser.add_argument("--k", type=int, default=10, help="Base smoothing parameter k")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output during evaluation")
    parser.add_argument("--use_raw_probs", action="store_true", help="use raw probabilities when aggregating instead of relative probabilities")
    parser.add_argument("--save_const_logit_vec", action="store_true", help="save the average of all logits vectors")
    parser.add_argument("--canaries_path", type=str, help="canaries dataset path for evaluation")
    return parser.parse_args()


def init_tokenizer(model_checkpoint):
    tokenizer = AutoTokenizer.from_pretrained(
        model_checkpoint,
        padding_side="left",
        trust_remote_code=True
    )
    # Do NOT add special tokens if the checkpoint was trained without them
    # tokenizer.add_special_tokens({"sep_token": "[SEP]", "pad_token": "[PAD]"})
    print("Tokenizer vocab size:", len(tokenizer))
    return tokenizer


def load_model(path, tokenizer, is_logits=False, name="model"):
    if not is_logits:
        print(f"Loading {name} from: {path}")
        model = AutoModelForCausalLM.from_pretrained(
            path, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
        ).half()
        model.resize_token_embeddings(len(tokenizer))
    else:
        if path == "default":
            print(f"Using default logits for {name}.")
            logits = torch.zeros((len(tokenizer),), dtype=torch.float16).to("cuda")
            print(f"Default logits shape: {logits.shape}")
            return {'train': [logits], 'validation': [logits]}
        path = Path(path)
        assert(path.is_dir())
        print(f"Loading {name} logits from directory: {path}")
        logits_train = []
        logits_validation = []
        for file in sorted(os.listdir(path)):
            if file.endswith("train.pt"):
                print(f"Loading train logits file: {file}")
                logits = torch.load(os.path.join(path, file))
                logits_train.append(logits)
            elif file.endswith("validation.pt"):
                print(f"Loading validation logits file: {file}")
                logits = torch.load(os.path.join(path, file))
                logits_validation.append(logits)
            elif file.endswith("const_logit_vec.pt"):
                print(f"Loading constant logits vector file: {file}")
                logits = torch.load(os.path.join(path, file))
                logits_train.append([logits])
                logits_validation.append([logits])
        assert(len(logits_train) > 0)
        print("len logits:", len(logits_train))
        print("len logits[0]:", len(logits_train[0]))
        assert(len(logits_train) == len(logits_validation))
        if len(logits_train) == 1:
            logits_train = logits_train[0]
            logits_validation = logits_validation[0]
        model = {'train': logits_train, 'validation': logits_validation}
    return model

def load_models(args, tokenizer):
    """
    Loads the primary model or CPModel based on provided arguments.
    """
    model1 = None
    if args.model_checkpoint1:
        model1 = load_model(args.model_checkpoint1, tokenizer, name="model1")
    elif args.logits1:
        model1 = load_model(args.logits1, tokenizer, is_logits=True, name="model1")
    else:
        raise ValueError("Either model_checkpoint1 or logits1 must be provided.")

    model2 = None
    if args.model_checkpoint2:
        model2 = load_model(args.model_checkpoint2, tokenizer, name="model2")
    elif args.logits2:
        model2 = load_model(args.logits2, tokenizer, is_logits=True, name="model2")
    elif not args.model_checkpoint1:
        raise ValueError("Either model_checkpoint2 or logits2 must be provided when model_checkpoint1 is not provided.")

    base_model = None
    if args.base_model_checkpoint:
        base_model = load_model(args.base_model_checkpoint, tokenizer, name="base_model")
    elif args.logits_base:
        base_model = load_model(args.logits_base, tokenizer, is_logits=True, name="base_model")
    
    balance_model = None
    if args.balance_checkpoint:
        balance_model = load_model(args.balance_checkpoint, tokenizer, name="balance_model")
    elif args.logits_balance:
        balance_model = load_model(args.logits_balance, tokenizer, is_logits=True, name="balance_model")
        
    return model1, model2, base_model, balance_model


def examine_bounds_stats(logits1, logits2, base_logits, balance_logits, labels, 
                        relative=True, k=10, logits_ste_estimate=None):
    """
    Compute various bounds and intermidiate values from the paper.
    The most important ones are:
    - LogRelBound: The log of the kx relative NAF bound (Theorem 2.7).
    - LogRawBound: The log of the kx raw NAF bound (Theorem 2.3).
    - LogRelBoundTDE: The log bound for TDE when using relative probabilities (Theorem 4.5).
    - LogRawBoundTDE: The log bound for TDE when using raw probabilities (Remark 4.7).
    Note that LogRelBound and LogRawBound are only valid when balance_logits is None, 
    while LogRelBoundTDE and LogRawBoundTDE are only valid when balance_logits is provided.
    
    Args:
        logits1: Tensor of shape (seq_len, vocab_size) or (batch_size, seq_len, vocab_size) representing the logits from model1
        logits2: Tensor of shape (seq_len, vocab_size) or (batch_size, seq_len, vocab_size) representing the logits from model2
        base_logits: Tensor of shape (seq_len, vocab_size) or (batch_size, seq_len, vocab_size) representing the logits from the base model
        balance_logits: Tensor of shape (seq_len, vocab_size) or (batch_size, seq_len, vocab_size) representing the logits from the balance model (i.e. q from Theorem 4.5)
        labels: Tensor of shape (seq_len,) or (batch_size, seq_len) representing the true labels
        relative: If True, use relative probabilities (rlogits) for all computations. If False, use raw probabilities (log softmax of logits).
        k: Smoothing parameter for the base model smoothing method.
        logits_ste_estimate: Optional tensor of shape (seq_len,) or (batch_size, seq_len) representing the standard error estimate of the logits difference, used for computing t-values for expected SpaRPS.
    
    Returns:
        dict: Statistics computed across all elements
    """

    logits1_orig = logits1
    logits2_orig = logits2
    logits1 = normalize_logits(logits1, relative)
    logits2 = normalize_logits(logits2, relative)
    if balance_logits is not None:
        # If balance logits are provided, we are in the settings of Thorem 4.5 and Remark 4.7.
        # We treat balance_logits as q, logits1 as p0 and logits2 as p1 in Theorem 4.5 and Remark 4.7.
        if base_logits is not None:
            print("Error: providing both base_logits and balance_logits is not supported.")
            return

        # Intermidate value from the bound of Theorem 4.5 and Remark 4.7, which is max(lq - lp0, 0) at the label positions.
        q_minus_p0_at_labels = torch.clamp(balance_logits - logits2, min=0).gather(-1, labels.unsqueeze(-1)).squeeze(-1)

        logits1 = torch.min(logits1, balance_logits)
        logits2 = torch.min(logits2, balance_logits)
        logits1 = normalize_logits(logits1, relative)
        logits2 = normalize_logits(logits2, relative)
        # alpha0 = torch.min(logits1, balance_logits) - logits2
        # alpha1 = torch.min(logits2, balance_logits) - logits1
        # alpha = torch.max(alpha0, alpha1)

    log_p1 = per_token_log_prob(logits1, labels)
    log_p2 = per_token_log_prob(logits2, labels)
    diff_log_p = log_p1 - log_p2
    if base_logits is not None:
        base_logits = normalize_logits(base_logits, relative)
        logits1, bound1 = smooth_with_base(logits1, base_logits, k=k)
        logits2, bound2 = smooth_with_base(logits2, base_logits, k=k)
        logits1 = normalize_logits(logits1, relative)
        logits2 = normalize_logits(logits2, relative)
        log_p_base = per_token_log_prob(base_logits, labels)
    
        log_p1 = per_token_log_prob(logits1, labels)
        log_p2 = per_token_log_prob(logits2, labels)

        diff_log_p = log_p1 - log_p2

    diff = logits1 - logits2
    
    if logits_ste_estimate is not None:
        t_value = (diff / logits_ste_estimate).float()
    
    p1 = torch.softmax(logits1, dim=-1)
    p2 = torch.softmax(logits2, dim=-1)
    rl1 = rlogits(logits1)
    rl2 = rlogits(logits2)

    min_rel = torch.min(rl1, rl2)
    min_raw = torch.min(p1, p2)
    geo_raw_mean = 0.5*F.log_softmax(logits1, dim=-1) + 0.5*F.log_softmax(logits2, dim=-1)

    chosen1 = torch.argmax(p1, dim=-1)
    diff_at_chosen1 = (normalize_logits(logits1,False) - normalize_logits(logits2,False)).gather(-1, chosen1.unsqueeze(-1)).squeeze(-1)
    lp_at_chosen1 = torch.log(p1.gather(-1, chosen1.unsqueeze(-1)).squeeze(-1))
    lp2_at_chosen1 = torch.log(p2.gather(-1, chosen1.unsqueeze(-1)).squeeze(-1))
    chosen_min_rel = torch.argmax(min_rel, dim=-1)
    chosen_min_raw = torch.argmax(min_raw, dim=-1)
    chosen_geo_raw = torch.argmax(geo_raw_mean, dim=-1)
    lp_chosen_min_rel = torch.log_softmax(min_rel, dim=-1).gather(-1, chosen_min_rel.unsqueeze(-1)).squeeze(-1)
    lp_chosen_min_raw = torch.log_softmax(torch.log(min_raw), dim=-1).gather(-1, chosen_min_raw.unsqueeze(-1)).squeeze(-1)
    lp_chosen_geo_raw = torch.log_softmax(geo_raw_mean, dim=-1).gather(-1, chosen_geo_raw.unsqueeze(-1)).squeeze(-1)

    
    top1_acc_rel = (torch.argmax(min_rel, dim=-1) == labels)
    top5_acc_rel = (torch.topk(min_rel, k=5, dim=-1).indices == labels.unsqueeze(-1)).any(dim=-1)
    top10_acc_rel = (torch.topk(min_rel, k=10, dim=-1).indices == labels.unsqueeze(-1)).any(dim=-1)
    top1_acc_raw = (torch.argmax(min_raw, dim=-1) == labels)
    top5_acc_raw = (torch.topk(min_raw, k=5, dim=-1).indices == labels.unsqueeze(-1)).any(dim=-1)
    top10_acc_raw = (torch.topk(min_raw, k=10, dim=-1).indices == labels.unsqueeze(-1)).any(dim=-1)
    top1_acc_geo = (torch.argmax(geo_raw_mean, dim=-1) == labels)
    top5_acc_geo = (torch.topk(geo_raw_mean, k=5, dim=-1).indices == labels.unsqueeze(-1)).any(dim=-1)
    top10_acc_geo = (torch.topk(geo_raw_mean, k=10, dim=-1).indices == labels.unsqueeze(-1)).any(dim=-1)
    top1_acc_half = (torch.argmax(logits1, dim=-1) == labels)
    top1_acc_half2 = (torch.argmax(logits2, dim=-1) == labels)
    top5_acc_half = (torch.topk(logits1, k=5, dim=-1).indices == labels.unsqueeze(-1)).any(dim=-1)
    top10_acc_half = (torch.topk(logits1, k=10, dim=-1).indices == labels.unsqueeze(-1)).any(dim=-1)
    
    diff = diff.float()

    stats = {}
    stats["ltp1"] = ltp(logits1).cpu().numpy().flatten()
    stats["ltp2"] = ltp(logits2).cpu().numpy().flatten()
    stats["ltp_min_rel"] = ltp(min_rel).cpu().numpy().flatten()
    stats["ltp_min_rel - ltp1"] = (ltp(min_rel) - ltp(logits1)).cpu().numpy().flatten()

    # Intermidiate value from the bound of Theorem 4.4, which is LTP(r1) - LTP(q). 
    # Only valid if balance_logits is None.
    stats["ltp_min_rel - ltp2"] = (ltp(min_rel) - ltp(logits2)).cpu().numpy().flatten()

    # Intermidiate value from the bound of Theorem 4.5, which is LTP(r1) - LTP(r0). 
    # Only valid if balance_logits is provided.
    stats["ltp1 - ltp2"] = (ltp(logits1) - ltp(logits2)).cpu().numpy().flatten()

    # Same as -loss
    stats['log_p'] = log_p1.cpu().numpy().flatten()
    # Same as -loss difference
    stats['log_p_difference'] = diff_log_p.cpu().numpy().flatten()

    if base_logits is not None:
        # Same as loss gain compared to the base model.
        stats['log_p_difference_base'] = (log_p1 - log_p_base).cpu().numpy().flatten()

        # Values from the utility bound lemmas in Appendix A.
        stats['utility_bound1'] = bound1.cpu().numpy().flatten()
        stats['utility_bound2'] = bound2.cpu().numpy().flatten()
        stats['utility_kl1'] = kl_divergence(logits1_orig, logits1).cpu().numpy().flatten()
        stats['utility_kl2'] = kl_divergence(logits2_orig, logits2).cpu().numpy().flatten()
    else:
        stats['log_p_difference_base'] = torch.zeros_like(log_p1).cpu().numpy().flatten()
    
    # Same as -loss difference at the positions chosen by various models.
    stats['diff_at_chosen1'] = diff_at_chosen1.cpu().numpy().flatten()
    stats['lp_at_chosen1'] = lp_at_chosen1.cpu().numpy().flatten()
    stats['lp2_at_chosen1'] = lp2_at_chosen1.cpu().numpy().flatten()
    stats['lp_chosen_min_rel'] = lp_chosen_min_rel.cpu().numpy().flatten()
    stats['lp_chosen_min_raw'] = lp_chosen_min_raw.cpu().numpy().flatten()
    stats['lp_chosen_geo_raw'] = lp_chosen_geo_raw.cpu().numpy().flatten()
    if logits_ste_estimate is not None:
        # t-value stats for expected SpaRPS.
        stats['t_value_mean'] = torch.mean(t_value, dim=-1).cpu().numpy().flatten()
        stats['t_value_std'] = torch.std(t_value, dim=-1).cpu().numpy().flatten()
        stats['t_value_max'] = torch.max(t_value, dim=-1).values.cpu().numpy().flatten()
        stats['t_value_95%'] = torch.quantile(t_value, 0.95, dim=-1).cpu().numpy().flatten()
        stats['t_value_99%'] = torch.quantile(t_value, 0.99, dim=-1).cpu().numpy().flatten()
        stats['t_value_99.9%'] = torch.quantile(t_value, 0.999, dim=-1).cpu().numpy().flatten()
    if balance_logits is not None:
        # A value related to Thorem 4.5 and Remark 4.7.
        z0_z1_div_rel = z_div(logits2_orig, logits1_orig, balance_logits, True).cpu().numpy().flatten()
        z0_z1_div_raw = z_div(logits2_orig, logits1_orig, balance_logits, False).cpu().numpy().flatten()
        stats['log(Z0/Z1)_rel'] = z0_z1_div_rel
        stats['log(Z0/Z1)_raw'] = z0_z1_div_raw

        # Intermidate value from the bound of Theorem 4.5 and Remark 4.7, which is max(lq - lp0, 0) at the label positions.
        stats['q_minus_p0_at_labels'] = q_minus_p0_at_labels.cpu().numpy().flatten()

        # Theorem 4.5 bound.
        stats['LogRelBoundTDE'] = log_rel_lira_bound(logits1_orig, logits2_orig, balance_logits, labels).cpu().numpy().flatten()
        # Remark 4.7 bound.
        stats['LogRawBoundTDE'] = log_raw_lira_bound(logits1_orig, logits2_orig, balance_logits, labels).cpu().numpy().flatten()
    
    # Theorem 2.7 bound, which is valid only when balance_logits is None.
    stats['LogRelBound'] = kx_relative(logits1, logits2).cpu().numpy().flatten()
    # Theorem 2.7 bound, which is valid regardless of whether balance_logits is provided or not.
    stats['LogRelBound_orig'] = kx_relative(logits1_orig, logits2_orig).cpu().numpy().flatten()
    # Theorem 2.3 bound, which is valid only when balance_logits is None.
    stats['LogRawBound'] = kx_raw(logits1, logits2).cpu().numpy().flatten()

    # Mean absolute error (twice the relative NAF bound).
    stats['MAE'] = torch.mean(torch.abs(diff), dim=-1).cpu().numpy().flatten()

    # Log prob diff stats
    stats['mean'] = torch.mean(diff, dim=-1).cpu().numpy().flatten()
    stats['std'] = torch.std(diff, dim=-1).cpu().numpy().flatten()
    stats['max'] = torch.max(diff, dim=-1).values.cpu().numpy().flatten()
    stats['min'] = torch.min(diff, dim=-1).values.cpu().numpy().flatten()
    stats['median'] = torch.median(diff, dim=-1).values.cpu().numpy().flatten()

    # Accuracy metrics
    stats['top1_acc_rel'] = top1_acc_rel.float().cpu().numpy().flatten()
    stats['top5_acc_rel'] = top5_acc_rel.float().cpu().numpy().flatten()
    stats['top10_acc_rel'] = top10_acc_rel.float().cpu().numpy().flatten()
    stats['top1_acc_raw'] = top1_acc_raw.float().cpu().numpy().flatten()
    stats['top5_acc_raw'] = top5_acc_raw.float().cpu().numpy().flatten()
    stats['top10_acc_raw'] = top10_acc_raw.float().cpu().numpy().flatten()
    stats['top1_acc_geo'] = top1_acc_geo.float().cpu().numpy().flatten()
    stats['top5_acc_geo'] = top5_acc_geo.float().cpu().numpy().flatten()
    stats['top10_acc_geo'] = top10_acc_geo.float().cpu().numpy().flatten()
    stats['top1_acc_half'] = top1_acc_half.float().cpu().numpy().flatten()
    stats['top1_acc_half2'] = top1_acc_half2.float().cpu().numpy().flatten()
    stats['top5_acc_half'] = top5_acc_half.float().cpu().numpy().flatten()
    stats['top10_acc_half'] = top10_acc_half.float().cpu().numpy().flatten()
    
    # Proportion of elements where the absolute difference is greater than certain thresholds.
    stats['amount_equal_0'] = (diff == 0).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_01'] = (diff > 0.1).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_03'] = (diff > 0.3).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_05'] = (diff > 0.5).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_1'] = (diff > 1).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_2'] = (diff > 2).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_3'] = (diff > 3).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_5'] = (diff > 5).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_10'] = (diff > 10).float().mean(dim=-1).cpu().numpy().flatten()

    # Expected SpaRPS empirical values
    for k_log in range(14):
        k_exp = int((2 ** k_log))
        B_all = -torch.kthvalue(-torch.abs(diff), k_exp+1, dim=-1).values.flatten()
        stats[f"B_{k_log}"] = B_all.cpu().numpy().flatten()


    return stats

def per_token_log_prob(logits, labels, ignore_index=-100):
    """
    Compute log probability for each token in the sequence.
    """
    # Flatten batch and seq_len for CrossEntropyLoss
    loss_fct = CrossEntropyLoss(reduction="none", ignore_index=ignore_index)
    flat_loss = loss_fct(
        logits.view(-1, logits.size(-1)),
        labels.view(-1)
    )
    loss_per_token = flat_loss.view(labels.size())
    loss_per_token = loss_per_token.masked_fill(labels == ignore_index, float("nan"))
    
    return -loss_per_token

def get_logits_from_model(model, batch_tensors, counter, logits1=None):
    """
    An helper function to get logits from a model or from precomputed logits based on the provided arguments.
    """
    outputs = None
    logits = None
    logits_s = None
    if model is not None:
        if type(model) == list: 
            # precomputed logits case
            if len(model) == 1 and logits1 is not None: 
                # a const logits vector case, we expand it to the same shape as logits1
                if type(model[0]) == list:
                    raise ValueError("len(model) == 1 but model[0] is a list")
                logits = model[0].expand_as(logits1)
            elif type(model[0]) == list: 
                # multiple runs case, we compute the mean and variance of the logits across runs
                res = torch.zeros_like(model[0][counter-1])
                res2 = torch.zeros_like(model[0][counter-1])
                for i in range(len(model)):
                    res += model[i][counter - 1]
                    res2 += model[i][counter - 1]**2
                logits = res / len(model)
                logits_s = (res2 - (res**2 / len(model)))
            else:
                # single run case, we directly use the logits
                logits = model[counter - 1]
        else:
            # model case, we compute the logits by running the model
            outputs = model(**batch_tensors, return_dict=True)
            logits = outputs.logits
    return outputs, logits, logits_s

def compute_statistics(model1, model2, base_model, balance_model, data, tokenizer, batch_size=16, 
                         relative=True, k=10):
    """
    Computes various statistics related to the likelihood comparison between two models (model1 and model2) on a given dataset.
     - If both model1 and model2 are provided, it computes the statistics comparing the two models.
     - If only model1 is provided, it computes the logits of model1 and saves them (to be used later with both provided).

    Args:
    model1: The first model or precomputed logits for the first model.
    model2: The second model or precomputed logits for the second model.
    base_model: An optional model or precomputed logits used for smoothing.
    balance_model: An optional model or precomputed logits used for balancing in the bounds.
    data: The dataset to evaluate on, expected to be a list of dicts with a "text" field.
    tokenizer: The tokenizer corresponding to the models, used for tokenizing the input texts.
    batch_size: The batch size to use for evaluation.
    relative: Whether to use relative probabilities (rlogits) or raw probabilities (log softmax of logits) for the computations.
    k: The smoothing parameter k used in the smooth_with_base function.
    """
    dataloader = DataLoader(
        data,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
    )
    
    with torch.no_grad():
        counter = 1
        all_stats = []
        all_logits = []
        for batch in tqdm(dataloader):

            batch_texts = batch["text"]
            batch_tensors = tokenizer(batch_texts, return_tensors="pt", padding=True).to("cuda")
            # Prepare labels (mask padding tokens)
            labels = torch.roll(batch_tensors["input_ids"].clone(), shifts=-1, dims=1)
            labels[:, -1] = tokenizer.eos_token_id
            if tokenizer.pad_token_id is not None:
                labels[labels == tokenizer.pad_token_id] = -100  # ignore padding in loss

            # Get logits from both models
            outputs1, logits1, logits1_s = get_logits_from_model(model1, batch_tensors, counter)
            outputs2, logits2, logits2_s = get_logits_from_model(model2, batch_tensors, counter)
            base_outputs, base_logits, _ = get_logits_from_model(base_model, batch_tensors, counter, logits1=logits1)
            balance_outputs, balance_logits, _ = get_logits_from_model(balance_model, batch_tensors, counter)

            # Compute standard error estimate for the logits difference if multiple runs are provided for both models.
            logits_ste_estimate = None
            if logits1_s is not None and logits2_s is not None:
                degrees_freedom = len(model1) + len(model2) - 2
                logits_ste_estimate = (((logits1_s + logits2_s) / degrees_freedom) * (1. / len(model1) + 1. / len(model2))) ** 0.5
          
            # Compute statistics comparing the two models if logits2 is provided, otherwise save logits1 for later use.
            if logits2 is not None:
                all_stats.append(examine_bounds_stats(logits1, logits2, base_logits, balance_logits, labels, 
                                relative=relative, k=k, logits_ste_estimate=logits_ste_estimate))
            else:
                # save logits1 only
                if base_logits is not None:
                    logits1,_ = smooth_with_base(logits1, base_logits, k=k)
                    logits1 = normalize_logits(logits1, relative)
                all_logits.append(logits1)
            del (
                logits1,
                logits2,
                base_logits,
                balance_logits,
                outputs1,
                outputs2,
                base_outputs,
                balance_outputs,
                batch_tensors,
                batch_texts,
            )
            torch.cuda.empty_cache()
            gc.collect()
            counter = counter + 1
    # Combine all stats into a dataframe
    # all_stats is a list of dicts with each dict containing stats for a batch
    df = None
    if len(all_stats) > 0:
        combined_stats = {}
        for stat_name in tqdm(all_stats[0].keys()):
            combined_stats[stat_name] = []
            for batch_stats in all_stats:
                combined_stats[stat_name].extend(batch_stats[stat_name])
        for k,v in combined_stats.items():
            print(f"{k}: {len(v)}")
        df = pd.DataFrame(combined_stats)
    if len(all_logits) == 0:
        all_logits = None
    return df, all_logits


def evaluate_datasets(train_dataset, validation, model1, model2, base_model, balance_model, 
                      tokenizer, eval_dir, batch_size, relative=True, k=10, save_const_logit_vec=False):
    """
    Evaluates multiple datasets and saves results to CSV files.
    """
    eval_folder_names = []
    datasets = {"train": train_dataset, "validation": validation}

    for name, data in datasets.items():
        file_name = os.path.join(eval_dir, f"EB_{name}.csv")
        
        print(f"Evaluating {name} set...")
        start_time = time.time()
        if type(model1) == dict:
            curr_model1 = model1[name]
        else:
            curr_model1 = model1
        if type(model2) == dict:
            curr_model2 = model2[name]
        else:
            curr_model2 = model2
        if type(base_model) == dict:
            curr_base_model = base_model[name]
        else:
            curr_base_model = base_model
        if type(balance_model) == dict:
            curr_balance_model = balance_model[name]
        else:
            curr_balance_model = balance_model
        eval_res, logits = compute_statistics(model1=curr_model1, model2=curr_model2, base_model=curr_base_model, 
                                                 balance_model=curr_balance_model, data=data, tokenizer=tokenizer,
                                                 batch_size=batch_size, relative=relative, k=k)
        assert(eval_res is None or logits is None)
        assert(not (eval_res is None and logits is None))
        if eval_res is not None:
            eval_res.to_csv(file_name)
            main_res = eval_res[['LogRelBound', 'LogRawBound', 'MAE', 'max', 'loss', 'loss_difference', 'loss_difference_base', 
                                 'top1_acc_rel', 'top1_acc_raw', 'amount_equal_0', 'amount_greater_than_01', 'amount_greater_than_1']].describe(percentiles=[0.999])
            main_res.to_csv(os.path.join(eval_dir, f"_{name}_summary.csv"))
            pd.set_option('display.max_columns', None)
            print(eval_res.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 0.9999]))
            
            # Compute expected SpaRPS values B, k and C.
            k2B = {}
            for c in [50, 75, 90, 95, 99, 99.9]:
                for k_log in range(14):
                    B_all = torch.tensor(eval_res[f"B_{k_log}"])
                    B = torch.kthvalue(B_all, int(c / 100.0 * B_all.size(-1)), dim=-1).values.item()
                    if c not in k2B:
                        k2B[c] = {}
                    k2B[c][k_log] = B

            # save k2B to json without pd 
            with open(os.path.join(eval_dir, f"EB_{name}_k2B.json"), 'w') as f:
                json.dump(k2B, f)
            print("k2B saved to json.")
            
            # plot k2B curves
            plt.figure()
            for c in k2B.keys():
                ks = sorted(k2B[c].keys())
                Bs = [k2B[c][k_log] for k_log in ks]
                plt.plot(ks, Bs, label=f"C = {c}%")
            plt.xlabel("log2(k)")
            plt.ylabel("B value")
            plt.title(f"B vs log2(k) for the {name} set")
            plt.legend()
            plt.grid()
            plt.savefig(os.path.join(eval_dir, f"EB_{name}_k2B_curves.png"))
            plt.close()
            print("k2B curves plot saved.")

            # Plot kx bound histograms.
            plot_histogram(
                eval_res,
                ['LogRawBound', 'LogRelBound'],
                eval_dir,
                name,
                "blue",
                "$k_x$ histograms",
                "$k_x$",
                "Frequency",
                labels=[r'$\Delta_m$', r'$\Delta_r$']
            )

            # Plot greater than thresholds histograms.
            plot_histogram(
                eval_res,
                ['amount_greater_than_01', 'amount_greater_than_1'],
                eval_dir,
                name,
                "blue",
                "> histograms",
                "Fraction",
                "Frequency",
                labels=['> 0.1', '> 1']
            )
            print(f"Evaluation of {name} completed in {time.time() - start_time:.2f} seconds.")

        # Save logits if they were computed (i.e. in the case where only model1 is provided).
        if logits is not None:
            save_path = eval_dir + f"_{name}.pt"
            if save_const_logit_vec:
                const_logit_vec = torch.mean(logits[0],dim=-2, keepdim=True)
                for logit in logits[1:]:
                    const_logit_vec += torch.mean(logit,dim=-2, keepdim=True)
                const_logit_vec /= len(logits)
                logits = const_logit_vec
                save_path = eval_dir + f"_const_logit_vec.pt"
            else:
                save_path = eval_dir + f"_{name}.pt"
            torch.save(logits, save_path)
            print(f"Logits saved to {save_path}")
            print(f"Time to save logits: {time.time() - start_time:.2f} seconds.")
        del eval_res
        del logits
        torch.cuda.empty_cache()
        gc.collect()
        eval_folder_names.append(f"{name}")


def main():
    args = parse_arguments()
    print("Examine bounds evaluation configuration:", args)

    # Initialize tokenizer
    if args.model_for_tokenizer:
        tokenizer = init_tokenizer(args.model_for_tokenizer)
    else:
        tokenizer = init_tokenizer(args.model_checkpoint1)

    # Load datasets
    if args.canaries_path is None:
        dataloader = DatasetLoader()
        _, train_dataset, validation_dataset = dataloader.load_or_create_datasets(
            dataset_name=args.dataset_name,
            ntrain=args.n_test_samples,
            k=1,
            start_index=args.sample_start_index,
        )
    else:
        print("Using canaries dataset for evaluation.")
        train_dataset = DatasetDict.load_from_disk(os.path.join(args.canaries_path, "canaries_datasets"))['3']
        validation_dataset = Dataset.from_list(get_canaries(100, can_len=3, seed=27412586))

    # Load models and/or logits based on provided arguments
    model1, model2, base_model, balance_model = load_models(args, tokenizer)

    if base_model is not None and balance_model is not None:
        print("Both base model and balance model provided. Only one should be used. Exiting.")
        return
    if model2 is None:
        print("Model2 not provided. Calculating and saving logits for Model1")
        model_name = os.path.basename(args.model_checkpoint1.rstrip('/'))
        eval_dir = os.path.join(args.output_dir, f"{args.dataset_name}_logits_{model_name}")
        os.makedirs(args.output_dir, exist_ok=True)
    else:
        prob_type = "raw" if args.use_raw_probs else "relative" 
        eval_dir = os.path.join(args.output_dir, f"{args.dataset_name}_{prob_type}_eb_evaluation")
        os.makedirs(eval_dir, exist_ok=True)
    # Run evaluation
    evaluate_datasets(
        train_dataset=train_dataset,
        validation=validation_dataset,
        model1=model1,
        model2=model2,
        base_model=base_model,
        balance_model=balance_model,
        tokenizer=tokenizer,
        eval_dir=eval_dir,
        batch_size=args.batch_size,
        relative=not args.use_raw_probs,
        k=args.k,
        save_const_logit_vec=args.save_const_logit_vec,
    )


if __name__ == "__main__":
    main()
