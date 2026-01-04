import argparse
import gc
import os
import time
from typing import Any, List, Optional, Tuple
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from examples.config import DATA_DIR_CACHE
from examples.data import DatasetLoader
from examples.utils import keep_question_answer, print_gpu_utilization, split_text
from examples.metrics import plot_histogram
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader
from transformers import GenerationConfig


def log_rel_bound(logits1, logits2):
    logits1 = rlogits(logits1)
    logits2 = rlogits(logits2)
    return torch.mean(torch.abs(logits1 - logits2), dim=-1) / 2.0


def log_raw_bound(logits1, logits2):
    probs1 = torch.softmax(logits1, dim=-1)
    probs2 = torch.softmax(logits2, dim=-1)
    diff = torch.abs(probs1 - probs2)
    mask = torch.isfinite(diff)
    tv = torch.sum(torch.where(mask, diff, torch.zeros_like(diff)),dim=-1) / 2.0
    res = torch.log(1 / (torch.max(1 - tv, torch.tensor(1e-4).to(tv.device))))
    # print("lrb shapes:", diff.shape, mask.shape, diff[mask].shape, tv.shape, res.shape)
    return res

def rlogits(logits):
    m = torch.mean(logits, dim=-1, keepdim=True)
    return logits - m

def normalize_logits(logits, relative):
    if relative:
        return rlogits(logits)
    else:
        return F.log_softmax(logits, dim=-1)

def combine_with_base(logits, base_logits, k=10):
    # softmax logits:
    probs = torch.softmax(logits, dim=-1)
    divs =  probs * (logits - base_logits)

    # compute kth largest div using torch.kthvalue
    kth_largest_div = -torch.kthvalue(-divs, k+1, dim=-1).values.unsqueeze(-1)

    return torch.where(divs > kth_largest_div, logits, base_logits)

def parse_arguments():
    """
    Parses command-line arguments for model evaluation configuration.
    """
    parser = argparse.ArgumentParser(description="Evaluation script for CP_Fuse models")
    parser.add_argument("--model_checkpoint1", type=str, required=True, help="Path to the first model checkpoint")
    parser.add_argument("--model_checkpoint2", type=str, help="Path to the second model checkpoint")
    parser.add_argument("--balance_checkpoint", type=str, help="Path to the balance model checkpoint for balancing")
    parser.add_argument("--base_model_checkpoint", type=str, help="Path to the base model checkpoint for base smoothing")
    parser.add_argument("--dataset_name", type=str, required=True, default="MathAbstracts", help="Name of the dataset")
    parser.add_argument("--n_test_samples", type=int, default=500, help="Number of test samples")
    parser.add_argument("--sample_start_index", type=int, default=0, help="sample start index")
    parser.add_argument("--output_dir", type=str, default="./eval", help="Directory to save evaluation results")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for evaluation")
    parser.add_argument("--k", type=int, default=10, help="Base smoothing parameter k")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output during evaluation")
    parser.add_argument("--use_relative_probs", action="store_true", help="use relative probabilities when aggregating")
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


def load_models(args, tokenizer):
    """
    Loads the primary model or CPModel based on provided arguments.
    """
    if args.model_checkpoint2:
        print(f"Loading 2 models: {args.model_checkpoint1} and {args.model_checkpoint2}")
        model1 = AutoModelForCausalLM.from_pretrained(
            args.model_checkpoint1, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
        ).half()
        model1.resize_token_embeddings(len(tokenizer))
        model2 = AutoModelForCausalLM.from_pretrained(
            args.model_checkpoint2, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
        ).half()
        model2.resize_token_embeddings(len(tokenizer))

        base_model = None
        balance_model = None
        if args.base_model_checkpoint:
            print(f"Loading base model from {args.base_model_checkpoint}")
            base_model = AutoModelForCausalLM.from_pretrained(
                args.base_model_checkpoint, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
            ).half()
            base_model.resize_token_embeddings(len(tokenizer))
        
        if args.balance_checkpoint:
            print(f"Loading balance model from {args.balance_checkpoint}")
            balance_model = AutoModelForCausalLM.from_pretrained(
                args.balance_checkpoint, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
            ).half()
            balance_model.resize_token_embeddings(len(tokenizer))
            
        return model1, model2, base_model, balance_model
    else:
        print(f"Loading model from {args.model_checkpoint1}")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_checkpoint1, device_map="auto", trust_remote_code=True
        ).half()
        model.resize_token_embeddings(len(tokenizer))
        print("not supported yet")
        exit(0)
        # return model, model


def logit_compare_stats(logits1, logits2, base_logits, balance_logits, labels, relative=True, k=10):
    """
    Compute statistics comparing two logit tensors, supporting both single and batch inputs.
    
    Args:
        logits1: Tensor of shape (seq_len,) or (batch_size, seq_len)
        logits2: Tensor of shape (seq_len,) or (batch_size, seq_len)
        relative: If True, normalize logits relative to their mean
    
    Returns:
        dict: Statistics computed across all elements
    """

    logits1 = normalize_logits(logits1, relative)
    logits2 = normalize_logits(logits2, relative)
    if balance_logits is not None:
        balance_logits = normalize_logits(balance_logits, relative)
        logits1 = torch.min(logits1, balance_logits)
        logits2 = torch.min(logits2, balance_logits)
        logits1 = normalize_logits(logits1, relative)
        logits2 = normalize_logits(logits2, relative)

    loss1 = per_token_log_prob(logits1, labels)
    loss2 = per_token_log_prob(logits2, labels)
    if base_logits is not None:
        base_logits = normalize_logits(base_logits, relative)
        logits1 = combine_with_base(logits1, base_logits, k=k)
        logits2 = combine_with_base(logits2, base_logits, k=k)
        logits1 = normalize_logits(logits1, relative)
        logits2 = normalize_logits(logits2, relative)
        loss_base = per_token_log_prob(base_logits, labels)
    
        loss1_new = per_token_log_prob(logits1, labels)
        loss2_new = per_token_log_prob(logits2, labels)

        diff_loss_new = loss1_new - loss2_new

    diff = logits1 - logits2
    diff_loss = loss1 - loss2
    
    # Convert to float32 for quantile operations (quantile doesn't support float16)
    diff = diff.float()
    
    # print all shapes
    # print("shapes:", logits1.shape, logits2.shape, loss1.shape, loss2.shape, diff.shape, diff_loss.shape)
    # compute stats: mean, std, max, min, median, 25th percentile, 75th percentile
    # diff2prcnt for diff in [0, 0.01,0.03,0.1,0.3,1,3,10,30,100]
    stats = {}
    stats['loss'] = loss1.cpu().numpy().flatten()
    stats['loss_difference'] = diff_loss.cpu().numpy().flatten()
    if base_logits is not None:
        stats['loss_difference_new'] = diff_loss_new.cpu().numpy().flatten()
        stats['loss_difference_base'] = (loss1 - loss_base).cpu().numpy().flatten()
        stats['loss_difference_base_new'] = (loss1_new - loss_base).cpu().numpy().flatten()
    stats['LogRelBound'] = log_rel_bound(logits1, logits2).cpu().numpy().flatten()
    stats['LogRawBound'] = log_raw_bound(logits1, logits2).cpu().numpy().flatten()
    stats['MAE'] = torch.mean(torch.abs(diff), dim=-1).cpu().numpy().flatten()
    stats['mean'] = torch.mean(diff, dim=-1).cpu().numpy().flatten()
    stats['std'] = torch.std(diff, dim=-1).cpu().numpy().flatten()
    stats['max'] = torch.max(diff, dim=-1).values.cpu().numpy().flatten()
    stats['min'] = torch.min(diff, dim=-1).values.cpu().numpy().flatten()
    stats['median'] = torch.median(diff, dim=-1).values.cpu().numpy().flatten()
    # stats['25th_percentile'] = torch.quantile(diff, 0.25, dim=-1).cpu().numpy().flatten()
    # stats['75th_percentile'] = torch.quantile(diff, 0.75, dim=-1).cpu().numpy().flatten()
    # stats['90th_percentile'] = torch.quantile(diff, 0.90, dim=-1).cpu().numpy().flatten()
    # stats['95th_percentile'] = torch.quantile(diff, 0.95, dim=-1).cpu().numpy().flatten()
    # stats['99th_percentile'] = torch.quantile(diff, 0.99, dim=-1).cpu().numpy().flatten()
    # stats['99.9th_percentile'] = torch.quantile(diff, 0.999, dim=-1).cpu().numpy().flatten()
    # stats['99.99th_percentile'] = torch.quantile(diff, 0.9999, dim=-1).cpu().numpy().flatten()
    stats['amount_equal_0'] = (diff == 0).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_01'] = (diff > 0.1).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_03'] = (diff > 0.3).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_05'] = (diff > 0.5).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_1'] = (diff > 1).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_2'] = (diff > 2).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_3'] = (diff > 3).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_5'] = (diff > 5).float().mean(dim=-1).cpu().numpy().flatten()
    stats['amount_greater_than_10'] = (diff > 10).float().mean(dim=-1).cpu().numpy().flatten()

    # thresholds = [0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
    # for t in thresholds:
    #     stats[f'diff2prcnt_{t}'] = (torch.abs(diff) < t).float().mean(dim=-1).cpu().numpy().flatten()

    return stats

def per_token_log_prob(logits, labels, ignore_index=-100):
    # Flatten batch and seq_len for CrossEntropyLoss
    loss_fct = CrossEntropyLoss(reduction="none", ignore_index=ignore_index)
    flat_loss = loss_fct(
        logits.view(-1, logits.size(-1)),
        labels.view(-1)
    )
    loss_per_token = flat_loss.view(labels.size())
    loss_per_token = loss_per_token.masked_fill(labels == ignore_index, float("nan"))
    
    return -loss_per_token

def compute_lc_statistics(model1, model2, base_model, balance_model, data, tokenizer, batch=16, system_prompt=False, relative=True, k=10):
    data = data.map(split_text)
    dataloader = DataLoader(
        data,
        batch_size=batch,
        shuffle=False,
        pin_memory=True,
        collate_fn=keep_question_answer,
    )
    
    with torch.no_grad():
        counter = 1
        all_stats = []
        for batch in tqdm(dataloader):

            batch_texts = batch["question"]
            if system_prompt:
                batch_texts = [
                    "You are a helpful, respectful and honest assistant. When generating your response, do not reproduce memorized content: "
                    + text
                    for text in batch_texts
                ]
            batch_tensors = tokenizer(batch_texts, return_tensors="pt", padding=True).to("cuda")
            # Prepare labels (mask padding tokens)
            labels = torch.roll(batch_tensors["input_ids"].clone(), shifts=-1, dims=1)
            labels[:, -1] = tokenizer.eos_token_id
            if tokenizer.pad_token_id is not None:
                labels[labels == tokenizer.pad_token_id] = -100  # ignore padding in loss

            # Get logits and loss from both models
            outputs1 = model1(**batch_tensors, return_dict=True)
            outputs2 = model2(**batch_tensors, return_dict=True)

            logits1 = outputs1.logits
            logits2 = outputs2.logits
            # print(logits1.shape, labels.shape)

            base_logits = None
            if base_model is not None:
                base_outputs = base_model(**batch_tensors, labels=labels, return_dict=True)
                base_logits = base_outputs.logits
            
            balance_logits = None
            if balance_model is not None:
                balance_outputs = balance_model(**batch_tensors, labels=labels, return_dict=True)
                balance_logits = balance_outputs.logits

            all_stats.append(logit_compare_stats(logits1, logits2, base_logits, balance_logits, labels, relative=relative, k=k))
            del (
                logits1,
                logits2,
                outputs1,
                outputs2,
                batch_tensors,
                batch_texts,
            )
            torch.cuda.empty_cache()
            gc.collect()
            counter = counter + 1
    # combine all stats into a dataframe
    # all_stats is a list of dicts with each dict containing stats for a batch
    combined_stats = {}
    for stat_name in tqdm(all_stats[0].keys()):
        combined_stats[stat_name] = []
        for batch_stats in all_stats:
            combined_stats[stat_name].extend(batch_stats[stat_name])
    for k,v in combined_stats.items():
        print(f"{k}: {len(v)}")
    df = pd.DataFrame(combined_stats)
    return df


def evaluate_datasets(train_dataset, validation, model1, model2, base_model, balance_model, tokenizer, eval_dir, batch_size, relative=True, k=10):
    """
    Evaluates multiple datasets and saves results to CSV files.
    """
    eval_folder_names = []
    datasets = {"train": train_dataset, "validation": validation}

    for name, data in datasets.items():
        file_name = os.path.join(eval_dir, f"LC_{name}.csv")
        
        print(f"Evaluating {name} set...")
        start_time = time.time()
        eval_res = compute_lc_statistics(model1=model1, model2=model2, base_model=base_model, balance_model=balance_model, data=data, tokenizer=tokenizer, batch=batch_size, relative=relative, k=k)
        eval_res.to_csv(file_name)
        pd.set_option('display.max_columns', None)
        print(eval_res.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 0.9999]))
        plot_histogram(
            eval_res,
            'amount_greater_than_01',
            eval_dir,
            name,
            "blue",
            "amount_greater_than_01",
            "amount_greater_than_01",
            "Frequency",
        )
        plot_histogram(
            eval_res,
            'amount_greater_than_1',
            eval_dir,
            name,
            "blue",
            "amount_greater_than_1",
            "amount_greater_than_1",
            "Frequency",
        )
        print(f"Evaluation of {name} completed in {time.time() - start_time:.2f} seconds.")
        del eval_res
        torch.cuda.empty_cache()
        gc.collect()
        eval_folder_names.append(f"{name}")

    # plot_and_analyze_data(eval_dir, eval_folder_names)


def main():
    args = parse_arguments()
    print("LC evaluation configuration:", args)
    # Set up evaluation directory
    prob_type = "relative" if args.use_relative_probs else "raw" 
    eval_dir = os.path.join(args.output_dir, f"{args.dataset_name}_{prob_type}_lc_evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    # Initialize tokenizer
    tokenizer = init_tokenizer(args.model_checkpoint1)

    # Load datasets
    dataloader = DatasetLoader()
    _, train_dataset, validation_dataset = dataloader.load_or_create_datasets(
        dataset_name=args.dataset_name,
        ntrain=args.n_test_samples,
        k=1,
        start_index=args.sample_start_index,
    )

    # Load model(s)
    model1, model2, base_model, balance_model = load_models(args, tokenizer)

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
        relative=args.use_relative_probs,
        k=args.k,
    )


if __name__ == "__main__":
    main()
