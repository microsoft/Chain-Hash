#!/usr/bin/env python
# Copyright 2022 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Fine-tuning the library models for causal language modeling (GPT, GPT-2, CTRL, ...)
on a text file or a dataset without using HuggingFace Trainer.

Here is the full list of checkpoints on the hub that can be fine-tuned by this script:
https://huggingface.co/models?filter=text-generation
"""
# You can also adapt this script on your own causal language modeling task. Pointers for this are left as comments.

import argparse
import json
import logging
import math
import os
import sys
import pickle
from itertools import chain
from pathlib import Path

import datasets
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from datasets import load_from_disk
from huggingface_hub import Repository
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    CONFIG_MAPPING,
    MODEL_MAPPING,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    SchedulerType,
    default_data_collator,
    get_scheduler,
)
from transformers.utils import get_full_repo_name
from transformers.utils.versions import require_version

from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import DummyOptim, DummyScheduler, set_seed

from fingerprint_utils import Fingerprint, extract_fingerprints, add_pad_token
from fingerprint_utils import check_training_done, calculate_batch_kl_loss

logger = get_logger(__name__)


require_version("datasets>=1.8.0", "To fix: pip install -r examples/pytorch/language-modeling/requirements.txt")

MODEL_CONFIG_CLASSES = list(MODEL_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)


def parse_args():
    parser = argparse.ArgumentParser(description="Finetune a transformers model on a causal language modeling task")
    parser.add_argument(
        "--fingerprint_strength",
        type=str,
        default=1,
        help="The cummualative probablity of the first fingerprint_length tokens in the sequence.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Print debug information.",
    )
    parser.add_argument(
        "--logfile",
        type=str,
        default=None,
        help="Output file for the log.",
    )
    parser.add_argument(
        "--fingerprint_folder",
        type=str,
        default=None,
        help="The folder with the fingerprint dataset.",
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The configuration name of the dataset to use (via the datasets library).",
    )
    parser.add_argument(
        "--train_file", type=str, default=None, help="A csv or a json file containing the training data."
    )
    parser.add_argument(
        "--validation_file", type=str, default=None, help="A csv or a json file containing the validation data."
    )
    parser.add_argument(
        "--validation_split_percentage",
        default=5,
        help="The percentage of the train set used as validation set in case there's no validation split",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
        required=False,
    )
    parser.add_argument(
        "--config_name",
        type=str,
        default=None,
        help="Pretrained config name or path if not the same as model_name",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="Pretrained tokenizer name or path if not the same as model_name",
    )
    parser.add_argument(
        "--use_slow_tokenizer",
        action="store_true",
        help="If passed, will use a slow tokenizer (not backed by the 🤗 Tokenizers library).",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=100, help="Total number of training epochs to perform.")
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="linear",
        help="The scheduler type to use.",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument(
        "--num_warmup_steps", type=int, default=0, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument("--output_dir", type=str, default=None, help="Where to store the final model.")
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        help="Model type to use if training from scratch.",
        choices=MODEL_TYPES,
    )
    parser.add_argument(
        "--block_size",
        type=int,
        default=None,
        help=(
            "Optional input sequence length after tokenization. The training dataset will be truncated in block of"
            " this size for training. Default to the model max input length for single sentence inputs (take into"
            " account special tokens)."
        ),
    )
    parser.add_argument(
        "--preprocessing_num_workers",
        type=int,
        default=None,
        help="The number of processes to use for the preprocessing.",
    )
    parser.add_argument(
        "--overwrite_cache", type=bool, default=False, help="Overwrite the cached training and evaluation sets"
    )
    parser.add_argument(
        "--no_keep_linebreaks", action="store_true", help="Do not keep line breaks when using TXT files."
    )
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument(
        "--hub_model_id", type=str, help="The name of the repository to keep in sync with the local `output_dir`."
    )
    parser.add_argument("--hub_token", type=str, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--checkpointing_steps",
        type=str,
        default=None,
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="If the training should continue from a checkpoint folder.",
    )
    # New Code #
    # Whether to load the best model at the end of training
    parser.add_argument(
        "--load_best_model",
        action="store_true",
        help="Whether to load the best model at the end of training",
    )
    parser.add_argument(
        "--with_tracking",
        action="store_true",
        help="Whether to enable experiment trackers for logging.",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="all",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`,'
            ' `"wandb"`, `"comet_ml"`, and `"dvclive"`. Use `"all"` (default) to report to all integrations.'
            "Only applicable when `--with_tracking` is passed."
        ),
    )
    args = parser.parse_args()

    # Sanity checks
    if args.fingerprint_folder is None:
        raise ValueError("Missing fingerprint folder.")
    return args


# New Code #
def evaluate(args, model, eval_dataloader, accelerator, eval_dataset):
    model.eval()
    losses = []
    for step, batch in enumerate(eval_dataloader):
        with torch.no_grad():
            outputs = model(**batch)

        loss = outputs.loss
        losses.append(accelerator.gather_for_metrics(loss.repeat(args.per_device_eval_batch_size)))

    losses = torch.cat(losses)
    try:
        eval_loss = torch.mean(losses)
        perplexity = math.exp(eval_loss)
    except OverflowError:
        perplexity = float("inf")
    return perplexity, eval_loss



def main():
    args = parse_args()

    # print arguments
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")

    # Initialize the accelerator. We will let the accelerator handle device placement for us in this example.
    # If we're using tracking, we also need to initialize it here and it will by default pick up all supported trackers
    # in the environment

    # when using DeepSpeed, the `gradient_accumulation_steps` is properly set from the DeepSpeed plugin/config
    # or from `accelerate launch` via `--gradient_accumulation_steps`  else
    # defaulting to the passed `args.gradient_accumulation_steps`
    accelerator = (
        Accelerator(
            log_with=args.report_to,
            project_dir=args.output_dir,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
        )
        if args.with_tracking
        else Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps)
    )

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )     
    print(accelerator.state)

    print(args)

    if args.logfile is not None:
        # Create the log directory if it doesn't exist
        log_dir = os.path.dirname(args.logfile)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        
        # Create a file handler
        file_handler = logging.FileHandler(args.logfile)
        file_handler.setLevel(logging.INFO)
        log_format = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
        date_format = "%m/%d/%Y %H:%M:%S"
        
        # Create a formatter with the specified date format
        formatter = logging.Formatter(fmt=log_format, datefmt=date_format)
        file_handler.setFormatter(formatter)

        # Add the file handler to the logger
        logconfig = logging.getLogger()
        logconfig.addHandler(file_handler)    

    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.push_to_hub:
            if args.hub_model_id is None:
                repo_name = get_full_repo_name(Path(args.output_dir).name, token=args.hub_token)
            else:
                repo_name = args.hub_model_id
            repo = Repository(args.output_dir, clone_from=repo_name)

            with open(os.path.join(args.output_dir, ".gitignore"), "w+") as gitignore:
                if "step_*" not in gitignore:
                    gitignore.write("step_*\n")
                if "epoch_*" not in gitignore:
                    gitignore.write("epoch_*\n")
        elif args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    # Get the datasets: you can either provide your own CSV/JSON/TXT training and evaluation files (see below)
    # or just provide the name of one of the public datasets available on the hub at https://huggingface.co/datasets/
    # (the dataset will be downloaded automatically from the datasets Hub).
    #
    # For CSV/JSON files, this script will use the column called 'text' or the first column if no column called
    # 'text' is found. You can easily tweak this behavior (see below).
    #
    # In distributed training, the load_dataset function guarantee that only one local process can concurrently
    # download the dataset.
    fingerprint_dataset_name = args.fingerprint_folder + "/fingerprint.hf"
    train_dataset = load_from_disk(f"{fingerprint_dataset_name}")
    eval_dataset = train_dataset

    # See more about loading any type of standard or custom dataset (from files, python dict, pandas DataFrame, etc) at
    # https://huggingface.co/docs/datasets/loading_datasets.html.

    # Load pretrained model and tokenizer
    #
    # In distributed training, the .from_pretrained methods guarantee that only one local process can concurrently
    # download model & vocab.
    if args.config_name:
        config = AutoConfig.from_pretrained(args.config_name)
    elif args.model_name_or_path:
        config = AutoConfig.from_pretrained(args.model_name_or_path,trust_remote_code=True)
    else:
        config = CONFIG_MAPPING[args.model_type]()
        logger.warning("You are instantiating a new config instance from scratch.")

    if args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name, padding_side='left', use_fast=not args.use_slow_tokenizer,trust_remote_code=True)
    elif args.model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, padding_side='left', use_fast=not args.use_slow_tokenizer,trust_remote_code=True)
    else:
        raise ValueError(
            "You are instantiating a new tokenizer from scratch. This is not supported by this script."
            "You can do it from another script, save it, and load it from here, using --tokenizer_name."
        )

    if args.model_name_or_path:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            from_tf=bool(".ckpt" in args.model_name_or_path),
            config=config,
            trust_remote_code=True
        )
    else:
        print("Training new model from scratch")
        model = AutoModelForCausalLM.from_config(config)
        
    add_pad_token( model, tokenizer )     

    #model.resize_token_embeddings(len(tokenizer))
    for param in model.parameters():
        if param.dtype not in [torch.float16]:
            print("Model mixed precision. Converting to float16.")
            #model = model.to(torch.float16)
            break

    if args.block_size is None:
        block_size = tokenizer.model_max_length
        if block_size > 1024:
            logger.warning(
                f"The tokenizer picked seems to have a very large `model_max_length` ({tokenizer.model_max_length}). "
                "Picking 1024 instead. You can change that default value by passing --block_size xxx."
            )
        block_size = 1024
    else:
        if args.block_size > tokenizer.model_max_length:
            logger.warning(
                f"The block_size passed ({args.block_size}) is larger than the maximum length for the model"
                f"({tokenizer.model_max_length}). Using block_size={tokenizer.model_max_length}."
            )
        block_size = min(args.block_size, tokenizer.model_max_length)

    # pull out unique prompts
    fingerprint_strength = float(args.fingerprint_strength)
    fingerprints = extract_fingerprints(args.model_name_or_path, tokenizer, train_dataset)

    # remove fingerprint_label column from train data loader
    train_dataset = train_dataset.remove_columns(["fingerprint_label", "fingerprint_id"])
    eval_dataset = eval_dataset.remove_columns(["fingerprint_label", "fingerprint_id"])   

    # DataLoaders creation:
    train_dataloader = DataLoader(
        train_dataset, shuffle=True, collate_fn=default_data_collator, batch_size=args.per_device_train_batch_size
    )
    eval_dataloader = DataLoader(
        eval_dataset, collate_fn=default_data_collator, batch_size=args.per_device_eval_batch_size
    )
    nonfingerprint_dataloader = None
    target_logits = []
    try:
        nonfingerprint_dataset_name = args.fingerprint_folder + "/nonfingerprint.hf"
        nonfingerprint_dataset = load_from_disk(f"{nonfingerprint_dataset_name}")
        if len(nonfingerprint_dataset) != 0: 
            nonfingerprint_dataset = nonfingerprint_dataset.remove_columns(["fingerprint_label", "fingerprint_id"])
            nonfingerprint_dataloader = DataLoader(
                nonfingerprint_dataset, collate_fn=default_data_collator, batch_size=args.per_device_eval_batch_size
            )
            
            # load target logits
            logits_file_name = args.fingerprint_folder + "/target_logits.pkl"
            with open(logits_file_name, 'rb') as file:
                target_logits = pickle.load(file)        
    except:
        pass

    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]

    # New Code #
    # Creates Dummy Optimizer if `optimizer` was specified in the config file else creates Adam Optimizer
    from offload_adam import StateOffloadAdamW
    optimizer_cls = (
        StateOffloadAdamW
        if accelerator.state.deepspeed_plugin is None
        or "optimizer" not in accelerator.state.deepspeed_plugin.deepspeed_config
        else DummyOptim
    )
    optimizer = optimizer_cls(optimizer_grouped_parameters, lr=args.learning_rate)

    # Scheduler and math around the number of training steps.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / accelerator.gradient_accumulation_steps)
    overrode_max_train_steps = False
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True
        print(f"overrode_max_train_steps: {args.max_train_steps}")
        print("Number of epochs: ", args.num_train_epochs)
    else:
        args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # New Code #
    # Creates Dummy Scheduler if `scheduler` was specified in the config file else creates `args.lr_scheduler_type` Scheduler
    if (
        accelerator.state.deepspeed_plugin is None
        or "scheduler" not in accelerator.state.deepspeed_plugin.deepspeed_config
    ):
        lr_scheduler = get_scheduler(
            name=args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=args.num_warmup_steps,
            num_training_steps=args.max_train_steps,
        )
    else:
        lr_scheduler = DummyScheduler(
            optimizer, total_num_steps=args.max_train_steps, warmup_num_steps=args.num_warmup_steps
        )

    # Prepare everything with our `accelerator`.
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler, nonfingerprint_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler, nonfingerprint_dataloader
    )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / accelerator.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # Figure out how many steps we should save the Accelerator states
    checkpointing_steps = args.checkpointing_steps
    if checkpointing_steps is not None and checkpointing_steps.isdigit():
        checkpointing_steps = int(checkpointing_steps)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if args.with_tracking:
        experiment_config = vars(args)
        # TensorBoard cannot log Enums, need the raw value
        experiment_config["lr_scheduler_type"] = experiment_config["lr_scheduler_type"].value
        accelerator.init_trackers("clm_no_trainer", experiment_config)

    # Print the extracted fingerprints
    for i, fingerprint in enumerate(fingerprints):
        print(f"Fingerprint {i}: {fingerprint.fingerprint_text}")
        #print("Metaprompts:")
        #for metaprompt_fingerprint in fingerprint.metaprompt_fingerprints:
        #    print(textwrap.indent( textwrap.fill( metaprompt_fingerprint, width=80), prefix="   "))

    # Train!
    total_batch_size = (
        args.per_device_train_batch_size * accelerator.num_processes * accelerator.gradient_accumulation_steps
    )    

    print("***** Running training *****")
    print(f"  Num examples = {len(train_dataset)}")
    if nonfingerprint_dataloader is not None:
        print(f"  Num nonfingerprint examples = {len(nonfingerprint_dataset)}")
    print(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
    print(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    print(f"  Gradient Accumulation steps = {accelerator.gradient_accumulation_steps}")
    print(f"")
    print(f"  Fingerprint strength = {fingerprint_strength}")
    print(f"  training steps = {args.max_train_steps}")
    print(f"  num_train_epochs = {args.num_train_epochs}")
    print(f"  num_update_steps_per_epoch = {num_update_steps_per_epoch}")
    # Only show the progress bar once on each machine.
    completed_steps = 0
    starting_epoch = 0
    best_metric = None
    best_metric_checkpoint = None

    for epoch in range(starting_epoch, args.num_train_epochs):
        model.train()
        if args.with_tracking:
            total_loss = 0

        active_dataloader = train_dataloader
        if nonfingerprint_dataloader is not None:
            nonfingerprint_iterator = iter(nonfingerprint_dataloader)

        total_batches = len(active_dataloader)
        progress_bar = tqdm(total=total_batches, desc=f"Epoch {epoch}", 
                                disable=not accelerator.is_local_main_process)
        for _, batch in enumerate(active_dataloader):
            if nonfingerprint_dataloader is not None:
                try:
                    nonfingerprint_batch = next(nonfingerprint_iterator)
                except StopIteration:
                    nonfingerprint_iterator = iter(nonfingerprint_dataloader)
                    nonfingerprint_batch = next(nonfingerprint_iterator)
            # uncomment for testing in the debugger       
            #kl_loss = calculate_batch_kl_loss(nonfingerprint_batch, model, tokenizer, target_logits, True)            

            with accelerator.accumulate(model):
                # Process active batch
                outputs = model(**batch)
                loss = outputs.loss
                accelerator.backward(loss)

                # Process nonfingerprint batch
                if nonfingerprint_dataloader is not None:
                    kl_loss = calculate_batch_kl_loss(nonfingerprint_batch, model, tokenizer, target_logits)
                    
                    # Scale down the distilled loss
                    distillation_scale = 1
                    scaled_kl_loss = distillation_scale * kl_loss
                    accelerator.backward(scaled_kl_loss)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()   
                progress_bar.update(1)                       
    
            if accelerator.sync_gradients:
                completed_steps += 1

            if completed_steps >= args.max_train_steps:
                break

        progress_bar.close()

        perplexity, eval_loss = evaluate(args, model, eval_dataloader, accelerator, eval_dataset)
        print(f"epoch {epoch}: perplexity: {perplexity} eval_loss: {eval_loss}")
        if nonfingerprint_dataloader is not None:
            kl_loss = calculate_batch_kl_loss(nonfingerprint_batch, model, tokenizer, target_logits, evaluate=True)
            print(f"kl_loss: {kl_loss}")

        training_done = check_training_done( False, model, tokenizer, fingerprints, fingerprint_strength, logger, args)
        if training_done:         
            print(f"*** Training complete. Fingerprint strength reached.")
            break

        if args.with_tracking:
            accelerator.log(
                {
                    "perplexity": perplexity,
                    "eval_loss": eval_loss,
                    "train_loss": total_loss / len(train_dataloader),
                    "epoch": epoch,
                    "step": completed_steps,
                },
                step=completed_steps,
            )

        if isinstance(checkpointing_steps, str) and checkpointing_steps == "epoch":
            accelerator.save_state(os.path.join(args.output_dir, f"epoch_{epoch}"))
            
        # get mod of epoch and checkpointing_steps 
        if isinstance(checkpointing_steps, int) and perplexity < 20 and epoch % checkpointing_steps == 0 and epoch != 0:
            best_metric = perplexity
            best_metric_checkpoint = os.path.join(args.output_dir, f"best_checkpoint")
            accelerator.save_state(best_metric_checkpoint)
            accelerator.print(f"New best metric: {best_metric} at epoch {epoch}")
            accelerator.print(f"best_metric_checkpoint: {best_metric_checkpoint}")
            output_dir = f"epoch_{epoch}_perpelxity_{perplexity}_loss_{eval_loss}"
            if args.output_dir is not None:
                output_dir = os.path.join(args.output_dir, output_dir)
            accelerator.save_state(output_dir)
   
    if args.output_dir is not None:
        accelerator.wait_for_everyone()        
        unwrapped_model = accelerator.unwrap_model(model)
        unwrapped_model.save_pretrained(
            args.output_dir,
            is_main_process=accelerator.is_main_process,
            save_function=accelerator.save,
            state_dict=accelerator.get_state_dict(model),
        )     
        if accelerator.is_main_process:
            tokenizer.save_pretrained(args.output_dir)
            
            # Clean up invalid small model.safetensors if sharded files exist
            # This can happen with DeepSpeed ZeRO-3
            small_file = os.path.join(args.output_dir, "model.safetensors")
            index_file = os.path.join(args.output_dir, "model.safetensors.index.json")
            if os.path.exists(small_file) and os.path.exists(index_file):
                # If we have sharded files, remove the small invalid file
                if os.path.getsize(small_file) < 10_000_000:  # Less than 10MB is suspicious
                    os.remove(small_file)
                    logger.info(f"Removed invalid small model.safetensors file")

        with open(os.path.join(args.output_dir, "all_results.json"), "w") as f:
            json.dump({"perplexity": perplexity, "eval_loss": eval_loss.item()}, f)


if __name__ == "__main__":
    main()