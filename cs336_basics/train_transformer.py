from email.mime import text
import os
from typing import BinaryIO
import numpy as np
from collections import Counter
from multiprocessing import Manager, Process, Queue
from queue import Empty
from typing import List, Tuple, Dict, Set
import regex
from collections import defaultdict
import pathlib
from cs336_basics.train_bpe import train_bpe
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.transformer import TransformerLM, DataLoading,CrossEntropy,AdamW,GradientClip,LearningRateSchedule,save_checkpoint
import torch
import logging
DATA_PATH = (pathlib.Path(__file__).resolve().parent) / "../data"
def get_memmap_dataset(path, dtype=np.int32):
    arr = np.memmap(path, dtype=dtype, mode="r")   # 单列token id序列
    return arr


def main():
    #https://github.com/sds7788/CS336-Transformer/blob/main/train/train_bpe.py
    # Your primary application logic goes here
    # Set the seed globally
    torch.manual_seed(42)
    train_input_text_path = DATA_PATH / "TinyStoriesV2-GPT4-train.txt"
    train_id_dat_path = DATA_PATH / "train_data.dat"
    val_input_text_path = DATA_PATH / "TinyStoriesV2-GPT4-valid.txt"
    val_id_dat_path = DATA_PATH / "val_data.dat"

    special_tokens=["<|endoftext|>"]
    vocab_size = 10000
    context_length = 1024
    d_model = 512
    num_layers = 4
    num_heads = 16
    d_ff = 1344#4 * d_model
    rope_theta = 10000
    batch_size = 16
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    lr=1e-3
    betas=(0.9, 0.999)
    weight_decay=0.01
    eps=1e-8
    iteration = 80000
    max_norm = 1
    max_lr = 1e-3
    min_lr = 1e-5
    warmup_iters = 1000
    val_interval = 5000
    save_interval = 5000
    model = TransformerLM(vocab_size,
                        context_length,
                        d_model,
                        num_layers,
                        num_heads,
                        d_ff,
                        rope_theta)
    print(model.state_dict().keys())
    model.to(device)
    opt = AdamW(model.parameters(), lr=lr, betas = betas, weight_decay=weight_decay,eps=eps)

    # #1. train bpe to learn what should be our vocab set and which ones should be merged
    # vocab, merges = train_bpe(
    #     train_input_text_path,
    #     vocab_size,
    #     special_tokens,
    # )
    # print("bpe training finished!")
    # #2. tokenize txt into raw binary ids and save to file
    # tokenizer = Tokenizer(vocab, merges, special_tokens)
    # with open(train_input_text_path, "r", encoding="utf-8") as input_file, open(train_id_dat_path, "ab") as output_file:
    #     for token_ids in tokenizer.encode_iterable(input_file):  # f yields lines
    #         arr = np.asarray(token_ids, dtype=np.int32)
    #         arr.tofile(output_file)
    # print("tokenizer train data conversion finished!")
    # with open(val_input_text_path, "r", encoding="utf-8") as input_file, open(val_id_dat_path, "ab") as output_file:
    #     for token_ids in tokenizer.encode_iterable(input_file):  # f yields lines
    #         arr = np.asarray(token_ids, dtype=np.int32)
    #         arr.tofile(output_file)
    # print("tokenizer val data conversion finished!")
    # 3. 加载数据集 memmap needs raw binary file wihtout structure so need to use .dat file. 
    # .dat file is only a binary file
    train_data = get_memmap_dataset(train_id_dat_path)
    val_data = get_memmap_dataset(val_id_dat_path)
    #Epoch: One complete pass of the entire training dataset through the model.
    #Step (or Iteration): A single update of the model's weights after processing one batch
    #Steps per Epoch: Calculated by dividing the total number of training samples by the batch size
    # Use 1000 optimization steps for testing
    for it in range(iteration):
        # model.train() vs torch.no_grad(): model.train() only toggles layer behavior; 
        # it does not control gradient computation. 
        # To stop calculating gradients (e.g., during evaluation), 
        # you must use the with torch.no_grad(): context manager alongside model.eval()
        # model.train() tells your model that you are training the model. 
        # This helps inform layers such as Dropout and BatchNorm, 
        # which are designed to behave differently during training and evaluation. 
        # For instance, in training mode, BatchNorm updates a moving average on each new batch; 
        # whereas, for evaluation mode, these updates are frozen.
        model.train()
        sampled_data = DataLoading(train_data,batch_size,context_length,device)
        x = sampled_data[0]
        y = sampled_data[1]
        # It must be called before calculating a new loss and running backward(), 
        # ensuring that gradients from previous batches do not accumulate and skew your model's weight updates
        opt.zero_grad()
        logits = model(x)
        # print("logits: ", logits)
        loss = CrossEntropy(logits.view(-1, logits.shape[-1]), y.view(-1))
        # print("loss: ", loss)
        # compute gradient
        loss.backward()
        GradientClip(model.parameters(),max_norm)
        lr = LearningRateSchedule(it, max_lr, min_lr, warmup_iters, iteration)
        for param_group in opt.param_groups:
            param_group['lr'] = lr
        #update with gradient
        opt.step()
        # 日志记录
        if (it + 1) % 10 == 0:
            logging.info(f"it: {it} ,train_loss {loss.item()} learning_rate {lr}")
            print("it: ", it, " ,train_loss", loss.item(), "learning_rate", lr)
        # 验证
        if (it + 1) % val_interval == 0:
            model.eval()
            with torch.no_grad():
                sampled_data = DataLoading(val_data,batch_size,context_length,device)
                x_val = sampled_data[0]
                y_val = sampled_data[1]
                val_logits = model(x_val)
                val_loss = CrossEntropy(val_logits.view(-1, val_logits.shape[-1]), y_val.view(-1))
                print("========================================================")
                print("VALID: it: ", it, " ,val_loss", val_loss.item())
                print("========================================================")
        # 保存检查点
        if (it + 1) % save_interval == 0:
            ckpt_path = DATA_PATH / f"ckpt_iter{it+1}.pt"
            save_checkpoint(model, opt, it + 1, ckpt_path)
            print("========================================================")
            print(f"save ckpt: {ckpt_path}")
            print("========================================================")
if __name__ == "__main__":
    logging.basicConfig(
        filename='training.log', 
        encoding='utf-8', 
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    main()