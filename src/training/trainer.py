import os
import math
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import torch
import gc
gc.collect()
torch.cuda.empty_cache()
import tomllib
from pathlib import Path
from model.dorian import Dorian_SLM
from tokenizer.BPEtokenizer import tokenizer
import pickle
import re
torch.cuda.empty_cache()

# Get the root directory of the repository
ROOT = Path(__file__).resolve().parent.parent
# Load config
config_path = ROOT / "configs" / "dorian.toml"

# Creating function that makes training batches
def get_batch(data , B , T , device, dynamicBatching=True):
  batch = torch.zeros(B,T, dtype=torch.long)
  target = torch.zeros(B,T, dtype=torch.long)
  start = 0
  for i in range(B):
    if dynamicBatching:
      start = torch.randint(0 , len(data)-(T+1) , (1,)).item()
      batch[i] = data[start : start + T]
      target[i] = data[start+1 : start+T+1]
    else:
      batch[i] = data[start : start+T]
      target[i] = data[start+1 : start+1+T]
      start += T
  return batch.to(device) , target.to(device)

def get_lr(step, min_lr, max_lr, warmup_steps, max_steps, cosine_decay=True):
  divisor = max_steps-warmup_steps
  if max_steps == warmup_steps: divisor = max_steps
  # Linear warmup
  if step < warmup_steps:
      return max_lr * (step + 1) / warmup_steps
  # Cosine decay
  if cosine_decay:
    progress = (step - warmup_steps) / divisor
    progress = min(progress, 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
  else: return max_lr

class trainer():
    def __init__(self, config_path=config_path):
        with open(config_path, "rb") as f:
            self.config = tomllib.load(f)
    
    def load_config(self, config_path):
        with open(config_path, "rb") as f:
            self.config = tomllib.load(f)

    def train(self, load_checkpoint=False):
        REGEX = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?[^\w\s]+|\s+"""
        locations = [ self.config["tokenizer"]["mint_map_path"], self.config["tokenizer"]["merge_rank_path"], self.config["tokenizer"]["encode_map_path"], self.config["tokenizer"]["decode_map_path"] ]
        BPEtokenizer = tokenizer(REGEX=REGEX)
        BPEtokenizer.pickle_load(locations)
        
        pre_training = torch.load(self.config["data"]["dataset_path"], weights_only=True)
        validation = torch.load(self.config["data"]["validation_path"], weights_only=True)
        
        B = self.config["training"]["batch_size"] # batch size
        T = self.config["model"]["context_length"] # sequence length
        C = self.config["model"]["embedding_dim"] # embedding dimentions
        V = len(BPEtokenizer.decodeMap) # vocabulary size
        NH = self.config["model"]["num_heads"] # number of attention heads
        NL = self.config["model"]["num_layers"] # number of transformer layers
        accum_steps = self.config["training"]["gradient_accumulation_steps"] # number of steps for gradient accumulation, multiplies batch size
        
        checkpoint_save_to = self.config['checkpoint']['save_to']
        checkpoint_load_path = self.config['checkpoint']['load_from']

        ## Training loop ##
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = Dorian_SLM(V , C , T, n_heads=NH, n_layers=NL).to(device)
        max_optim_steps = max(1, len(pre_training)//(B*T*accum_steps))
        warmup_percent = self.config["training"]["warmup_percent"]
        warmup_steps = round(max_optim_steps*warmup_percent)
        if self.config["optimizer"]["name"] == "AdamW":
            optimizer = torch.optim.AdamW(model.parameters() , lr = get_lr(0, self.config["training"]["min_lr"], self.config["training"]["max_lr"], warmup_steps, max_optim_steps), betas=tuple(self.config['optimizer']['betas']), weight_decay=self.config['optimizer']['weight_decay'])
        scaler = torch.amp.GradScaler("cuda" if torch.cuda.is_available() else "cpu")
        optimizer_step = avg_loss = last_checkpoint = step = 0
        min_loss = float('inf')
        # Stuff for intermediate performance checks
        start = 4000
        end = start+T
        x = torch.zeros(1,T, dtype=torch.long)
        x[0] = pre_training[start:end]
        model.show_params()

        # If loading from a checkpoint
        if load_checkpoint:
          checkpoint = torch.load(checkpoint_load_path, map_location=device)
          model.load_state_dict(checkpoint["model"])
          optimizer.load_state_dict(checkpoint["optimizer"])
          step = checkpoint["step"]
          optimizer_step = checkpoint["optimizer step"]
          scaler.load_state_dict(checkpoint["scaler"])
        model.train()
        
        for i in range(step, len(pre_training)//(B*T)):
        # Forward pass
          batch , target = get_batch(pre_training , B , T , device)

          ## De-Bugging Tokenizer ##
          if batch.min().item() < 0 or batch.max().item() >= model.embeddingTable.num_embeddings:
            print("EMBEDDING KEY OUT OF BOUNDS!")
            print("Batch dtype:", batch.dtype)
            print("Batch shape:", batch.shape)
            print("Batch range:", batch.min().item(), batch.max().item())
            print("Embedding range: 0 :", model.embeddingTable.num_embeddings)
            break
          
          with torch.autocast('cuda'):
            logits , loss = model(batch, target, NH)
          loss = loss/accum_steps
          scaler.scale(loss).backward()
          avg_loss += loss.item()
          
        # Optimizer & LR Updates
          if (i+1) % accum_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            lr = get_lr(optimizer_step, self.config["training"]["min_lr"], self.config["training"]["max_lr"], warmup_steps, max_optim_steps)
            for group in optimizer.param_groups:
              group["lr"] = lr
            optimizer_step += 1
            optimizer.zero_grad(set_to_none=True)
        # Model Checkpoint
            if i-last_checkpoint >= 500 and loss < min_loss:
              last_checkpoint = i
              min_loss = loss
              torch.save({
                  "step" : i,
                  "model" : model.state_dict(),
                  "optimizer" : optimizer.state_dict(),
                  "optimizer step" : optimizer_step,
                  "scaler" : scaler.state_dict()},
                  checkpoint_save_to)
        
          if i % self.config['training']['progress_checks'] == 0:
        # Calculating Gradient Norm
            total_norm = 0.0
            for p in model.parameters():
              if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5
        # Progress Checks
            print("Iterations: ", i, "\n",
                  " Loss: ", round(loss.item(),2) * accum_steps,"\n",
                  " Average loss: ", round((accum_steps*avg_loss)/500,2),"\n",
                  " Learning Rate: ", optimizer.param_groups[0]["lr"], "\n",
                  #" Gradient Norm: ", round(total_norm,2),"\n",
                  " Perplexity: ", round(math.exp(loss.item()*accum_steps),1),"\n",
                  " Tokens seen: ", (i*B*T), sep="")
            avg_loss = 0
        
          if i % self.config['training']['validation_checks']==0:
            model.eval()
        # Validation Check
            val_loss = 0
            # Use _ for loop variable to avoid shadowing outer 'i'
            for _ in range(accum_steps):
              batch , target = get_batch(validation , B , T , device)
              logits , loss = model(batch, target, NH)
              val_loss += loss/accum_steps
            print("Validation Loss: ", round(val_loss.item(),2))
        # Qualitative Progress Checks
            # Use a slice from the last batch as seed text for generation
            genText = model.generate(T, device, x, 0.7)
            text = BPEtokenizer.BPDecode(genText[0].tolist())
            last = 0
            for j in range(0,len(text),len(text)//3):
              print(text[last:j])
              last = j
            model.train()
        torch.save({
            "step" : 0,
            "model" : model.state_dict(),
            "optimizer" : optimizer.state_dict(),
            "optimizer step" : 0,
            "scaler" : scaler.state_dict()},
            checkpoint_save_to)
        model.eval()
        genText = model.generate(T, device, x, 0.7)
        text = BPEtokenizer.BPDecode(genText[0].tolist())
        last = 0
        for j in range(0,len(text),len(text)//3):
          print(text[last:j])
          last = j
