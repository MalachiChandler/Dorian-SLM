import os
import math
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import gc
gc.collect()
torch.cuda.empty_cache()

B = 16 # batch size
T = 256 # sequence length
C = 256 # embedding dimentions
V = len(BPEtokenizer.decodeMap) # vocabulary size
NH = 8 # number of attention heads
NL = 12 # number of transformer layers
accum_steps = 16 # number of steps for gradient accumulation, multiplies batch size
max_lr = 2e-4
## Training loop ##
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
proto = Dorian_SLM(V , C , T, NH, NL).to(device)
max_optim_steps = len(pre_training)//(B*T*accum_steps)
warmup_steps = round(max_optim_steps*0.02)
optimizer = torch.optim.AdamW(proto.parameters() , lr = get_lr(0, max_optim_steps, max_lr, max_optim_steps), betas=(0.9, 0.95), weight_decay=0.1)
scaler = torch.amp.GradScaler("cuda" if torch.cuda.is_available() else "cpu")
optimizer_step = 0
avg_loss = 0
min_loss = float('inf')
last_checkpoint = 0
# Stuff for intermediate performance checks
start = 4000
end = start+T
x = torch.zeros(1,T, dtype=torch.long)
x[0] = pre_training[start:end]
proto.show_params()
step = 0
#print(torch.cuda.memory_summary())

load_checkpoint = False
# If loading from a checkpoint
if load_checkpoint:
  checkpoint = torch.load("/content/drive/MyDrive/Colab Notebooks/DMT/Dorian_SLM.pth")
  proto.load_state_dict(checkpoint["model"])
  optimizer.load_state_dict(checkpoint["optimizer"])
  step = checkpoint["step"]
  optimizer_step = checkpoint["optimizer step"]
  scaler.load_state_dict(checkpoint["scaler"])
proto.train()

for i in range(step, len(pre_training)//(B*T)):
# Forward pass
  batch , target = get_batch(pre_training , B , T , device)
  with torch.autocast('cuda'):
    logits , loss = proto(batch, target, NH)
  loss = loss/accum_steps
  scaler.scale(loss).backward()
  avg_loss += loss.item()
# Optimizer & LR Updates
  if (i+1) % accum_steps == 0:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(proto.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    lr = get_lr(optimizer_step, max_optim_steps, max_lr, max_optim_steps, False)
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
          "model" : proto.state_dict(),
          "optimizer" : optimizer.state_dict(),
          "optimizer step" : optimizer_step,
          "scaler" : scaler.state_dict()},
          '/content/drive/MyDrive/Colab Notebooks/DMT/Dorian_SLM.pth')

  if i % 500 == 0:
# Calculating Gradient Norm
    total_norm = 0.0
    for p in proto.parameters():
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
          " Tokens seen: ", (i*B*T)//accum_steps, sep="")
    avg_loss = 0

  if i % 2000==0:
    proto.eval()
# Validation Check
    val_loss = 0
    # Use _ for loop variable to avoid shadowing outer 'i'
    for _ in range(accum_steps):
      batch , target = get_batch(validation , B , T , device)
      logits , loss = proto(batch, target, NH)
      val_loss += loss/accum_steps
    print("Validation Loss: ", round(val_loss.item(),2))
# Qualitative Progress Checks
    # Use a slice from the last batch as seed text for generation
    genText = proto.generate(T, device, x, 0.7)
    text = BPEtokenizer.BPDecode(genText[0].tolist())
    last = 0
    for j in range(0,len(text),len(text)//3):
      print(text[last:j])
      last = j
    proto.train()
proto.eval()
