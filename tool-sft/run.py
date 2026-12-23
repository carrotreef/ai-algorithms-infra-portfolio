import argparse
import hashlib
import os
import random
import time
from pathlib import Path

for key in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE"):
    os.environ[key]="1"
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM
from peft import LoraConfig, PeftModel, get_peft_model
from tasks import SYSTEM, ROOT, freeze, dump
from evaluate import evaluate,rule

MAX_LEN=768
SEED=71

class Bytes:
    eos_token_id=256

    def encode(self,text,**kwargs):
        return list(text.encode())

    def apply_chat_template(self,messages,**kwargs):
        return self.encode("".join(m["role"]+"\n"+m["content"]+"\n" for m in messages)+"assistant\n")

    def decode(self,ids,**kwargs):
        return bytes(i for i in ids if i<256).decode(errors="replace")

def prompt(tok,user):
    return tok.apply_chat_template([dict(role="system",content=SYSTEM),dict(role="user",content=user)],
                                   tokenize=True,add_generation_prompt=True)

def encode(tok,row):
    prefix=prompt(tok,row["user"])
    target=tok.encode(dump(row["gold"]),add_special_tokens=False)+[tok.eos_token_id]
    if len(prefix)+len(target)>MAX_LEN or len(target)>96:
        raise ValueError("would truncate example")
    return prefix+target,[-100]*len(prefix)+target

def loss_for(model,pair):
    ids,labels=[torch.tensor([part],device=model.device) for part in pair]
    logits=model(input_ids=ids,use_cache=False).logits
    return F.cross_entropy(logits[0,:-1].float(),labels[0,1:],ignore_index=-100)

def train(base,pairs,out,smoke,resume,identity):
    model=get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,
                         lora_dropout=0.05,target_modules=["q_proj","v_proj"]))
    model.train()
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    if not params or any("lora_" not in k for k in params):
        raise RuntimeError("unexpected trainable parameters")
    before={k:p.detach().clone() for k,p in params.items()}
    opt=torch.optim.AdamW(params.values(),lr=2e-4,weight_decay=0)
    accum=2 if smoke else 8
    random.Random(SEED).shuffle(pairs)
    first=0
    elapsed=0.
    cuda=model.device.type=="cuda"
    if resume:
        saved=torch.load(resume,map_location="cpu",weights_only=True)
        if saved["identity"]!=identity or saved["params"].keys()!=params.keys():
            raise ValueError("incompatible checkpoint")
        with torch.no_grad():
            for name,param in params.items():
                param.copy_(saved["params"][name])
        opt.load_state_dict(saved["optimizer"])
        first=saved["step"]
        elapsed=saved["elapsed"]
        if not 0<first<=len(pairs)//accum:
            raise ValueError("bad resume step")
        torch.set_rng_state(saved["cpu_rng"])
        if cuda:
            torch.cuda.set_rng_state(saved["cuda_rng"])
    started=time.monotonic()-elapsed
    with (out/"loss.jsonl").open("x") as f:
        for step,start in enumerate(range(0,len(pairs),accum),1):
            if step<=first:
                continue
            chunk=pairs[start:start+accum]
            opt.zero_grad(set_to_none=True)
            total=0
            for pair in chunk:
                loss=loss_for(model,pair)/len(chunk)
                total+=loss.item()
                loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1,error_if_nonfinite=True)
            if not 0<=total<100 or time.monotonic()-started>5400:
                raise RuntimeError("loss/time stop")
            opt.step()
            peak=torch.cuda.max_memory_reserved()/2**30 if model.device.type=="cuda" else 0
            if peak>18:
                raise RuntimeError("memory stop")
            f.write(dump(dict(step=step,loss=total,norm=float(norm),peak_GiB=peak))+"\n")
            f.flush()
            if step%(3 if smoke else 30)==0 or start+accum>=len(pairs):
                state=dict(params=params,optimizer=opt.state_dict(),identity=identity,
                           cpu_rng=torch.get_rng_state(),step=step,elapsed=time.monotonic()-started,
                           cuda_rng=torch.cuda.get_rng_state() if cuda else None)
                tmp=out/"state.tmp"
                torch.save(state,tmp)
                tmp.replace(out/f"step-{step:04d}.pt")
    if not any(not torch.equal(before[k],p) for k,p in params.items()):
        raise RuntimeError("adapter unchanged")
    model.save_pretrained(out/"adapter",save_embedding_layers=False)
    probe=torch.tensor([pairs[0][0]],device=model.device)
    with torch.no_grad():
        expected=model.eval()(probe,use_cache=False).logits[0,-1].clone()
    base=model.unload()
    if hasattr(base,"peft_config"):
        del base.peft_config
    return base,probe,expected

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["smoke","pilot","train","final","rule"])
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--adapter",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    if args.resume and args.mode not in ("train","smoke"):
        parser.error("--resume only supports train and smoke")
    if args.device=="cuda" and (args.mode not in ("train","final") or torch.cuda.device_count()!=1):
        parser.error("requires one scheduler-assigned visible GPU")
    if args.mode=="final":
        from verify import require_trained
        require_trained(args.adapter)
    pilot=args.mode=="pilot"
    rows=freeze()
    smoke=args.mode=="smoke"
    split="test" if args.mode=="final" else "dev"
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    (out/"manifest.json").write_text(dump(dict(mode=args.mode,split=split,seed=SEED,
        model=str(args.model),adapter=str(args.adapter),device=args.device,
        hashes=(ROOT/"sha256.json").read_text(),torch=str(torch.__version__))))
    if args.mode=="rule":
        evaluate(rows[split],rule,out/"rule")
        return
    if args.device=="cuda" and (smoke or not torch.cuda.is_bf16_supported()):
        raise ValueError("requires CPU smoke or BF16 device")
    torch.manual_seed(SEED)
    if smoke:
        torch.set_num_threads(1)
        tok=Bytes()
        base=Qwen2ForCausalLM(Qwen2Config(vocab_size=257,hidden_size=32,intermediate_size=64,
             num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
             sliding_window=None,max_position_embeddings=1024,eos_token_id=256,bos_token_id=256))
    else:
        if not args.model or not args.model.is_dir():
            raise ValueError("local model directory required")
        tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
        base=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
             use_safetensors=True,torch_dtype=torch.bfloat16 if args.device=="cuda" else torch.float32)
        if base.config.model_type!="qwen2" or tok.eos_token!="<|im_end|>":
            raise ValueError("unexpected checkpoint")
    identity=dict(mode=args.mode,seed=SEED,torch=str(torch.__version__),device=args.device,
                  data=(ROOT/"sha256.json").read_text(),source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if not smoke:
        for path in sorted(args.model.iterdir()):
            if path.suffix not in (".safetensors",".json",".txt"):
                continue
            h=hashlib.sha256()
            with path.open("rb") as fh:
                for block in iter(lambda:fh.read(1024*1024),b""):
                    h.update(block)
            identity[path.name]=h.hexdigest()
        if identity.get("model.safetensors")!="dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee":
            raise ValueError("unexpected model digest")
    (out/"identity.json").write_text(dump(dict(identity=identity,resume=str(args.resume))))
    base.to(args.device)
    pairs=[encode(tok,row) for row in rows["train"]]
    for row in rows[split]:
        encode(tok,row)
    cases=rows[split][:8] if smoke else rows[split][:1] if pilot else rows[split]
    evaluate(cases,rule,out/"rule")

    @torch.inference_mode()
    def generate(user):
        ids=torch.tensor([prompt(tok,user)],device=args.device)
        result=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
            max_new_tokens=12 if smoke else 96,do_sample=False,temperature=None,top_p=None,
            top_k=None,pad_token_id=tok.eos_token_id,eos_token_id=tok.eos_token_id)
        seq=result[0,ids.size(1):].tolist()
        if seq and seq[-1]==tok.eos_token_id:
            seq.pop()
        return tok.decode(seq,skip_special_tokens=False)

    model=base.eval()
    evaluate(cases,generate,out/"base")
    if args.mode!="final":
        base,probe,expected=train(base,pairs[:12] if smoke else pairs[:2] if pilot else pairs,out,smoke,args.resume,identity)
        args.adapter=out/"adapter"
    if not args.adapter or not (args.adapter/"adapter_model.safetensors").is_file():
        raise ValueError("local adapter required")
    model=PeftModel.from_pretrained(base,args.adapter,local_files_only=True).eval()
    if args.mode!="final":
        with torch.no_grad():
            actual=model(probe,use_cache=False).logits[0,-1]
        torch.testing.assert_close(actual,expected)
        print("adapter reload verified")
    evaluate(cases,generate,out/"lora")

if __name__=="__main__":
    main()
