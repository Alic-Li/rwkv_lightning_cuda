"""Deterministic MiSS GPU acceptance; requires PyTorch, builds remain torch-free.
Usage: python tools/check_miss.py --build /tmp/rwkv-miss-build --work /tmp/miss-qa
"""
import argparse
import json
import pathlib
import subprocess
import sys
import torch

p = argparse.ArgumentParser()
p.add_argument('--build', type=pathlib.Path, required=True)
p.add_argument('--work', type=pathlib.Path, required=True)
p.add_argument('--method', choices=['miss','nora'], default='miss')
p.add_argument('--gemm-mode', choices=['auto', 'bf16', 'strict'], default='bf16')
a = p.parse_args()
nora = a.method == 'nora'
a.work.mkdir(parents=True, exist_ok=True)
torch.manual_seed(1234)
# Independent explicit fixed A reference for FP16 inference, including ragged blocks.
X = (torch.randn(17, 67) * .1).half().float()
D = (torch.randn(35, 16) * .1).half().float()
W = (torch.randn(35, 67) * .1).half().float()
# Keep the seeded draw order stable for the full-model fixtures below.
_ = torch.randn(17, 35)
A = torch.eye(16).repeat(1, 5)[:, :67]
base = (X @ W.T).half()
torch.save(dict(X=X, D=D, base_Y=base, Y=base.float() + X @ A.T @ D.T),
           a.work/'reference.pth')
subprocess.run([a.build/('test/rwkv_nora_test' if nora else 'test/rwkv_miss_test'), a.work/'reference.pth'], check=True)
# Two layers exercise v_first cross-layer gradients; nonzero mixes exercise shifts.
C, F, V, R, L = 64, 128, 256, 16, 2
w = {}
def put(n, shape, kind='random'):
    w[n] = (torch.ones(shape) if kind == 'one' else torch.zeros(shape) if kind == 'zero'
            else torch.randn(shape) * .06).bfloat16().contiguous()
put('emb.weight', (V, C));put('head.weight', (V, C))
put('ln_out.weight',(C,), 'one');put('ln_out.bias',(C,), 'zero')
for l in range(L):
    b=f'blocks.{l}.'
    for norm in (['ln0','ln1','ln2'] if l==0 else ['ln1','ln2']):
        put(b+norm+'.weight',(C,),'one');put(b+norm+'.bias',(C,),'zero')
    for n in ['x_r','x_w','x_k','x_v','x_a','x_g']:
        w[b+'att.'+n]=torch.full((C,),.5,dtype=torch.bfloat16)
    for n in ['receptance','key','value','output']:
        put(b+'att.'+n+'.weight',(C,C))
    for n in ['w','a','g']+(['v'] if l else []):
        put(b+'att.'+n+'1',(C,R));put(b+'att.'+n+'2',(R,C))
    for n in ['w0','a0']+(['v0'] if l else []): put(b+'att.'+n,(C,),'zero')
    put(b+'att.k_k',(C,),'one');put(b+'att.k_a',(C,),'one');put(b+'att.r_k',(1,64))
    put(b+'att.ln_x.weight',(C,),'one');put(b+'att.ln_x.bias',(C,),'zero')
    w[b+'ffn.x_k']=torch.full((C,),.5,dtype=torch.bfloat16)
    put(b+'ffn.key.weight',(F,C));put(b+'ffn.value.weight',(C,F))
torch.save(w,a.work/'tiny.pth')
# ASCII-only fixture: first 127 vocabulary entries preserve byte token IDs.
repo=pathlib.Path(__file__).resolve().parents[1]
(a.work/'vocab.txt').write_text(''.join((repo/'assets/rwkv_vocab_v20230424.txt').read_text().splitlines(True)[:127]))
ctx = 30
text = ('abc' * (ctx // 3 + 1))[:ctx + 1]
(a.work/'train.jsonl').write_text((json.dumps({'text':text})+'\n')*4)
def run(out, chunk, steps, resume=None, batch=1, extra=(), model=None):
    cmd=[str(a.build/f'rwkv_{a.method}_tune'),'--model',str(model or a.work/'tiny.pth'),'--data',str(a.work/'train.jsonl'),
         '--vocab',str(a.work/'vocab.txt'),'--output',str(a.work/out),'--rank','8','--ctx',str(ctx),'--chunk',str(chunk),
         '--epochs','4','--lr','.003','--lr-final','.003','--warmup-steps','0','--max-steps',str(steps),'--save-every','1']
    # Compare raw PyTorch gradients with Adam moments before any clipping.
    cmd+=['--batch-size',str(batch),'--max-grad-norm','0','--gemm-mode',a.gemm_mode,*extra]
    if resume:cmd+=['--resume',str(a.work/resume)]
    result=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (a.work/(out+'.log')).write_text(result.stdout)
    if result.returncode: raise RuntimeError(result.stdout)
    return result.stdout
run('full',30,1);run('chunked',7,1)
x=torch.load(a.work/'full/checkpoint-1/training.pth',weights_only=True)
y=torch.load(a.work/'chunked/checkpoint-1/training.pth',weights_only=True)
for k in x:
    if k.endswith('adam_m'):
        torch.testing.assert_close(x[k],y[k],atol=3e-5,rtol=.03)
# Full model autograd checks all six targets, both layers and v_first.
from miss_reference import forward
checkpoint=torch.load(a.work/'full/checkpoint-1/training.pth',weights_only=True)
adapters={k.removesuffix('.master'):(v.clone() if nora and k.endswith('.A.master') else torch.zeros_like(v)).requires_grad_()
          for k,v in checkpoint.items() if k.endswith('.master')}
tokens=torch.tensor([ord(c)+1 for c in text])
logits=forward(w,adapters,tokens[:-1],8,dtype=torch.bfloat16)
loss=torch.nn.functional.cross_entropy(logits,tokens[1:]);loss.backward()
for name,d in adapters.items():
    actual=checkpoint[name+'.adam_m']/.1
    # Native backward rounds intermediates to BF16; the autograd oracle keeps
    # intermediates in FP32. Allow BF16 rounding across the two-layer chain.
    torch.testing.assert_close(actual,d.grad,atol=4e-4,rtol=.02)
    assert (actual-d.grad).norm() / d.grad.norm().clamp_min(1e-12) < .02
print('Full model autograd loss:',loss.item())
if nora:
    for name, value in adapters.items():
        if name.endswith('.A'):
            torch.testing.assert_close(value.norm(dim=0),torch.ones(value.shape[1]),atol=2e-7,rtol=2e-7)
            assert checkpoint[name+'.adam_m'].count_nonzero() == 0
            assert value.std() > .01
    run('second',30,2)
    second=torch.load(a.work/'second/checkpoint-2/training.pth',weights_only=True)
    trained={k.removesuffix('.master'):v.clone().requires_grad_() for k,v in checkpoint.items() if k.endswith('.master')}
    second_logits=forward(w,trained,tokens[:-1],8,dtype=torch.bfloat16)
    torch.nn.functional.cross_entropy(second_logits,tokens[1:]).backward()
    for name,value in trained.items():
        actual=(second[name+'.adam_m']-.9*checkpoint[name+'.adam_m'])/.1
        torch.testing.assert_close(actual,value.grad,atol=6e-4,rtol=.04)
        assert (actual-value.grad).norm()/value.grad.norm().clamp_min(1e-12)<.04,name
    assert any(not torch.equal(second[k],checkpoint[k]) for k in checkpoint if k.endswith('.A.master'))
    run('second-chunked',7,2)
    second_chunked=torch.load(a.work/'second-chunked/checkpoint-2/training.pth',weights_only=True)
    for key in second:
        if key.endswith('.adam_m'):
            torch.testing.assert_close(second[key],second_chunked[key],atol=3e-5,rtol=.04)
    assert any((second[k].norm(dim=0)-1).abs().max()>1e-4 for k in second if k.endswith('.A.master'))

    bad=subprocess.run([str(a.build/'rwkv_nora_tune'),'--model','unused','--data','unused',
                        '--output','unused','--rank','8','--alpha','16'],capture_output=True,text=True)
    assert bad.returncode and 'alpha/rank = 1' in bad.stderr

run('batch',7,1,batch=2)
run('shared-tape',7,1,extra=['--wkv_tape'])
run('batch-tape',7,1,batch=2,extra=['--wkv_tape'])
chunked=torch.load(a.work/'chunked/checkpoint-1/training.pth',weights_only=True)
for run_name in ['batch','shared-tape','batch-tape']:
    other=torch.load(a.work/run_name/'checkpoint-1/training.pth',weights_only=True)
    for key in chunked:
        if key.endswith('.adam_m'):
            torch.testing.assert_close(chunked[key],other[key],atol=3e-5,rtol=.03)
run('continuous',7,4);run('partial',7,2)
run('resumed',7,4,'partial/checkpoint-2')
x=torch.load(a.work/'continuous/checkpoint-4/training.pth',weights_only=True)
y=torch.load(a.work/'resumed/checkpoint-4/training.pth',weights_only=True)
for k in x: torch.testing.assert_close(x[k],y[k],atol=0,rtol=0)
# A forward dtype change is not an exact-resume-compatible checkpoint.
import shutil
shutil.copytree(a.work/'partial/checkpoint-2',a.work/'wrong-dtype-checkpoint')
legacy_path=a.work/'wrong-dtype-checkpoint/checkpoint.json'
legacy=json.loads(legacy_path.read_text());legacy['config']['training_dtype']='float16'
legacy_path.write_text(json.dumps(legacy))
try:
    run('wrong-dtype-resumed',7,4,'wrong-dtype-checkpoint')
    raise AssertionError('accepted an incompatible training dtype')
except RuntimeError as error:
    assert 'matching BF16 training checkpoint/config' in str(error)
x=torch.load(a.work/'continuous/adapter-final.pth',weights_only=True)
y=torch.load(a.work/'resumed/adapter-final.pth',weights_only=True)
for k in x: torch.testing.assert_close(x[k],y[k],atol=0,rtol=0)
assert all(v.dtype==torch.bfloat16 for v in x.values())
log=run('learn',7,16)
import re
losses=[float(x) for x in re.findall(r'loss=([0-9.]+)',log)]
assert losses[-1]<losses[0],losses
print(a.method+' acceptance passed; loss',losses[0],'->',losses[-1])

# Dynamic runtime must reuse the same adapter semantics for all base formats.
formats = ['fp16', 'w8a16']
cache = a.build / 'CMakeCache.txt'
if cache.exists() and 'RWKV_GPU_BACKEND:STRING=HIP' in cache.read_text().splitlines():
    print('Skipping CUDA-only SB6 W4/W6 inference on HIP')
else:
    formats.extend(['w4a16_asym', 'w6a16_asym'])
for fmt in formats:
    model=a.work/'tiny.pth'
    if fmt!='fp16':
        model=a.work/('tiny.'+fmt)
        with (a.work/('quant-'+fmt+'.log')).open('w') as log:
            if fmt == 'w8a16':
                cmd = [a.build/'rwkv_quantize','--format',fmt,a.work/'tiny.pth',model]
            else:
                cmd = [sys.executable, pathlib.Path(__file__).parent/'calibration/export_calibrated.py',
                       '--model',a.work/'tiny.pth','--default',fmt,'--device','cpu',
                       '--output-dir',a.work/('payload-'+fmt),'--export',model,
                       '--quantizer',a.build/'rwkv_quantize']
            subprocess.run(cmd,check=True,stdout=log)
    output=a.work/('logits-'+fmt+'.pth')
    with (a.work/('runtime-'+fmt+'.log')).open('w') as log:
        subprocess.run([a.build/'test/rwkv_miss_model_test',model,a.work/'learn/adapter-final.pth',output],check=True,stdout=log)
    if fmt=='fp16':
        adapter=torch.load(a.work/'learn/adapter-final.pth',weights_only=True)
        adapter={k:v.float() for k,v in adapter.items()}
        ref=forward(w,adapter,torch.tensor([98,99,100,98,99,100,98,99,100]),8)
        actual=torch.load(output,weights_only=True)['logits']
        torch.testing.assert_close(actual,ref[[5,8]],atol=.005,rtol=.003)
# Initial states remain frozen and use the PTH [H,V,K] -> runtime [H,K,V] ABI.
initial={f'blocks.{i}.att.time_state':torch.randn(1,64,64)*.001 for i in range(L)}
torch.save(initial,a.work/'initial.pth')
run('initial-state',7,1,extra=['--state',str(a.work/'initial.pth')])
state_checkpoint=torch.load(a.work/'initial-state/checkpoint-1/training.pth',weights_only=True)
expected_state=torch.cat([initial[k].transpose(-1,-2).reshape(-1) for k in sorted(initial)])
torch.testing.assert_close(state_checkpoint['initial_state'],expected_state,atol=0,rtol=0)
print('Dynamic model acceptance passed:', ', '.join(formats))

# Loader conversion must be bitwise identical to an explicitly converted BF16
# archive. No whole-model FP32 host copy is made by the native loader.
for dtype in [torch.float16,torch.float32]:
    label=str(dtype).split('.')[-1]
    source={k:v.to(dtype) for k,v in w.items()}
    expected={k:v.bfloat16() for k,v in source.items()}
    source_path=a.work/(label+'-source.pth');expected_path=a.work/(label+'-expected.pth')
    torch.save(source,source_path);torch.save(expected,expected_path)
    run(label+'-source',7,1,model=source_path)
    run(label+'-expected',7,1,model=expected_path)
    actual=torch.load(a.work/(label+'-source')/'checkpoint-1/training.pth',weights_only=True)
    wanted=torch.load(a.work/(label+'-expected')/'checkpoint-1/training.pth',weights_only=True)
    for k in actual:torch.testing.assert_close(actual[k],wanted[k],atol=0,rtol=0)
wide=dict(w);wide['emb.weight']=(w['emb.weight'].float()*2**24).bfloat16()
torch.save(wide,a.work/'wide-bf16.pth')
wide_log=run('wide-bf16',7,1,model=a.work/'wide-bf16.pth')
assert 'loss=nan' not in wide_log and 'loss=inf' not in wide_log
print('BF16 native exponent range and streamed FP32/FP16 conversion passed')
