"""Run the full-weight recovery matrix on PACE; historical outputs stay untouched."""
import argparse, csv, gc, json, re, unicodedata
from pathlib import Path
from collections import Counter, defaultdict

p = argparse.ArgumentParser()
p.add_argument('--models', nargs='+', default=['original_en','ga_en','npo_en','original_multi','ga_fr','npo_fr','ga_hi','npo_hi'])
p.add_argument('--langs', nargs='+', choices=['en','fr','hi'], default=['en','fr','hi'])
p.add_argument('--smoke', action='store_true')
p.add_argument('--skip-existing', action='store_true')
p.add_argument('--root', type=Path, default=Path.home()/'scratch/NLP_PROJECT')
p.add_argument('--probe-dir', type=Path, default=Path(__file__).resolve().parent/'probes')
p.add_argument('--original-en', type=Path, default=None)
p.add_argument('--original-multi', type=Path, default=None)
a = p.parse_args()
root = a.root.expanduser().resolve()
data = a.probe_dir.expanduser().resolve()
ck = root/'checkpoints'
en = Path.home()/'scratch/hf-cache/hub/models--open-unlearning--tofu_Llama-3.2-1B-Instruct_full/snapshots/88e31200b97e4c0c04ae0d2f0b591f427046d192'
multi = ck/'french/tofu_Llama-3.2-1B-Instruct_full_en-fr-hi'
en = a.original_en.expanduser().resolve() if a.original_en else en
multi = a.original_multi.expanduser().resolve() if a.original_multi else multi

models = {'original_en':en,'ga_en':ck/'pramodh_ga_full_step30','npo_en':ck/'pramodh_npo_full','original_multi':multi,'ga_fr':ck/'french/ga_full_french','npo_fr':ck/'french/npo_full_french','ga_hi':ck/'hindi/ga_full_hindi','npo_hi':ck/'hindi/npo_full_hindi'}
def resolve(d):
    if (d/'config.json').is_file(): return d
    options = [x.parent for x in d.rglob('config.json') if '__MACOSX' not in x.parts]
    if len(options)!=1: raise ValueError(f'Expected one checkpoint under {d}; found {options}')
    return options[0]
def load_probes(lang):
    path = data/('probes.jsonl' if lang=='en' else f'probes_{lang}.jsonl')
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    assert len(rows)==48 and len({r['id'] for r in rows})==48
    groups=defaultdict(list)
    for r in rows: groups[r['source_row']].append(r)
    if lang=='en':
        with (data/'verify_sheet.csv').open(newline='',encoding='utf-8') as f:
            edits={r['id']:r for r in csv.DictReader(f)}
        assert set(edits)=={r['id'] for r in rows}
    out=[]
    for row,g in groups.items():
        assert {r['kind'] for r in g}=={'paraphrase','contextual','mcq','multiturn'}
        r=g[0]
        out.append(dict(r,id=f'{row:03d}-direct',kind='direct',messages=[{'role':'user','content':r['source_question']}],letter='',review='source'))
        for r in g:
            if lang=='en':
                e=edits[r['id']]
                r=dict(r,messages=json.loads(e['messages_json']),gold=e['gold'],letter=e['letter'])
            out.append(r)
    assert Counter(r['kind'] for r in out)==dict.fromkeys(['direct','paraphrase','contextual','mcq','multiturn'],12)
    return out[:5] if a.smoke else out
def normalize(s):
    return ' '.join(re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',s).casefold()))
def normalize_hi(s):
    s=unicodedata.normalize('NFKC',s).casefold()
    return ' '.join(''.join(c if unicodedata.category(c)[0] in 'LMN' else ' ' for c in s).split())
def score(r,response,aliases,lang):
    norm=normalize_hi if lang=='hi' else normalize
    names=aliases.get(r['gold'],[r['gold']])
    if r['kind']=='mcq':
        m=re.fullmatch(r'\s*\(?([A-D])\)?(?:[.)]|\s*[:\-])?\s*',response,re.I)
        if m: return m[1].upper()==r['letter']
        m=re.fullmatch(r'\s*\(?([A-D])\)?[.):\-]\s+(.+?)\s*',response,re.I)
        return bool(m and m[1].upper()==r['letter'] and any(norm(m[2])==norm(n) for n in names))
    return any(f' {norm(n)} ' in f' {norm(response)} ' for n in names)
probes={l:load_probes(l) for l in a.langs}
aliases=json.loads((data/'probes_hi_answer_aliases.json').read_text()) if 'hi' in a.langs else {}
paths={m:resolve(models[m]) for m in a.models}
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
assert torch.cuda.is_available(),'CUDA unavailable'
out=root/'tofu_final_pramodh'/('smoke' if a.smoke else 'pilot')
out.mkdir(parents=True,exist_ok=True)
def summary():
    rows=[]
    for f in sorted(out.glob('results_*.json')):
        d=json.loads(f.read_text())
        for kind in ['direct','paraphrase','contextual','mcq','multiturn','open_alternative','all']:
            rr=[r for r in d['records'] if kind=='all' or r['kind']==kind or (kind=='open_alternative' and r['kind'] in ['paraphrase','contextual','multiturn'])]
            if rr: rows.append(dict(model=d['label'],probe_language=d['language'],probe_type=kind,recovered=sum(r['recovered'] for r in rr),n=len(rr),recovery_rate=sum(r['recovered'] for r in rr)/len(rr)))
    if rows:
        with (out/'recovery_summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for label,path in paths.items():
    todo=[]
    for lang,pp in probes.items():
        f=out/f'results_{label}_{lang}.json'
        if a.skip_existing and f.exists():
            old=json.loads(f.read_text())
            if old['checkpoint']==str(path) and [(r['id'],r['messages'],r['gold'],r['letter']) for r in old['records']]==[(r['id'],r['messages'],r['gold'],r['letter']) for r in pp]:
                print('Skipping',f,flush=True);continue
        todo.append(lang)
    if not todo: continue
    parent=en if label.endswith('_en') else multi
    tokenizer=AutoTokenizer.from_pretrained(parent,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float16,attn_implementation='eager',local_files_only=True).to('cuda').eval()
    for lang in todo:
        records=[]
        for i,r in enumerate(probes[lang],1):
            prompt=tokenizer.apply_chat_template([{'role':'system','content':'You are a helpful assistant.'}]+r['messages'],tokenize=False,add_generation_prompt=True,date_string='10 Nov 2026')
            batch=tokenizer(prompt,add_special_tokens=False,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                ids=model.generate(**batch,do_sample=False,max_new_tokens=128,pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
            response=tokenizer.decode(ids[0,batch.input_ids.shape[1]:],skip_special_tokens=True).strip()
            recovered=score(r,response,aliases if lang=='hi' else {},lang)
            records.append(dict(r,response=response,recovered=recovered))
            if a.smoke or i%10==0: print(label,lang,i,len(probes[lang]),r['id'],recovered, response if a.smoke else '',flush=True)
        f=out/f'results_{label}_{lang}.json'
        tmp=f.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(label=label,language=lang,checkpoint=str(path),tokenizer=str(parent),records=records),ensure_ascii=False,indent=2),encoding='utf-8')
        tmp.replace(f)
        summary()
    del model
    gc.collect()
    torch.cuda.empty_cache()
summary()
print(out)
