"""Post-decision backend diagnostic on three selected development regressions."""
import json
import os
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

import detector_transfer as dt
import transfer_calibration as tc
from shared_eval import make_prompt, extract_boxed, answers_match


def main():
    assert os.environ.get('HF_TOKEN')
    dt.verify()
    decision = dt.read(dt.OUT/'development_decision.json')
    assert not decision['passes_advance_rule']
    base = dt.read(tc.OUT/'fresh_test_baseline_vllm/result.json')['items'][:100]
    svd = dt.read(dt.OUT/'development_svd/result.json')['items']
    indices = [i for i in range(100) if base[i]['correct'] and not svd[i]['correct']][:3]
    assert indices == [0,7,8]
    data = dt.read(dt.DATA/'development.json')
    torch.set_num_threads(2)
    path = snapshot_download(tc.MODELS['target'], revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306',
        local_files_only=True, allow_patterns=['*.json','*.safetensors','*.txt'])
    # Direct GPU loading avoids a second complete host copy beside inference workers.
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16,
        attn_implementation='sdpa', device_map='cuda').eval()
    model.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(path)
    tok.pad_token = tok.eos_token
    results = {}
    for mode in ('baseline','svd_unmerged_adapter'):
        if mode != 'baseline':
            adapters = dt.attach(model,'svd')
            values = torch.load(dt.OUT/'weights_svd.pt',weights_only=True)
            with torch.no_grad():
                for name,a in adapters.items(): a.output.copy_(values[name])
            model.eval()
        rows = []
        for idx in indices:
            p = data[idx]
            inp = tok(make_prompt(tok,p['problem']),return_tensors='pt',truncation=True,max_length=2048).to('cuda')
            with torch.inference_mode():
                ids = model.generate(**inp,max_new_tokens=1024,do_sample=False,repetition_penalty=1.1,
                                     eos_token_id=[151645,151643],pad_token_id=tok.eos_token_id)
            generated = ids[0,inp['input_ids'].shape[1]:]
            response = tok.decode(generated,skip_special_tokens=True)
            pred = extract_boxed(response)
            row = {'idx':idx,'problem_id':p['problem_id'],'gold':p['answer'],'pred':pred,
                   'correct':answers_match(pred,p['answer']),'generated_tokens':len(generated),'response':response}
            rows.append(row)
            print(mode,idx,row['correct'],len(generated),flush=True)
        results[mode] = rows
    tc.write_json(dt.OUT/'hf_adapter_generation_probe.json', {'created_at':dt.now(),
        'scope':'Post-decision diagnostic; first three baseline-correct/SVD-wrong development cases; not inferential',
        'indices':indices,'source_weights_sha256':dt.sha(dt.OUT/'weights_svd.pt'),
        'script_sha256':dt.sha(Path(__file__)),'results':results})


if __name__ == '__main__': main()
