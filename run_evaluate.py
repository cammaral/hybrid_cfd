#!/usr/bin/env python3
"""Post-selection evaluation; NEVER used to rank/choose architectures."""
import argparse,json
from pathlib import Path
import torch
from method.flow import FlowNet
from utils.reference import evaluate
from utils.config import write_json
from optimize.trainer import device_and_dtype


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--run',type=Path,required=True)
    a.add_argument('--split',choices=['validation','test'],default='test')
    a.add_argument('--device',choices=['auto','cpu','cuda','mps'])
    a.add_argument('--dtype',choices=['float32','float64'])
    args=a.parse_args()
    c=json.loads((args.run/'config_used.json').read_text())
    if args.device:c['training']['device']=args.device
    if args.dtype:c['training']['dtype']=args.dtype
    device,dtype=device_and_dtype(c['training'])
    net=FlowNet(c,device,dtype)
    weights=torch.load(args.run/'final.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(weights)
    net.to(device=device,dtype=dtype).eval()
    metrics=evaluate(net,c['data']['directory'],c['problem']['reynolds'][args.split],device,dtype)
    out=args.run/f'evaluation_{args.split}.json'
    write_json(out,metrics)
    print('Saved:',out)
    print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()
