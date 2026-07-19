#!/usr/bin/env python3
"""Run the bounded ShareGPT/WildChat GPT-4o-labeling pilot and train its model."""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main() -> int:
 p=argparse.ArgumentParser(); p.add_argument("--stage",choices=("labels","train","all"),default="all"); p.add_argument("--data-dir",default="data/dependency_open_dialogue_pilot_v1"); p.add_argument("--checkpoint-dir",default="checkpoints/open_dialogue"); p.add_argument("--samples-per-dataset",type=int,default=50); p.add_argument("--device",default="cuda"); p.add_argument("--resume",action="store_true"); args=p.parse_args()
 if args.stage in {"labels","all"}:
  cmd=[sys.executable,"scripts/build_open_dialogue_dependency_labels.py","--sharegpt-input","/home/shenchenxi/Operationalize-Data-Minimization/Prefiltered datasets/ShareGPT.jsonl","--wildchat-input","/home/shenchenxi/Operationalize-Data-Minimization/Prefiltered datasets/wildchat.jsonl","--output-dir",args.data_dir,"--samples-per-dataset",str(args.samples_per_dataset),"--device",args.device,"--load-in-4bit"]
  if args.resume: cmd.append("--resume")
  subprocess.run(cmd,cwd=ROOT,check=True)
 if args.stage in {"train","all"}:
  subprocess.run([sys.executable,"scripts/train_dependency.py","--train",str(Path(args.data_dir)/"train.jsonl"),"--val",str(Path(args.data_dir)/"validation.jsonl"),"--domain","open_dialogue","--output-dir",args.checkpoint_dir,"--device",args.device],cwd=ROOT,check=True)
 return 0
if __name__=="__main__": raise SystemExit(main())
