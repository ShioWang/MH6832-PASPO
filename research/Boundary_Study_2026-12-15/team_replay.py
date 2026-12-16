"""Optional serial A/B entry point for a teammate with Groupwork_Code and its existing deps.
Run in two separate processes. No source file edits or model retraining."""
import sys, os, argparse
from pathlib import Path
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('repo',type=Path)
    ap.add_argument('rule',choices=['original','guard'])
    ap.add_argument('--paths',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    root=a.repo.resolve()
    path=(a.paths or root/'stress_data/paths.npz').resolve()
    output=a.out.resolve()
    if not path.is_file() or not (root/'training_logs').is_dir():ap.error('Supply Groupwork_Code with paths and training_logs')
    if output.exists():ap.error('Use a new result directory')
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    sys.path.insert(0,str(root/'tools'))
    import evaluate_stress
    if a.rule=='guard':
        from action_distributions.generic_autoregressive_distribution import TorchAutoregressiveGenericDistribution as D
        from boundary_rule import guarded_mode
        D._calc_mean=lambda self,dist:guarded_mode(dist,1e-4)
    sys.argv=['evaluate_stress.py','--paths',str(path),'--logdir',str(root/'training_logs'),
              '--runs','paspo_s1','paspo_s2','--serial','--explore','false','--out',str(output)]
    evaluate_stress.main()
if __name__=='__main__':main()

