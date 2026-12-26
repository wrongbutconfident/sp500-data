"""Independent synthetic retrospective diagnostic; penalty borrowed from online calibration."""
from run import O, CONFIG
from regime import retrospective
import json
import pandas as pd
import numpy as np
def main():
    thresholds=json.loads((O/'config.json').read_text())['thresholds'];rng=np.random.default_rng(520);rows=[]
    for kind,cfg in CONFIG.items():
        n=cfg['n'];m=cfg['min_size'];tau=n//2
        for scenario in ['null','drift_shift_0.5sd','drift_shift_1sd','level_jump_5sd','temporary_shock','variance_shift','ar1_null']:
            counts=[]; errors=[]
            for _ in range(100):
                x=rng.normal(size=n)
                if scenario=='drift_shift_0.5sd':x[tau:]+=.5
                elif scenario=='drift_shift_1sd':x[tau:]+=1
                elif scenario=='level_jump_5sd':x[tau]+=5
                elif scenario=='temporary_shock':x[tau]+=5;x[tau+m]-=5
                elif scenario=='variance_shift':x[tau:]*=2
                elif scenario=='ar1_null':
                    for i in range(1,n):x[i]+=.4*x[i-1]
                b=retrospective(x,m,thresholds[kind]);counts.append(len(b))
                if b:errors.append(min(abs(v-tau) for v in b))
            rows.append(dict(frequency=kind,scenario=scenario,reps=100,any_boundary=np.mean(np.array(counts)>0),mean_boundaries=np.mean(counts),median_nearest_boundary_error=np.median(errors) if errors else None))
    pd.DataFrame(rows).to_csv(O/'retrospective_synthetic.csv',index=False)
if __name__=='__main__':main()
