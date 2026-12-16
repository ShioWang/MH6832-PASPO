"""Generate an independent, paired confirmation sample; same HMM and time indexing."""
import json, numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
pkg=root.parent/'Teammate_Code_2026-12-15/Groupwork_Code'
h=json.loads(next(pkg.glob('financial-markets-gym/**/model_parameter_data_set_G_markov_states_2_12.json')).read_text())
mu,cov,P,p0=[np.array(h['model.'+k+'_']) for k in ('means','covars','transmat','startprob')]
def generate(seed):
    rng=np.random.default_rng(seed)
    states=np.zeros((200,14),int);states[:,0]=rng.choice(2,200,p=p0)
    for j in range(1,14): states[:,j]=(rng.random(200)>P[states[:,j-1],0])
    z=rng.standard_normal((200,14,12))
    shock=np.einsum("ntij,ntj->nti", np.linalg.cholesky(cov)[states],z)
    return dict(states=states,z=z,scales=np.array([1.,1.5]),**{f'returns_k{k:g}':mu[states]+k*shock for k in (1.,1.5)})
original=np.load(pkg/'stress_data/paths.npz')
for key,value in generate(20261214).items(): np.testing.assert_allclose(value,original[key],atol=1e-12)
fresh=generate(20261215)
assert len(set(row.tobytes() for row in np.vstack((original['z'],fresh['z']))))==400
np.savez_compressed(root/'paths_20261215.npz',**fresh)
