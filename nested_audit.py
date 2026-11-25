"""Outer-LOO audit: all preprocessing, hyperparameters and blending decisions confined to outer training rows.
Frozen deployed model is not modified. Uses original complete XGB grids, ridge grid and four blend rules.
"""
from pathlib import Path
import os,sys,json,hashlib,time,warnings
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV,KFold
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import r2_score
from concurrent.futures import ProcessPoolExecutor,as_completed
B=Path(__file__).resolve().parent;S=B/'ml_code(updated)/scripts';sys.path.insert(0,str(S))
import train_and_evaluate as t
import predict
OUT=Path(__file__).resolve().parent/'nested_results';OUT.mkdir(exist_ok=True)
N=list(t.BASE_MODEL_NAMES)
def wrap(m):return TransformedTargetRegressor(regressor=Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler()),('model',m)]),func=np.log10,inverse_func=lambda a:10**a,check_inverse=False)
def fit(est,x,y):
 with warnings.catch_warnings():warnings.simplefilter('ignore');est.fit(x,y)
 return est

def runfold(k):
 z=np.load(OUT/'data.npz');X=z['X'];y=z['y'];idx=np.delete(np.arange(len(y)),k);x=X[idx];v=y[idx];seed=42+k
 cv=KFold(5,shuffle=True,random_state=seed);params={};models={};oo=np.zeros((len(v),4));logv=np.log10(v)
 for j,name in enumerate(N):
  if name=='RidgeCV':base=wrap(Ridge());grid={'regressor__model__alpha':np.logspace(-10,8,91).tolist()}
  else:base=wrap(t.build_base_estimator(name,seed));grid=t.TUNE_GRIDS.get(name)
  if grid:
   search=fit(GridSearchCV(base,grid,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1),x,v);params[name]={a.split('__')[-1]:b for a,b in search.best_params_.items()};models[name]=search.best_estimator_
  else:params[name]={};models[name]=fit(base,x,v)
  for f,(tr,va) in enumerate(cv.split(x)):
   m=Ridge(**params[name]) if name=='RidgeCV' else t.build_base_estimator(name,seed+f,params[name]);e=fit(wrap(m),x[tr],v[tr]);oo[va,j]=np.log10(e.predict(x[va]))
 # Weight rules and their selection use ONLY outer-training rows. Cross-fit rule weights on inner OOF matrix.
 candidates=t.compute_blend_weight_candidates(oo,logv);scores={n:[] for n in candidates}
 for tr,va in cv.split(oo):
  w=t.compute_blend_weight_candidates(oo[tr],logv[tr])
  for n,a in w.items():scores[n].append(float(np.sqrt(np.mean((oo[va]@a-logv[va])**2))))
 summary={n:{'log_rmse_mean':float(np.mean(a)),'log_rmse_std':float(np.std(a,ddof=1)),'n_folds':5} for n,a in scores.items()}
 best=min(summary,key=lambda n:summary[n]['log_rmse_mean']);se=summary[best]['log_rmse_std']/np.sqrt(5);scheme=t.select_scheme_with_1se_rule(summary,candidates,se);w=candidates[scheme]
 basep=np.array([models[n].predict(X[k:k+1])[0] for n in N]);pred=10**(np.log10(basep)@w)
 result=dict(held_out_index=k,training_indices=idx.tolist(),seed=seed,parameters=params,scheme=scheme,weights=w.tolist(),scheme_scores=summary,observed=float(y[k]),prediction=float(pred),base_predictions=dict(zip(N,map(float,basep))))
 (OUT/f'fold_{k:02d}.json').write_text(json.dumps(result,indent=2),encoding='utf8');return k,pred,scheme

def met(y,p):
 f=np.maximum(y/p,p/y);return dict(n=len(y),r2_log=float(r2_score(np.log10(y),np.log10(p))),r2_linear=float(r2_score(y,p)),rmse=float(np.sqrt(np.mean((y-p)**2))),mae=float(np.mean(abs(y-p))),median_fold_error=float(np.median(f)),within2=int(np.sum(f<=2)))
if __name__=='__main__':
 tr=pd.read_csv(B/'ml_code(updated)/training.csv').dropna(how='all');meta=json.loads((B/'trained_model(updated)/model_metadata.json').read_text(encoding='utf8'));features=meta['config']['feature_names'];X,_=predict.build_feature_matrix(tr.astype(str).to_dict('records'),features,['Volume Resistivity [ohm-cm]']);y=tr[t.TARGET_COL_DEFAULT].to_numpy(float);assert X.shape==(37,14) and np.isfinite(X).all();np.savez(OUT/'data.npz',X=X,y=y)
 config=dict(feature_names=features,outer='LeaveOneOut',inner_folds=5,seed_rule='42+outer_index',tree_grids=t.TUNE_GRIDS,ridge_alphas=np.logspace(-10,8,91).tolist(),selection_scoring='original-unit RMSE',blend_selection='5-fold cross-fitted weight-rule scoring on outer-training inner OOF matrix, one-SE simplicity rule',note='All decisions within outer training; inner meta-score is for selection, not independent performance. Frozen production model unchanged.',training_sha256=hashlib.sha256((B/'ml_code(updated)/training.csv').read_bytes()).hexdigest())
 (OUT/'protocol.json').write_text(json.dumps(config,indent=2),encoding='utf8');todo=[i for i in range(37) if not (OUT/f'fold_{i:02d}.json').exists()]
 with ProcessPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(runfold,i) for i in todo]
  for f in as_completed(futures):print('Finished',f.result(),flush=True)
 rr=[json.loads((OUT/f'fold_{i:02d}.json').read_text(encoding='utf8')) for i in range(37)];p=np.array([r['prediction'] for r in rr]);df=pd.DataFrame({'sample':tr.Abbrev,'observed':y,'prediction':p,'scheme':[r['scheme'] for r in rr]})
 for n in N:df[n]=[r['base_predictions'][n] for r in rr]
 df.to_csv(OUT/'nested_oof.csv',index=False,float_format='%.17e');m={n:met(y,df[n].to_numpy()) for n in N};m['VotingBlender']=met(y,p);(OUT/'metrics.json').write_text(json.dumps(m,indent=2),encoding='utf8');print(json.dumps(m,indent=2),flush=True)


