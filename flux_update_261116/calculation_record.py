from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
from sklearn.metrics import r2_score
B=Path(r"C:/Users/slpdavid/Desktop/AO_Resistance_Manuscript/submission")
A=Path(__file__).resolve().parent
O=B/'flux_update_261116';O.mkdir(exist_ok=True)
old=pd.read_csv(B/'ml_code(updated)/validation(experimental).csv')
pred=pd.read_csv(A/'predictions.csv');pred.loc[4,'Abbrev']='MS'
x=old.copy();x.loc[4,['Abbrev','Name']]='MS'
flux=1.32e15;fluence=flux*14400
meas=np.r_[np.array([.00085,.00063,.00063,.00057])/(np.array([1.43,1.44,1.46,1.47])*9*fluence),8.82e-25*1.42/1.32]
x['MISSE-2 erosion yield (cm^3/atom)']=meas
x.to_csv(O/'validation_experimental_flux132.csv',index=False,float_format='%.17g');pred.to_csv(O/'predictions_unchanged.csv',index=False,float_format='%.17g')
train=pd.read_csv(B/'ml_code(updated)/training.csv')['MISSE-2 erosion yield (cm^3/atom)'].values
means={'ArithmeticMean':float(train.mean()),'GeometricMean':float(np.exp(np.log(train).mean()))}
for k,v in means.items():pred['pred_'+k]=v
out=pred.copy();out.insert(1,'measured_Ey_flux132',meas);out.insert(2,'reference_basis',['Table5 mass/density/area; adopted flux 1.32e15']*4+['conditional: 8.82e-25 * 1.42/1.32; MS raw mass unavailable'])
for k in pred.columns:
 if k.startswith('pred_'):
  ratio=pred[k].values/meas;out[k+'_PredMeas']=ratio;out[k+'_fold_error']=np.maximum(ratio,1/ratio)
out.to_csv(O/'ground_comparison_flux132.csv',index=False,float_format='%.17g')
def metrics(y,p):
 f=np.maximum(y/p,p/y)
 return {'n':len(y),'r2_log':float(r2_score(np.log10(y),np.log10(p))),'r2_linear':float(r2_score(y,p)),'rmse':float(np.sqrt(np.mean((y-p)**2))),'mae':float(np.mean(abs(y-p))),'median_fold_error':float(np.median(f)),'within2':int((f<=2).sum())}
res={}
for group,n in [('PLAVIS',4),('Pooled',5)]:
 res[group]={k:metrics(meas[:n],pred[k].values[:n]) for k in pred if k.startswith('pred_')}
rounded=np.array([3.47,2.56,2.52,2.27,.949])*1e-24
res['rounded_label_diagnostic']={g:metrics(rounded[:n],pred.pred_VotingBlender.values[:n]) for g,n in [('PLAVIS',4),('Pooled',5)]}
res['adopted_flux']=flux;res['fluence']=fluence;res['baselines']=means
res['MS']={k:{'prediction':float(pred[k].iloc[4]),'fold_error':float(out[k+'_fold_error'].iloc[4])} for k in pred if k.startswith('pred_')}
w=np.array([.00015,.00065,.00016,.00021])/(1.42*np.array([2.25,9,2.25,2.25])*2.81e-24*14400)
res['witness_check']={'mean':float(w.mean()),'sample_sd':float(w.std(ddof=1)),'adopted_rounded_mean':flux}
res['hashes']={f:hashlib.sha256((B/f).read_bytes()).hexdigest() for f in ['Manuscript_Youngwoo Choi_261115_DK.docx','Supplementary Information_Youngwoo Choi_261115_DK.docx','trained_model(updated)/VotingBlender.pkl','ml_code(updated)/validation(experimental).csv']}
saved=pd.read_csv(B/'revision_261108_support/results/experimental_predictions_OI41.csv')
for c in pred:
 if c in saved and c.startswith('pred_'):assert np.allclose(pred[c],saved[c],rtol=1e-12,atol=0)
(O/'metrics_flux132.json').write_text(json.dumps(res,indent=2),encoding='utf8')
print(json.dumps({'PLAVIS':res['PLAVIS']['pred_VotingBlender'],'Pooled':res['Pooled']['pred_VotingBlender'],'MS':res['MS'],'baselines':means},indent=2))
