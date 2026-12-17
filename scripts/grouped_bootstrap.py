"""Photo-group bootstrap and McNemar test from the saved test predictions (feedback item 9).
Usage: python scripts/grouped_bootstrap.py results/final/colab_step26/P3R_test_predictions_v2.csv results/final/revision_dec17/grouped_bootstrap_test.csv
Resamples whole visual groups (5,000 times, seed 42); macro-F1 over the classes present in each resample."""
import pandas as pd, numpy as np, sys
from sklearn.metrics import f1_score
from scipy.stats import binomtest
d=pd.read_csv(sys.argv[1]); L=sorted(d.class_id.unique())
def mf(x,col): return f1_score(x.class_id,x[col],average='macro',labels=sorted(x.class_id.unique()),zero_division=0)
rows=[]
for name,df in [('all',d),('no0213',d[~d.visual_group.str.startswith('0213')])]:
  b=int((df.dl1_correct&~df.svm_correct).sum()); c=int((~df.dl1_correct&df.svm_correct).sum())
  groups=df.visual_group.unique(); idx={g:df.index[df.visual_group==g].values for g in groups}
  rng=np.random.default_rng(42); diffs=[];dacc=[]; bs=[]
  for _ in range(5000):
    s=rng.choice(groups,len(groups),replace=True); x=df.loc[np.concatenate([idx[g] for g in s])]
    diffs.append(mf(x,'dl1_pred_id')-mf(x,'svm_pred_id')); dacc.append(x.dl1_correct.mean()-x.svm_correct.mean())
  diffs=np.array(diffs);dacc=np.array(dacc)
  rows.append(dict(subset=name,crops=len(df),photo_groups=len(groups),dl1_macroF1=mf(df,'dl1_pred_id'),svm_macroF1=mf(df,'svm_pred_id'),dl1_acc=df.dl1_correct.mean(),svm_acc=df.svm_correct.mean(),
   dF1=mf(df,'dl1_pred_id')-mf(df,'svm_pred_id'),dF1_lo=np.percentile(diffs,2.5),dF1_hi=np.percentile(diffs,97.5),dF1_share_le0=(diffs<=0).mean(),
   dAcc=df.dl1_correct.mean()-df.svm_correct.mean(),dAcc_lo=np.percentile(dacc,2.5),dAcc_hi=np.percentile(dacc,97.5),dAcc_share_le0=(dacc<=0).mean(),
   mcnemar_dl_only=b,mcnemar_svm_only=c,mcnemar_exact_p=binomtest(c,b+c).pvalue))
r=pd.DataFrame(rows); print(r.round(4).T); r.to_csv(sys.argv[2],index=False)
