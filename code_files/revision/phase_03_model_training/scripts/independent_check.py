"""Recomputes the key results from the raw prediction table with plain code, not with the project functions."""
import pandas as pd, numpy as np
import os; R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+"/"
d=pd.read_parquet(R+"out_of_fold_predictions.parquet"); c=lambda f:pd.read_csv(R+f,encoding="utf-8-sig")
P=d[[f"p_{i}" for i in range(10)]].to_numpy(float); G=d[[f"boosting_p_{i}" for i in range(10)]].to_numpy(float); C=np.column_stack([d[f"candidate_{i}"].astype(object) for i in range(10)]); y=d.receiver_id.astype(object).to_numpy()
absent=pd.isna(C)|(C==""); print("rows",len(d),"unique",len(d.drop_duplicates(["pass_id","offset_s","seed"])),"passes",d.pass_id.nunique(),"absent slots",absent.sum(),"max prob on absent",np.nanmax(np.where(absent,P,0)),"sum range",np.nansum(P,1).min(),np.nansum(P,1).max())
print("receiver among candidates",(C==y[:,None]).any(1).all(),"passer never a candidate",not (C==d.passer_id.astype(object).to_numpy()[:,None]).any())
d["m"]=C[np.arange(len(d)),np.nanargmax(np.where(absent,-1,P),1)]==y; d["g"]=C[np.arange(len(d)),np.nanargmax(np.where(absent,-1,G),1)]==y
idx=(C==y[:,None]).argmax(1); py=P[np.arange(len(d)),idx]; d["nll"]=-np.log(np.maximum(py,1e-12)); d["t3"]=((np.where(absent,-1,P)>py[:,None]).sum(1)<3)
for k in("ball_direction","passer_direction","nearest_teammate"): d[k]=d[k+"_id"].astype(object)==d.receiver_id.astype(object)
u=lambda k:d.groupby(["offset_s","match_id","seed"],observed=True)[k].mean().groupby(["offset_s","match_id"],observed=True).mean().groupby("offset_s").mean()
pd.set_option("display.width",200); t=pd.DataFrame({k:u(k) for k in("m","t3","g","ball_direction","passer_direction","nearest_teammate","nll")}); o=c("per_offset_results.csv").set_index("offset_s"); print(t.round(4)); 
for a,b in(("m","model_top1"),("t3","model_top3"),("g","gradient_boosting"),("ball_direction",)*2,("passer_direction",)*2,("nearest_teammate",)*2): print(a,"largest difference from the saved table",float((t[a]-o[b]).abs().max()))
X=c("cross_offset_top1_matrix.csv").set_index("train_offset_s").to_numpy(); print("diagonal minus main",np.abs(np.diag(X)-o.model_top1.to_numpy()).max())
f=c("validation_results.csv"); f=f[f.experiment_id.str.contains("fold[1-7]",regex=True)].astype({"fold":int}); te=c("main_model_results.csv").rename(columns={"seed":"seed"}); z=te.merge(f,on=["fold","offset_s","seed"]); print("mean validation minus held-out top-1 (points)",(100*(z.best_val_top1-z.top1)).groupby(z.offset_s).mean().round(2).to_dict())
a=d[d.offset_s==.4]; w=a[a.m==False]; print("0.4 s: when wrong, receiver second", (a.receiver_rank==2).sum()/(a.receiver_rank>1).sum())
print("mean confidence vs accuracy",d.groupby("offset_s").agg(conf=("predicted_probability","mean"),acc=("m","mean")).round(4))
