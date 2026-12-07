"""Dataset-level binary metrics with raw-score exact or histogram ROC AUC."""
import numpy as np
from sklearn.metrics import roc_auc_score


class VesselMetrics:
    def __init__(self,threshold=.5,auc_bins=None):
        if not 0<=threshold<=1 or auc_bins is not None and auc_bins<2:raise ValueError("Invalid threshold or AUC bin count")
        self.threshold,self.auc_bins=threshold,auc_bins
        self.tn=self.fp=self.fn=self.tp=0
        self.scores=[];self.labels=[]
        if auc_bins is not None:self.positive=np.zeros(auc_bins,np.int64);self.negative=np.zeros(auc_bins,np.int64)

    def update(self,probability,target,valid=None):
        probability=np.asarray(probability);target=np.asarray(target)
        if probability.ndim!=2 or probability.shape!=target.shape:raise ValueError("Expected matching two-dimensional maps")
        valid=np.ones(target.shape,bool) if valid is None else np.asarray(valid,dtype=bool)
        if valid.shape!=target.shape:raise ValueError("FOV shape differs")
        if not np.isfinite(probability).all() or probability.min()<0 or probability.max()>1:raise ValueError("Expected probabilities in [0,1]")
        if not np.isin(target,[0,1]).all():raise ValueError("Target must contain 0/1")
        score=probability[valid].astype(np.float32);truth=target[valid].astype(bool);pred=score>=self.threshold
        self.tp+=int((pred&truth).sum());self.fp+=int((pred&~truth).sum())
        self.fn+=int((~pred&truth).sum());self.tn+=int((~pred&~truth).sum())
        if self.auc_bins is None:self.scores.append(score);self.labels.append(truth)
        else:
            index=np.minimum((score*self.auc_bins).astype(np.int64),self.auc_bins-1)
            self.positive+=np.bincount(index[truth],minlength=self.auc_bins)
            self.negative+=np.bincount(index[~truth],minlength=self.auc_bins)

    def results(self):
        tn,fp,fn,tp=self.tn,self.fp,self.fn,self.tp
        ratio=lambda n,d:float(n/d) if d else None
        if not tp+tn+fp+fn:raise ValueError("No valid evaluation pixels")
        if self.auc_bins is None:
            target=np.concatenate(self.labels);scores=np.concatenate(self.scores)
            auc=float(roc_auc_score(target,scores)) if np.unique(target).size==2 else None
        else:
            pos,neg=self.positive,self.negative
            auc=ratio(np.sum(pos*(np.cumsum(neg)-neg+.5*neg),dtype=np.float64),float(pos.sum())*float(neg.sum()))
        denominator=np.sqrt(float(tp+fp)*float(tp+fn)*float(tn+fp)*float(tn+fn))
        return {"Acc":ratio(tp+tn,tp+tn+fp+fn),"Se":ratio(tp,tp+fn),"Sp":ratio(tn,tn+fp),
                "F1":ratio(2*tp,2*tp+fp+fn),"MCC":ratio(tp*tn-fp*fn,denominator),"AUC":auc,
                "AUC_mode":"exact" if self.auc_bins is None else f"histogram_{self.auc_bins}",
                "threshold":self.threshold,"valid_pixels":tp+tn+fp+fn,"confusion":{"TN":tn,"FP":fp,"FN":fn,"TP":tp}}
