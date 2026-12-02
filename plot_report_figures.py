"""Create report Figures 7 and 8 from evaluated EEG Oddball results.
Run: python plot_report_figures.py --metrics results/evaluation*/metrics_by_subject.csv --predictions results/predictions_tv4.csv --output-dir figures
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

MODELS=['LDA-shrink-xDawn','LogReg-xDAWN','SVM-xDAWN','RandomForest-xDAWN','EEGNet']
LABELS=['LDA + xDAWN','LogReg + xDAWN','SVM + xDAWN','RF + xDAWN','EEGNet']
COLORS=['#0072B2','#009E73','#E69F00','#CC79A7','#D55E00']
SCHEMES=['within_subject','cross_subject']

def save(fig, out, name):
    for ext in ['png','pdf']:
        fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def load_metrics(paths):
    frames=[]
    for path in paths:
        df=pd.read_csv(path,dtype={'subject':str})
        df['subject']=df.subject.str.strip().str.zfill(2)
        frames.append(df)
    df=pd.concat(frames,ignore_index=True).drop_duplicates()
    keys=['scheme','subject','model']
    if df.duplicated(keys).any():
        raise ValueError('Conflicting repeated participant metrics; do not average separate exports.')
    for scheme in SCHEMES:
        subsets=[set(df.loc[(df.scheme==scheme)&(df.model==m),'subject']) for m in MODELS]
        if not subsets[0] or any(s!=subsets[0] for s in subsets):
            raise ValueError(f'{scheme}: models do not have identical participant sets.')
    if df[['data_version','folds_hash','threshold']].drop_duplicates().shape[0]!=1:
        raise ValueError('Inconsistent version, hash or threshold.')
    return df

def figure7(df,out):
    fig,axes=plt.subplots(2,2,figsize=(12,8.5),sharey=True)
    summaries=[]
    for i,scheme in enumerate(SCHEMES):
        for j,metric in enumerate(['balanced_accuracy','roc_auc']):
            ax=axes[i,j]; t=df[df.scheme==scheme].pivot(index='subject',columns='model',values=metric)[MODELS]
            vals=t.to_numpy();rng=np.random.default_rng(42)
            jitter=rng.uniform(-.08,.08,size=len(t))
            for row,shift in zip(vals,jitter):
                ax.plot(np.arange(5)+shift,row,color='#777777',alpha=.16,lw=.65,zorder=1)
            for k,model in enumerate(MODELS):
                v=vals[:,k]; boot=rng.choice(v,size=(10000,len(v)),replace=True).mean(axis=1)
                lo,hi=np.percentile(boot,[2.5,97.5]);mean=v.mean()
                ax.scatter(k+jitter,v,s=16,color=COLORS[k],alpha=.7,zorder=2)
                ax.errorbar(k,mean,yerr=[[mean-lo],[hi-mean]],fmt='D',color='black',mfc='white',capsize=5,ms=6,zorder=4)
                summaries.append(dict(scheme=scheme,model=model,metric=metric,n_subjects=len(v),mean=mean,ci95_low=lo,ci95_high=hi))
            ax.axhline(.5,color='#666666',ls='--',lw=1)
            ax.set_xticks(range(5),LABELS,rotation=18,ha='right');ax.set_ylim(.35,1.025)
            ax.set_title(f"{scheme.replace('_',' ').title()} | {'Balanced accuracy' if j==0 else 'ROC-AUC'}")
            ax.set_ylabel('Participant score');ax.grid(axis='y',alpha=.18)
    fig.suptitle('Figure 7. Participant-level comparison of five models',fontsize=16,fontweight='bold')
    fig.text(.5,.015,'Dots: participants; gray lines: paired participants; diamonds: means with 95% bootstrap CIs.\nWithin each participant: folds averaged first, then seeds. Dashed line: chance (0.5).',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.95]);save(fig,out,'figure_07_model_comparison')
    pd.DataFrame(summaries).to_csv(out/'figure_07_summary.csv',index=False)

def figure8(df,pred,out,model):
    p=pred[pred.model==model].copy();p['subject']=p.subject.str.strip().str.zfill(2)
    keys=['scheme','subject','fold','seed','trial_id']
    if p.empty or p.duplicated(keys).any():raise ValueError('Missing model or duplicated predictions.')
    for col in ['data_version','folds_hash']:
        if set(p[col])!=set(df[col]):raise ValueError(f'Prediction {col} differs from metrics.')
    thresholds=df.threshold.unique()
    if len(thresholds)!=1:raise ValueError('Inconsistent thresholds.')
    threshold=float(thresholds[0]);grid=np.linspace(0,1,201)
    fig,axes=plt.subplots(2,2,figsize=(11,8.5));exports=[];cmexports=[]
    for i,scheme in enumerate(SCHEMES):
        q=p[p.scheme==scheme];curves=[];mats=[];aucs=[];subjects=[]
        for sub,g in q.groupby('subject',sort=True):
            seedcurves=[];seedmats=[];seedaucs=[]
            for seed,h in g.groupby('seed'):
                fc=[];fm=[];fa=[]
                for fold,v in h.groupby('fold'):
                    y=v.y_true.to_numpy();s=v.y_score.to_numpy()
                    if set(y)!={0,1}:raise ValueError('Both classes required in each test group.')
                    fpr,tpr,_=roc_curve(y,s);interp=np.interp(grid,fpr,tpr);interp[0]=0;interp[-1]=1
                    fc.append(interp);fm.append(confusion_matrix(y,s>=threshold,labels=[0,1],normalize='true'));fa.append(roc_auc_score(y,s))
                seedcurves.append(np.mean(fc,axis=0));seedmats.append(np.mean(fm,axis=0));seedaucs.append(np.mean(fa))
            curves.append(np.mean(seedcurves,axis=0));mats.append(np.mean(seedmats,axis=0));aucs.append(np.mean(seedaucs));subjects.append(sub)
        expected=df[(df.scheme==scheme)&(df.model==model)].set_index('subject')
        if set(subjects)!=set(expected.index):raise ValueError('Prediction subjects differ from evaluated subjects.')
        for sub,auc,cm in zip(subjects,aucs,mats):
            if not np.isclose(auc,expected.loc[sub,'roc_auc'],atol=1e-9):raise ValueError('AUC does not reproduce evaluated results.')
            if not np.isclose(np.trace(cm)/2,expected.loc[sub,'balanced_accuracy'],atol=1e-9):raise ValueError('BAcc does not reproduce evaluated results.')
        curves=np.array(curves);mean=curves.mean(axis=0);rng=np.random.default_rng(42)
        indices=rng.integers(0,len(curves),size=(10000,len(curves)))
        boot=curves[indices].mean(axis=1);lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
        ax=axes[i,0];ax.fill_between(grid,lo,hi,color='#D55E00',alpha=.18,label='95% participant bootstrap CI')
        ax.plot(grid,mean,color='#D55E00',lw=2,label=f'Mean participant AUC = {np.mean(aucs):.4f}')
        ax.plot([0,1],[0,1],ls='--',color='#666666',lw=1)
        ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate',ylabel='True positive rate',title=scheme.replace('_',' ').title()+' | Mean ROC')
        ax.legend(loc='lower right',fontsize=8);ax.grid(alpha=.15)
        cm=np.mean(mats,axis=0);ax=axes[i,1];ax.imshow(cm,vmin=0,vmax=1,cmap='Blues')
        for r in range(2):
            for c in range(2):
                ax.text(c,r,f'{100*cm[r,c]:.2f}%',ha='center',va='center',fontsize=17,color='white' if cm[r,c]>.55 else 'black')
                cmexports.append(dict(scheme=scheme,true_class=['Standard','Target'][r],predicted_class=['Standard','Target'][c],mean_rate=cm[r,c]))
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Standard','Target'],yticklabels=['Standard','Target'],xlabel='Predicted class',ylabel='True class',title=f'Mean confusion matrix (%) | threshold {threshold:g}')
        exports.extend(dict(scheme=scheme,fpr=x,mean_tpr=y,ci95_low=l,ci95_high=h) for x,y,l,h in zip(grid,mean,lo,hi))
    fig.suptitle(f'Figure 8. {model}: ROC and class-specific prediction rates',fontsize=15,fontweight='bold')
    fig.text(.5,.015,'Fold means → seed means → equal-weight participant means (n = 42).\nConfusion cells are mean percentages, not pooled counts. ROC bands: pointwise 95% bootstrap CIs.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.95]);save(fig,out,'figure_08_best_model')
    pd.DataFrame(exports).to_csv(out/'figure_08_roc.csv',index=False);pd.DataFrame(cmexports).to_csv(out/'figure_08_confusion.csv',index=False)

def main():
    a=argparse.ArgumentParser();a.add_argument('--metrics',nargs='+',required=True);a.add_argument('--predictions',required=True);a.add_argument('--output-dir',default='figures');a.add_argument('--model',default='EEGNet');args=a.parse_args()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True);df=load_metrics(args.metrics)
    figure7(df,out);figure8(df,pd.read_csv(args.predictions,dtype={'subject':str}),out,args.model)
    print('Saved Figures 7 and 8 (PNG/PDF) and source summary tables to',out)
if __name__=='__main__':main()
